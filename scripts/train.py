"""Train the early-fusion temporal classifier.
  python scripts/train.py --variant rgbdv            (ours: RGB + D1,D2,D4 + V)
  python scripts/train.py --variant rgb              (RGB-only baseline)
  python scripts/train.py --variant rgbdv --no-gmc   (ablation)
Works on CPU (this repo's numbers) and on a Kaggle/Colab GPU (auto-detected, AMP)."""
import argparse, csv, json, os, sys, time
import cv2, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import window as Wn
from fsd.model import FireNetT, count_params


class VideoStore:
    def __init__(self, ids, root='data'):
        self.v = {}; self.boxes = {}
        for vid in ids:
            d = 'ood' if vid.startswith('ood_') else 'videos'
            z = np.load(f'{root}/{d}/{vid}.npz'); c = np.load(f'{root}/cache/{vid}.npz')
            self.v[vid] = (z['rgb'], c['gray'], c['A'], z['labels'])
            if 'boxes' in z.files and not vid.startswith('ood_'):
                self.boxes[vid] = {i: b for i, b in enumerate(json.loads(str(z['boxes']))) if b}

    def window(self, vid, t, gmc=True):
        rgb, gray, A, lab = self.v[vid]
        return Wn.build_window(rgb, gray, A, t, gmc), int(lab[t])

    # ---- synthetic static-fire negatives (built from TRAIN scenes only) ------------------------
    def static_negative(self, fire_item, neg_item, rng, gmc=True):
        """Fire appearance WITHOUT fire dynamics, label 0.  Two forms:
        (a) frozen: frame t repeated (sensor noise + small shake, compensated by known motion)
        (b) poster: a fire crop pasted at a fixed place into a moving non-fire scene."""
        fv, ft = fire_item; rgbF = self.v[fv][0]
        n = Wn.NEED + 1
        if rng.random() < 0.5:
            base = rgbF[ft].astype(np.float32); seq, As = [], [np.float32([[1, 0, 0], [0, 1, 0]])]
            tx = ty = 0.0
            for i in range(n):
                dx, dy = (rng.normal(0, 0.7), rng.normal(0, 0.7)) if i else (0, 0)
                tx += dx; ty += dy
                M = np.float32([[1, 0, tx], [0, 1, ty]])
                f = cv2.warpAffine(base, M, (256, 144), borderMode=cv2.BORDER_REFLECT) + rng.normal(0, 2.0, base.shape)
                seq.append(np.clip(f, 0, 255).astype(np.uint8))
                if i: As.append(np.float32([[1, 0, dx], [0, 1, dy]]))   # perfect GMC of the applied shake
            gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in seq]
            return Wn.build_window(seq, gray, np.stack(As), n - 1, gmc), 0
        nv, nt = neg_item; rgbN, grayN, AN, _ = self.v[nv]
        boxes = self.boxes.get(fv, {}).get(ft)
        if boxes:
            x, y, w, h = [int(round(q)) for q in max(boxes, key=lambda b: b[2] * b[3])]
            crop = rgbF[ft][max(0, y):y + max(h, 8), max(0, x):x + max(w, 8)]
        else:
            crop = rgbF[ft][36:108, 64:192]
        pw = int(rng.integers(40, 110)); ph = int(np.clip(pw * crop.shape[0] / max(crop.shape[1], 1), 30, 100))
        crop = cv2.resize(crop, (pw, ph)); px = int(rng.integers(0, 256 - pw)); py = int(rng.integers(0, 144 - ph))
        seq = []
        for i in range(nt - n + 1, nt + 1):
            f = rgbN[i].copy(); f[py:py + ph, px:px + pw] = crop; seq.append(f)
        gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in seq]
        return Wn.build_window(seq, gray, AN[nt - n + 1:nt + 1], n - 1, gmc), 0


def augment(x, rng):
    if rng.random() < 0.5: x = x[:, :, ::-1]
    a = rng.uniform(0.75, 1.25); b = rng.uniform(-0.15, 0.15)
    x = x.copy(); x[:3] = x[:3] * a + b; x[3:] = x[3:] * a          # same gain on deltas (consistent)
    if rng.random() < 0.2:                                          # grayscale (night/IR robustness)
        x[:3] = x[:3].mean(0, keepdims=True)
    return np.ascontiguousarray(x)


def predict(model, store, items, gmc, bs=64, dev='cpu'):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            xb = np.stack([store.window(v, t, gmc)[0] for v, t in items[i:i + bs]])
            P.append(torch.softmax(model(torch.from_numpy(xb).to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='rgbdv', choices=list(Wn.CHANNELS))
    ap.add_argument('--no-gmc', action='store_true'); ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--per-epoch', type=int, default=3000); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=6e-4); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--fold', type=int, default=-1, help='-1 = fixed split; k = grouped CV fold k as test')
    ap.add_argument('--no-pretrain', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--static-neg', type=float, default=0.0, help='prob. of replacing a sample with a synthetic static-fire negative')
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); torch.set_num_threads(os.cpu_count())
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ms = list(csv.DictReader(open('data/manifest.csv')))
    if a.fold >= 0:
        te = [m['id'] for m in ms if int(m['fold']) == a.fold]; va = [m['id'] for m in ms if int(m['fold']) == (a.fold + 1) % 5]
        tr = [m['id'] for m in ms if m['id'] not in te + va]
    else:
        tr, va, te = ([m['id'] for m in ms if m['split'] == s] for s in ['train', 'val', 'test'])
    name = a.variant + ('_nogmc' if a.no_gmc else '') + ('_scratch' if a.no_pretrain else '') + ('_sn' if a.static_neg > 0 else '') + (f'_f{a.fold}' if a.fold >= 0 else '') + a.tag
    store = VideoStore(tr + va)
    items = [(v, t) for v in tr for t in range(Wn.NEED, len(store.v[v][3]))]
    labels = np.array([store.v[v][3][t] for v, t in items])
    w = np.where(labels == 1, 0.5 / labels.mean(), 0.5 / (1 - labels.mean())); w /= w.sum()
    fire_items = [it for it, l in zip(items, labels) if l == 1]
    still_neg = [(v, t) for v, t in items if store.v[v][3][t] == 0 and t >= Wn.NEED and
                 np.abs(store.v[v][2][t - Wn.NEED:t + 1, :, 2]).sum() < 1.5]   # near-static camera only
    val_items = [(v, t) for v in va for t in range(Wn.NEED, len(store.v[v][3]), 3)]
    yv = np.array([store.v[v][3][t] for v, t in val_items])
    model = FireNetT(Wn.CHANNELS[a.variant], pretrained=not a.no_pretrain).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (a.per_epoch // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    os.makedirs('ckpts', exist_ok=True); log = []; best = -1
    print(f'static-neg pool: {len(fire_items)} fire frames, {len(still_neg)} still-camera negatives')
    print(f'{name}: params={count_params(model)/1e6:.2f}M train_frames={len(items)} pos={labels.mean():.2f} dev={dev}', flush=True)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        idx = rng.choice(len(items), a.per_epoch, p=w)
        for s in range(0, a.per_epoch - a.bs + 1, a.bs):
            batch = []
            for i in idx[s:s + a.bs]:
                if a.static_neg > 0 and rng.random() < a.static_neg:
                    batch.append(store.static_negative(fire_items[rng.integers(len(fire_items))],
                                                       still_neg[rng.integers(len(still_neg))], rng, not a.no_gmc))
                else:
                    batch.append(store.window(*items[i], not a.no_gmc))
            xb = torch.from_numpy(np.stack([augment(x, rng) for x, _ in batch])).to(dev)
            yb = torch.tensor([y for _, y in batch]).to(dev)
            loss = lossf(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        pv = predict(model, store, val_items, not a.no_gmc, dev=dev)
        auc = roc_auc_score(yv, pv); f1 = max(f1_score(yv, pv > th) for th in np.linspace(0.1, 0.9, 17))
        log.append(dict(epoch=ep + 1, loss=tl / (a.per_epoch // a.bs), val_auc=auc, val_f1=f1, sec=time.time() - t0))
        print(json.dumps(log[-1]), flush=True)
        if auc > best:
            best = auc; torch.save(dict(state=model.state_dict(), channels=Wn.CHANNELS[a.variant], variant=a.variant,
                                        gmc=not a.no_gmc, val_auc=auc, epoch=ep + 1), f'ckpts/{name}.pt')
    json.dump(log, open(f'ckpts/{name}_log.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
