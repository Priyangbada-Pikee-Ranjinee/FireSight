"""Fine-tune MobileNetV3-Small (ImageNet) for 3-class fire / smoke / normal images, then fuse with the
DIP-feature SVM by averaging probabilities.  Outputs ckpts/img_cnn.pt, T-IMG-CNN.csv, preds."""
import csv, json, os, sys, time
import cv2, numpy as np, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd.model import FireNetT

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(x):  # N,224,224,3 uint8 -> N,3,224,224
    return torch.from_numpy(((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy())


def augment(img, rng):
    h, w = img.shape[:2]; s = rng.uniform(0.7, 1.0); ch, cw = int(h * s), int(w * s)
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (224, 224))
    if rng.random() < 0.5: img = img[:, ::-1]
    a, b = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    return np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)   # no hue jitter: hue IS the fire cue


def predict(m, X, bs=64):
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs): P.append(torch.softmax(m(to_tensor(X[i:i + bs])), 1).numpy())
    return np.concatenate(P)


def main(epochs=10, bs=32, lr=5e-4, seed=42):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); torch.set_num_threads(os.cpu_count())
    D = {s: np.load(f'data/images/{s}.npz') for s in ['train', 'val', 'test', 'test_official']}
    X = {s: D[s]['x224'] for s in D}; Y = {s: D[s]['y'] for s in D}
    m = FireNetT([0, 1, 2], n_classes=3)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(Y['train']) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05); best = -1; log = []
    for ep in range(epochs):
        m.train(); idx = rng.permutation(len(Y['train'])); t0 = time.time(); tl = 0
        for s in range(0, len(idx) - bs + 1, bs):
            b = idx[s:s + bs]; xb = to_tensor(np.stack([augment(X['train'][i], rng) for i in b])); yb = torch.from_numpy(Y['train'][b]).long()
            loss = lossf(m(xb), yb); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        pv = predict(m, X['val']); acc = accuracy_score(Y['val'], pv.argmax(1))
        log.append(dict(epoch=ep + 1, loss=tl / (len(idx) // bs), val_acc=acc, sec=time.time() - t0)); print(json.dumps(log[-1]), flush=True)
        if acc > best: best = acc; torch.save(dict(state=m.state_dict(), channels=[0, 1, 2], n_classes=3, val_acc=acc, epoch=ep + 1), 'ckpts/img_cnn.pt')
    json.dump(log, open('ckpts/img_cnn_log.json', 'w'), indent=1)
    ck = torch.load('ckpts/img_cnn.pt'); m.load_state_dict(ck['state'])
    rows = []
    for s in ['val', 'test', 'test_official']:
        Pc = predict(m, X[s]); np.save(f'data/preds_img/CNN_{s}.npy', Pc)
        Ps = np.load(f'data/preds_img/SVM_RBF_{s}.npy'); Pf = 0.5 * Pc + 0.5 * Ps; np.save(f'data/preds_img/Fusion_{s}.npy', Pf)
        for name, P in [('CNN (MobileNetV3-Small)', Pc), ('Fusion: CNN + DIP-feature SVM', Pf)]:
            rows.append(dict(method=name, set=s, acc=round(accuracy_score(Y[s], P.argmax(1)), 4), macroF1=round(f1_score(Y[s], P.argmax(1), average='macro'), 4)))
            print(rows[-1])
    with open('report_assets/tables/T-IMG-CNN.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
