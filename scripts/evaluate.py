"""Evaluate CNN checkpoints + classical preds on identical frames: frame / event / OOD / gate / Grad-CAM.
Outputs report_assets/tables/T-MAIN.csv, T-OOD.csv, T-LOC.csv, T-GATE.csv and figures."""
import csv, glob, json, os, re, sys
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix, f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import window as Wn, metrics as M, features as F
from fsd.model import FireNetT
from scripts.train import VideoStore

DEPLOY = 'CNN_rgbdv_sn'
TAB, FIG = 'report_assets/tables', 'report_assets/figures'
GATE_IDX = F.FEATURE_NAMES.index('long_motion_roi')


def load_ckpt(path):
    ck = torch.load(path, map_location='cpu'); m = FireNetT(ck['channels'], pretrained=False)
    m.load_state_dict(ck['state']); m.eval(); return m, ck


def main():
    torch.set_num_threads(os.cpu_count())
    feats = np.load('data/features.npz')
    ms = list(csv.DictReader(open('data/manifest.csv'))); split = {m['id']: m['split'] for m in ms}
    kinds = {r['id']: r['kind'] for r in csv.DictReader(open('data/ood/ood_manifest.csv'))}
    S = {s: [m['id'] for m in ms if m['split'] == s] for s in ['val', 'test']}
    evvids = S['val'] + S['test'] + list(kinds)
    T = {v: feats[f'{v}__t'] for v in evvids}; Y = {v: feats[f'{v}__y'] for v in evvids}
    G = {v: feats[f'{v}__X'][:, GATE_IDX] for v in evvids}
    store = VideoStore(evvids)
    os.makedirs('data/preds', exist_ok=True)
    # ---- CNN predictions (cached)
    preds = {}
    for ck in sorted(c for c in glob.glob('ckpts/*.pt') if not re.search(r'_f\d\.pt$', c) and not os.path.basename(c).startswith('img')):   # CV folds are scored by cv_report.py; img_* is the 3-class image model
        name = 'CNN_' + os.path.basename(ck)[:-3]
        cache = f'data/preds/{name}.npz'
        if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(ck):
            m, meta = load_ckpt(ck); from scripts.train import predict
            P = {v: predict(m, store, [(v, int(t)) for t in T[v]], meta['gmc']) for v in evvids}
            np.savez_compressed(cache, **P); print('predicted', name, flush=True)
        preds[name] = dict(np.load(cache))
    for f in ['B0_rule', 'MinDistance', 'Bayes_Gaussian', 'RandomForest', 'MLP_NN']:
        preds[f] = dict(np.load(f'data/preds/{f}.npz'))
    # ---- gate threshold from validation fire frames (suppress <=2% of true fire frames)
    gv = np.concatenate([G[v][Y[v] == 1] for v in S['val']])
    eps = float(np.quantile(gv, 0.02))
    gate = {v: G[v] >= eps for v in evvids}
    sweep = []
    for e in np.linspace(0, np.quantile(gv, 0.2), 21):
        fire_keep = float((gv >= e).mean())
        st = np.concatenate([G[v] for v in kinds if kinds[v] in ('static_print', 'static_shake', 'poster')])
        sweep.append(dict(eps=e, fire_frames_kept=fire_keep, static_frames_suppressed=float((st < e).mean())))
    with open(f'{TAB}/T-GATE.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep)
    # ---- main table
    rows, oodrows = [], []; deploy = {}
    for name, P in preds.items():
        def th_of(vs):
            y = np.concatenate([Y[v] for v in vs]); p = np.concatenate([P[v] for v in vs])
            ths = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 49)))
            return float(max(ths, key=lambda t: f1_score(y, p > t)))
        th = th_of(S['val']); resc = lambda p: np.clip(0.5 * p / max(th, 1e-9), 0, 1)
        yt = np.concatenate([Y[v] for v in S['test']]); pt = np.concatenate([P[v] for v in S['test']])
        fm = M.frame_metrics(yt, pt, th)
        for gated in [False, True]:
            g = (lambda v, p: np.where(gate[v], p, 0)) if gated else (lambda v, p: p)
            kw = M.tune_smoothing({v: (Y[v], g(v, resc(P[v]))) for v in S['val']})
            ev = M.event_metrics({v: (Y[v], g(v, resc(P[v]))) for v in S['test']}, kw)
            oo = M.ood_metrics({v: (Y[v], resc(P[v])) for v in kinds}, kinds, kw, gate if gated else None)
            r = dict(method=name + (' +gate' if gated else ''), **{k: round(float(x), 4) for k, x in fm.items()},
                     delay_s=round(ev['mean_delay_s'], 2), missed=ev['missed_videos'],
                     smoothed_recall=round(ev['fire_frame_recall_smoothed'], 3), fa_events=ev['fa_events'],
                     fa_h=round(ev['fa_per_hour'], 1), neg_hours=round(ev['neg_hours'], 3), smoothing=json.dumps(kw))
            rows.append(r)
            if name == DEPLOY and gated: deploy = dict(threshold=th, gate_eps=eps, smoothing=kw)
            for k, o in oo.items():
                oodrows.append(dict(method=r['method'], kind=k, clips=o['clips'], clip_alarm_rate=round(o['clip_alarm_rate'], 2),
                                    frame_alarm_rate=round(o['frame_alarm_rate'], 3)))
        print(json.dumps({k: rows[-2][k] for k in ['method', 'f1', 'auc', 'delay_s', 'fa_h']}), flush=True)
    for fn, rr in [('T-MAIN.csv', rows), ('T-OOD.csv', oodrows)]:
        with open(f'{TAB}/{fn}', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    json.dump(dict(gate_eps=eps), open(f'{TAB}/gate_eps.json', 'w'))
    if deploy: json.dump(deploy, open('ckpts/deploy_config.json', 'w'), indent=1); print('deploy config', deploy)
    # ---- ROC + confusion matrix figures for main models
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    for name, c in [('CNN_rgbdv_sn', 'C3'), ('CNN_rgbdv', 'C1'), ('CNN_rgb', 'C0'), ('RandomForest', 'C2'), ('Bayes_Gaussian', 'C4'), ('B0_rule', 'k')]:
        if name not in preds: continue
        yt = np.concatenate([Y[v] for v in S['test']]); pt = np.concatenate([preds[name][v] for v in S['test']])
        fpr, tpr, _ = roc_curve(yt, pt); ax[0].plot(fpr, tpr, c=c, label=f"{name} AUC={M.frame_metrics(yt, pt, .5)['auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], 'k:', lw=0.5); ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR'); ax[0].legend(fontsize=6); ax[0].set_title('Test ROC (frame level)')
    if DEPLOY in preds:
        P = preds[DEPLOY]; yt = np.concatenate([Y[v] for v in S['test']]); pt = np.concatenate([P[v] for v in S['test']])
        yv = np.concatenate([Y[v] for v in S['val']]); pv = np.concatenate([P[v] for v in S['val']])
        th = float(max(np.unique(np.quantile(pv, np.linspace(0.02, 0.98, 49))), key=lambda t: f1_score(yv, pv > t)))
        cm = confusion_matrix(yt, pt > th); ax[1].imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2): ax[1].text(j, i, cm[i, j], ha='center', va='center')
        ax[1].set_xticks([0, 1], ['normal', 'fire']); ax[1].set_yticks([0, 1], ['normal', 'fire']); ax[1].set_xlabel('predicted'); ax[1].set_ylabel('true')
        ax[1].set_title('Ours (rgbdv_sn) confusion, test')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-ROC-CM.png', bbox_inches='tight'); plt.close(fig)
    # ---- gate sweep figure
    fig, ax = plt.subplots(figsize=(4, 2.6))
    ax.plot([s['eps'] for s in sweep], [s['fire_frames_kept'] for s in sweep], 'r-', label='real-fire frames kept (val)')
    ax.plot([s['eps'] for s in sweep], [s['static_frames_suppressed'] for s in sweep], 'k--', label='static fire-like frames suppressed (OOD)')
    ax.axvline(eps, c='gray', lw=0.7); ax.set_xlabel('gate threshold eps (ROI temporal std, gray levels)'); ax.legend(fontsize=6); ax.set_title('Static-imagery motion gate')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-GATE.png', bbox_inches='tight'); plt.close(fig)
    # ---- Grad-CAM pointing game on test fire frames
    loc = []
    from fsd.pipeline import Detector
    for ck in ['ckpts/rgbdv_sn.pt', 'ckpts/rgbdv.pt', 'ckpts/rgb.pt']:
        if not os.path.exists(ck): continue
        m, meta = load_ckpt(ck); hits, energy, n = 0, [], 0
        for v in [x for x in S['test'] if np.load(f'data/videos/{x}.npz')['labels'].mean() > 0.3]:
            z = np.load(f'data/videos/{v}.npz'); boxes = json.loads(str(z['boxes']))
            for t in [int(t) for t in T[v] if boxes[int(t)]][::4]:
                x, _ = store.window(v, t, meta['gmc'])
                cam, p = m.gradcam(torch.from_numpy(x[None])); cam = cam[0].numpy()
                cam = Detector.guided_cam(cam, x, Wn.fire_roi(z['rgb'][t]), pred_cls=1)   # same guidance as the app
                mask = np.zeros_like(cam, bool)
                for bx, by, bw, bh in boxes[t]:
                    mask[int(by):int(by + bh) + 1, int(bx):int(bx + bw) + 1] = True
                yy, xx = np.unravel_index(cam.argmax(), cam.shape); hits += mask[yy, xx]; n += 1
                energy.append(cam[mask].sum() / (cam.sum() + 1e-9))
        loc.append(dict(model=os.path.basename(ck)[:-3], frames=n, pointing_game=round(hits / max(n, 1), 3),
                        energy_in_box=round(float(np.mean(energy)), 3)))
        print(loc[-1])
    if loc:
        with open(f'{TAB}/T-LOC.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(loc[0])); w.writeheader(); w.writerows(loc)


if __name__ == '__main__':
    main()
