"""Aggregate 5-fold scene-grouped CV: per-fold test AUC/F1 for each variant -> T-CV.csv (mean +- std)."""
import csv, glob, os, re, sys
import numpy as np, torch
from sklearn.metrics import f1_score, roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train import VideoStore, predict
from scripts.evaluate import load_ckpt


def main():
    torch.set_num_threads(os.cpu_count())
    ms = list(csv.DictReader(open('data/manifest.csv'))); feats = np.load('data/features.npz')
    rows = []
    for ck in sorted(glob.glob('ckpts/*_f[0-4].pt')):
        name = os.path.basename(ck)[:-3]; variant, k = re.match(r'(.+)_f(\d)$', name).groups(); k = int(k)
        te = [m['id'] for m in ms if int(m['fold']) == k]; va = [m['id'] for m in ms if int(m['fold']) == (k + 1) % 5]
        store = VideoStore(te + va); m, meta = load_ckpt(ck)
        def run(vs):
            y = np.concatenate([feats[f'{v}__y'] for v in vs])
            p = np.concatenate([predict(m, store, [(v, int(t)) for t in feats[f'{v}__t']], meta['gmc']) for v in vs]); return y, p
        yv, pv = run(va); yt, pt = run(te)
        th = max(np.unique(np.quantile(pv, np.linspace(0.02, 0.98, 49))), key=lambda t: f1_score(yv, pv > t))
        rows.append(dict(variant=variant, fold=k, auc=roc_auc_score(yt, pt), f1=f1_score(yt, pt > th), test_pos=float(yt.mean())))
        print(rows[-1], flush=True)
    # classical Random Forest on the same folds
    from sklearn.ensemble import RandomForestClassifier
    for k in range(5):
        te = [m['id'] for m in ms if int(m['fold']) == k]; va = [m['id'] for m in ms if int(m['fold']) == (k + 1) % 5]
        tr = [m['id'] for m in ms if m['id'] not in te + va]
        XY = lambda vs: (np.nan_to_num(np.concatenate([feats[f'{v}__X'] for v in vs])), np.concatenate([feats[f'{v}__y'] for v in vs]))
        Xtr, ytr = XY(tr); Xv, yv = XY(va); Xt, yt = XY(te)
        rf = RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=2, random_state=42).fit(Xtr, ytr)
        pv, pt = rf.predict_proba(Xv)[:, 1], rf.predict_proba(Xt)[:, 1]
        th = max(np.unique(np.quantile(pv, np.linspace(0.02, 0.98, 49))), key=lambda t: f1_score(yv, pv > t))
        rows.append(dict(variant='RandomForest', fold=k, auc=roc_auc_score(yt, pt), f1=f1_score(yt, pt > th), test_pos=float(yt.mean())))
        print(rows[-1], flush=True)
    out = []
    for v in sorted({r['variant'] for r in rows}):
        rr = [r for r in rows if r['variant'] == v]
        out.append(dict(variant=v, folds=len(rr), auc_mean=round(np.mean([r['auc'] for r in rr]), 4), auc_std=round(np.std([r['auc'] for r in rr]), 4),
                        f1_mean=round(np.mean([r['f1'] for r in rr]), 4), f1_std=round(np.std([r['f1'] for r in rr]), 4)))
    for fn, data in [('T-CV-folds.csv', rows), ('T-CV.csv', out)]:
        with open(f'report_assets/tables/{fn}', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(out)


if __name__ == '__main__':
    main()
