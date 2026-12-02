"""Classical recognition baselines on hand-crafted features (CSE4462 Week 10).
B0 rule  |  Minimum-distance classifier  |  Gaussian Bayes classifier  |  Random Forest  |  MLP (shallow NN)
Writes report_assets/tables/T-CLASSICAL.csv and data/preds/<method>.npz (per-frame scores)."""
import csv, json, os, sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import features as F, metrics as M


def load():
    z = np.load('data/features.npz'); vids = sorted({k.split('__')[0] for k in z.files})
    return {v: (np.nan_to_num(z[f'{v}__X']), z[f'{v}__y'], z[f'{v}__t']) for v in vids}


def best_th(y, p):
    ths = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99)))
    return float(max(ths, key=lambda t: f1_score(y, p > t)))


def main():
    D = load(); ms = list(csv.DictReader(open('data/manifest.csv')))
    split = {m['id']: m['split'] for m in ms}
    kinds = {r['id']: r['kind'] for r in csv.DictReader(open('data/ood/ood_manifest.csv'))}
    S = {s: [v for v in D if split.get(v) == s] for s in ['train', 'val', 'test']}
    Xtr = np.concatenate([D[v][0] for v in S['train']]); ytr = np.concatenate([D[v][1] for v in S['train']])
    sc = StandardScaler().fit(Xtr)
    methods = {
        'B0_rule': None,
        'MinDistance': NearestCentroid(),
        'Bayes_Gaussian': GaussianNB(),
        'RandomForest': RandomForestClassifier(300, min_samples_leaf=5, class_weight='balanced', n_jobs=2, random_state=42),
        'MLP_NN': MLPClassifier((64, 32), alpha=1e-3, max_iter=400, early_stopping=True, random_state=42),
    }
    os.makedirs('data/preds', exist_ok=True); rows = []
    for name, clf in methods.items():
        if clf is not None: clf.fit(sc.transform(Xtr), ytr)
        def score(X):
            if clf is None: return F.rule_b0(X)
            Xs = sc.transform(X)
            if isinstance(clf, NearestCentroid):          # distance ratio -> pseudo-probability
                d = np.linalg.norm(Xs[:, None, :] - clf.centroids_[None], axis=2); return d[:, 0] / (d.sum(1) + 1e-9)
            return clf.predict_proba(Xs)[:, 1]
        P = {v: score(D[v][0]) for v in D}
        np.savez_compressed(f'data/preds/{name}.npz', **{v: P[v] for v in P})
        yv = np.concatenate([D[v][1] for v in S['val']]); pv = np.concatenate([P[v] for v in S['val']])
        th = best_th(yv, pv)
        yt = np.concatenate([D[v][1] for v in S['test']]); pt = np.concatenate([P[v] for v in S['test']])
        fm = M.frame_metrics(yt, pt, th)
        # rescale so the tuned threshold maps to 0.5 for the shared smoothing logic
        resc = lambda p: np.clip(0.5 * p / max(th, 1e-9), 0, 1) if True else p
        kw = M.tune_smoothing({v: (D[v][1], resc(P[v])) for v in S['val']})
        ev = M.event_metrics({v: (D[v][1], resc(P[v])) for v in S['test']}, kw)
        oo = M.ood_metrics({v: (D[v][1], resc(P[v])) for v in kinds}, kinds, kw)
        r = dict(method=name, threshold=th, **{k: round(float(x), 4) for k, x in fm.items()},
                 delay_s=round(ev['mean_delay_s'], 2), missed=ev['missed_videos'], fa_h=round(ev['fa_per_hour'], 1),
                 **{f'ood_{k}': round(o['clip_alarm_rate'], 2) for k, o in oo.items()})
        rows.append(r); print(json.dumps(r))
    os.makedirs('report_assets/tables', exist_ok=True)
    with open('report_assets/tables/T-CLASSICAL.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    rf = methods['RandomForest']
    imp = sorted(zip(F.FEATURE_NAMES, rf.feature_importances_), key=lambda x: -x[1])
    with open('report_assets/tables/T-FEATURE-IMPORTANCE.csv', 'w') as f:
        f.write('feature,importance\n' + '\n'.join(f'{a},{b:.4f}' for a, b in imp))
    print('RF importances:', imp[:6])


if __name__ == '__main__':
    main()
