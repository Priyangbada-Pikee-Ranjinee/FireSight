"""Threshold-free OOD separability: AUROC(real test fire frames vs. OOD frames) and mean p(fire) per OOD kind."""
import csv, glob, os, numpy as np
from sklearn.metrics import roc_auc_score
feats = np.load('data/features.npz'); ms = list(csv.DictReader(open('data/manifest.csv')))
kinds = {r['id']: r['kind'] for r in csv.DictReader(open('data/ood/ood_manifest.csv'))}
test_fire = [m['id'] for m in ms if m['split'] == 'test' and m['category'] == 'fire']
rows = []
for f in sorted(glob.glob('data/preds/*.npz')):
    name = os.path.basename(f)[:-4]; P = np.load(f)
    pos = np.concatenate([P[v][feats[f'{v}__y'] == 1] for v in test_fire])
    r = dict(method=name, mean_p_real_fire=round(float(pos.mean()), 3))
    for k in ['static_print', 'static_shake', 'poster', 'screen_replay']:
        neg = np.concatenate([P[c] for c in kinds if kinds[c] == k])
        r[f'auroc_{k}'] = round(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]), 3)
        r[f'mean_p_{k}'] = round(float(neg.mean()), 3)
    rows.append(r)
with open('report_assets/tables/T-OOD-AUROC.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r['method'].ljust(20), r['mean_p_real_fire'], *[f"{k[6:]}:{r[k]}" for k in r if k.startswith('auroc')])
