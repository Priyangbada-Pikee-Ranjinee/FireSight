"""3-class (normal / fire / smoke) recognition from hand-crafted DIP features.
Classifiers: minimum-distance, Gaussian Bayes, k-NN, SVM (RBF), random forest, MLP.
Ablation: with vs without CLAHE preprocessing.  Outputs T-IMG-CLASSICAL.csv, per-class report, preds."""
import csv, json, os, sys
from multiprocessing import Pool
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import img_features as F

ARR = {}


def _init(name):
    d = np.load(f'data/images/{name}.npz'); ARR['x'] = d['x256']; ARR['hw'] = d['hw']


def _feat(args):
    i, clahe = args; return F.image_features(ARR['x'][i], ARR['hw'][i], clahe)


def feats(name, clahe):
    cache = f'data/images/feat_{name}_{"clahe" if clahe else "raw"}.npy'
    if os.path.exists(cache): return np.load(cache)
    n = len(np.load(f'data/images/{name}.npz')['y'])
    with Pool(2, _init, (name,)) as p: X = np.stack(p.map(_feat, [(i, clahe) for i in range(n)], chunksize=16))
    np.save(cache, X); return X


def models():
    return {'MinDistance': NearestCentroid(), 'Bayes_Gaussian': GaussianNB(), 'kNN_k5': KNeighborsClassifier(5),
            'SVM_RBF': SVC(C=10, gamma='scale', probability=True, random_state=42),
            'RandomForest': RandomForestClassifier(500, min_samples_leaf=2, n_jobs=2, random_state=42),
            'MLP_NN': MLPClassifier((128, 64), alpha=1e-3, max_iter=600, early_stopping=True, random_state=42)}


def proba(clf, X):
    if hasattr(clf, 'predict_proba') and not isinstance(clf, NearestCentroid): return clf.predict_proba(X)
    d = np.linalg.norm(X[:, None] - clf.centroids_[None], axis=2); e = np.exp(-d); return e / e.sum(1, keepdims=True)


def main():
    y = {s: np.load(f'data/images/{s}.npz')['y'] for s in ['train', 'val', 'test', 'test_official']}
    rows = []; os.makedirs('data/preds_img', exist_ok=True)
    for clahe in [True, False]:
        X = {s: np.nan_to_num(feats(s, clahe)) for s in y}
        sc = StandardScaler().fit(X['train'])
        for name, clf in models().items():
            clf.fit(sc.transform(X['train']), y['train'])
            r = dict(method=name, preprocessing='CLAHE+median' if clahe else 'none')
            for s in ['val', 'test', 'test_official']:
                P = proba(clf, sc.transform(X[s])); pred = P.argmax(1)
                r[f'{s}_acc'] = round(accuracy_score(y[s], pred), 4); r[f'{s}_macroF1'] = round(f1_score(y[s], pred, average='macro'), 4)
                if clahe: np.save(f'data/preds_img/{name}_{s}.npy', P)
            rows.append(r); print(json.dumps(r), flush=True)
            if clahe and name == 'RandomForest':
                imp = sorted(zip(F.FEATURE_NAMES, clf.feature_importances_), key=lambda t: -t[1])
                with open('report_assets/tables/T-IMG-FEATURE-IMPORTANCE.csv', 'w') as f:
                    f.write('feature,importance\n' + '\n'.join(f'{a},{b:.4f}' for a, b in imp))
    with open('report_assets/tables/T-IMG-CLASSICAL.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
