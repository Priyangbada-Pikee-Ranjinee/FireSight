"""Fit and save the DIP-feature SVM (with scaler) used by the web app's image mode."""
import os, sys, joblib, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
X = np.nan_to_num(np.load('data/images/feat_train_clahe.npy')); y = np.load('data/images/train.npz')['y']
sc = StandardScaler().fit(X); clf = SVC(C=10, gamma='scale', probability=True, random_state=42).fit(sc.transform(X), y)
joblib.dump(dict(scaler=sc, svm=clf), 'ckpts/img_svm.joblib'); print('saved ckpts/img_svm.joblib')
