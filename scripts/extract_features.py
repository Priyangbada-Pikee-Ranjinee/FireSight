"""Compute hand-crafted features for every valid frame of every video (incl. OOD) -> data/features.npz"""
import csv, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import features as F
from fsd import window as Wn


def run(p):
    vid = os.path.splitext(os.path.basename(p))[0]
    z = np.load(p); c = np.load(f'data/cache/{vid}.npz')
    rgb, gray, A, lab = z['rgb'], c['gray'], c['A'], z['labels']
    ts = list(range(Wn.NEED, len(rgb), 2))
    X = np.stack([F.frame_features(rgb, gray, A, t) for t in ts])
    return vid, X, lab[ts], np.array(ts)


if __name__ == '__main__':
    paths = sorted(glob.glob('data/videos/*.npz')) + sorted(glob.glob('data/ood/ood_*.npz'))
    out = {}; t0 = time.time()
    with Pool(2) as pool:
        for vid, X, y, ts in pool.imap_unordered(run, paths):
            out[f'{vid}__X'] = X; out[f'{vid}__y'] = y; out[f'{vid}__t'] = ts
            print(f'{vid:45s} {len(y)} frames  {time.time()-t0:.0f}s', flush=True)
    np.savez_compressed('data/features.npz', **out)
