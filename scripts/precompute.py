"""Per-frame grayscale + SIFT/RANSAC global-motion (prev->cur similarity) for every video.
Usage: python scripts/precompute.py [--glob 'data/videos/*.npz'] [--method sift|orb]"""
import argparse, glob, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import dip_ops as D


def run(args):
    p, out_dir, method = args
    vid = os.path.splitext(os.path.basename(p))[0]
    out = f'{out_dir}/{vid}.npz'
    if os.path.exists(out): return vid, 'skip'
    rgb = np.load(p)['rgb']
    gray = np.stack([D.to_gray(f) for f in rgb])
    As = np.zeros((len(gray), 2, 3), np.float32); As[:, 0, 0] = As[:, 1, 1] = 1; inl = np.zeros(len(gray), np.int32)
    for i in range(1, len(gray)):
        As[i], inl[i] = D.estimate_global_motion(gray[i - 1], gray[i], method)
    np.savez_compressed(out, gray=gray, A=As, inliers=inl)
    shift = np.hypot(As[:, 0, 2], As[:, 1, 2]).mean()
    return vid, f'n={len(gray)} mean|shift|={shift:.2f}px mean_inliers={inl.mean():.0f}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--glob', default='data/videos/*.npz')
    ap.add_argument('--out', default='data/cache'); ap.add_argument('--method', default='sift')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    t = time.time()
    with Pool(2) as pool:
        for vid, msg in pool.imap_unordered(run, [(p, a.out, a.method) for p in sorted(glob.glob(a.glob))]):
            print(f'{vid:50s} {msg}', flush=True)
    print(f'done in {time.time()-t:.0f}s')
