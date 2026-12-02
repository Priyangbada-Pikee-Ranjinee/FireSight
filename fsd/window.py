"""Temporal window construction shared by training, evaluation and the web app.

Input tensor for frame t (144x256):
   ch 0-2  RGB_t                     (ImageNet-normalised)
   ch 3-5  |G_t - warp(G_{t-k})|, k in KS   (temporal high-pass, GMC-aligned)
   ch 6    temporal variance of G over [t-4, t]  (flicker energy)
"""
import cv2
import numpy as np
from . import dip_ops as D

KS = (1, 2, 4)
TWIN = 5                      # frames used for variance  (0.5 s @ 10 fps)
NEED = max(max(KS), TWIN - 1)  # history required
LONG = 30                     # 3 s baseline for the static gate
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
DSCALE = 48.0                 # delta normalisation (pixel units)
VSCALE = 400.0
CHANNELS = {'rgb': [0, 1, 2], 'rgbd': [0, 1, 2, 3, 4, 5], 'rgbdv': [0, 1, 2, 3, 4, 5, 6], 'dv': [3, 4, 5, 6]}


def to_affine3(A):  return np.vstack([A, [0, 0, 1]]).astype(np.float32)


def compose_to_t(As, t, k):
    """As[i] maps frame i-1 -> i.  Return the 2x3 affine mapping frame t-k -> t."""
    M = np.eye(3, dtype=np.float32)
    for i in range(t - k + 1, t + 1):
        M = to_affine3(As[i]) @ M
    return M[:2]


def build_window(rgb_seq, gray_seq, As, t, gmc=True):
    """rgb_seq/gray_seq: arrays indexable by frame; As: per-frame prev->cur affines. Returns 7xHxW float32."""
    rgb = rgb_seq[t].astype(np.float32) / 255.0
    x_rgb = ((rgb - MEAN) / STD).transpose(2, 0, 1)
    gt = gray_seq[t]
    warped = {}
    for k in sorted(set(KS) | set(range(1, TWIN))):
        g = gray_seq[t - k]
        warped[k] = D.warp(g, compose_to_t(As, t, k)) if gmc else g
    deltas = [cv2.absdiff(gt, warped[k]).astype(np.float32) / DSCALE for k in KS]
    V = D.temporal_variance([gt] + [warped[k] for k in range(1, TWIN)]) / VSCALE
    x = np.concatenate([x_rgb, np.clip(np.stack(deltas), 0, 4), np.clip(V, 0, 4)[None]], 0)
    return x.astype(np.float32)


def long_motion(gray_seq, As, t, roi=None, L=LONG, n=6):
    """GMC-aligned temporal std over the last L frames inside ROI (static-gate statistic)."""
    t0 = max(0, t - L)
    idx = np.linspace(t0, t, n).astype(int)
    st = np.stack([D.warp(gray_seq[i], compose_to_t(As, t, t - i)) if i < t else gray_seq[t] for i in idx]).astype(np.float32)
    sd = st.std(0)
    sd = cv2.erode(sd, np.ones((3, 3), np.uint8))   # ignore 1-px registration edges
    if roi is not None and (roi > 0).sum() >= 20:
        return float(sd[roi > 0].mean())
    return float(np.percentile(sd, 90))


def fire_roi(rgb):
    return D.morph_clean(D.fire_color_mask(rgb), 3, 1, 2)
