"""Hand-crafted per-frame descriptors (segmentation -> feature extraction) for classical recognition."""
import cv2
import numpy as np
from . import dip_ops as D
from . import window as Wn

FEATURE_NAMES = ['color_frac', 'color_motion_frac', 'd1_in_mask', 'd4_in_mask', 'var_in_mask', 'blob_area',
                 'blob_circularity', 'blob_extent', 'edge_density_mask', 'crcb_in_mask', 'y_in_mask',
                 'growth', 'flicker_area_std', 'long_motion_roi', 'global_shift', 'hf_energy']


def frame_features(rgb_seq, gray_seq, As, t):
    rgb = rgb_seq[t]; gt = gray_seq[t]
    x = Wn.build_window(rgb_seq, gray_seq, As, t)
    d1, d4, V = x[3] * Wn.DSCALE, x[5] * Wn.DSCALE, x[6] * Wn.VSCALE
    cm = Wn.fire_roi(rgb) > 0
    _, mot = D.otsu_with_floor(np.clip(x[4] * Wn.DSCALE, 0, 255).astype(np.uint8), 10)
    cmm = D.morph_clean(((cm & (mot > 0)) * 255).astype(np.uint8), 3, 1, 2) > 0
    n = cm.size; area = cm.sum()
    blobs = D.connected_blobs(cmm.astype(np.uint8) * 255, 8)
    b = max(blobs, key=lambda q: q['area']) if blobs else dict(area=0, circularity=0, extent=0)
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    def m(a, mask): return float(a[mask].mean()) if mask.sum() > 0 else 0.0
    areas = [(Wn.fire_roi(rgb_seq[t - k]) > 0).mean() for k in range(Wn.TWIN)]
    prev = Wn.build_window(rgb_seq, gray_seq, As, t - 4) if t - 4 >= Wn.NEED else x
    pm = (Wn.fire_roi(rgb_seq[t - 4]) > 0) & (prev[4] * Wn.DSCALE > 10)
    edges = D.canny(gt) > 0
    return np.array([
        area / n, cmm.mean(), m(d1, cm), m(d4, cm), m(V, cm), b['area'] / n, b['circularity'], b['extent'],
        m(edges.astype(np.float32), cm), m(ycc[..., 1] - ycc[..., 2], cm), m(ycc[..., 0], cm),
        cmm.mean() - pm.mean(), float(np.std(areas)), Wn.long_motion(gray_seq, As, t, (cm * 255).astype(np.uint8)),
        float(np.hypot(*As[t][:, 2])), D.hf_energy(gt) / 100.0], np.float32)


def rule_b0(f, tau_color=0.002, tau_motion=3.0, tau_var=8.0):
    """Classical multi-expert rule (colour AND motion AND flicker)."""
    i = {k: j for j, k in enumerate(FEATURE_NAMES)}
    score = (f[:, i['color_frac']] > tau_color) & (f[:, i['d4_in_mask']] > tau_motion) & (f[:, i['var_in_mask']] > tau_var)
    soft = np.clip(f[:, i['color_motion_frac']] * 50, 0, 1) * score
    return soft
