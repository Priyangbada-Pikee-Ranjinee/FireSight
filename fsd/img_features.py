"""Single-image pipeline for 3-class fire / smoke / normal recognition.
preprocess (CLAHE on Y + median)  ->  fire mask (YCbCr rule) + smoke mask (grey, low chroma, low texture)
-> morphology + connected components  ->  colour / shape / texture / frequency descriptors."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from . import dip_ops as D

CLASS_NAMES = ['normal', 'fire', 'smoke']


def preprocess(rgb, clahe=True, median=True):
    out = D.enhance_rgb(rgb, 2.0) if clahe else rgb
    return cv2.medianBlur(out, 3) if median else out


def smoke_mask(rgb, chroma_max=28, v_lo=70, v_hi=235, tex_max=14.0):
    """Smoke is grey (R~G~B), mid-to-bright, and smooth: it low-pass filters what is behind it."""
    f = rgb.astype(np.int16); chroma = f.max(2) - f.min(2); v = f.max(2)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (7, 7)); sd = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - mu * mu, 0))
    m = (chroma < chroma_max) & (v > v_lo) & (v < v_hi) & (sd < tex_max)
    return (m * 255).astype(np.uint8)


def dark_channel(rgb, patch=15):
    """He et al. dark channel: min over colour and a local patch. Haze/smoke lifts it towards grey."""
    return cv2.erode(rgb.min(2), np.ones((patch, patch), np.uint8))


def masks(rgb_pre):
    fire = D.morph_clean(cv2.bitwise_and(D.fire_color_mask(rgb_pre), D.fire_color_mask_hsv(rgb_pre) | D.fire_color_mask_rgb(rgb_pre, 150)), 3, 1, 2)
    smoke = D.morph_clean(smoke_mask(rgb_pre), 5, 1, 2)
    smoke = cv2.bitwise_and(smoke, cv2.bitwise_not(cv2.dilate(fire, np.ones((5, 5), np.uint8))))
    return fire, smoke


def _blob_stats(mask):
    b = D.connected_blobs(mask, 30); n = mask.size
    if not b: return [0.0, 0.0, 0.0, 0.0, 0.0]
    L = max(b, key=lambda q: q['area'])
    return [len(b) / 10.0, L['area'] / n, L['circularity'], L['extent'], L['aspect']]


FEATURE_NAMES = (['mean_H', 'mean_S', 'mean_V', 'std_H', 'std_S', 'std_V', 'mean_Y', 'mean_Cr', 'mean_Cb', 'std_Y', 'std_Cr', 'std_Cb'] +
                 [f'hue_hist_{i}' for i in range(8)] +
                 ['fire_frac', 'fire_nblobs', 'fire_blob_area', 'fire_circ', 'fire_extent', 'fire_aspect', 'fire_mean_V'] +
                 ['smoke_frac', 'smoke_nblobs', 'smoke_blob_area', 'smoke_circ', 'smoke_extent', 'smoke_aspect', 'smoke_mean_V'] +
                 ['glcm_contrast', 'glcm_homogeneity', 'glcm_energy', 'glcm_correlation'] + [f'lbp_{i}' for i in range(10)] +
                 ['canny_density', 'sobel_mean', 'haar_hf_ratio', 'dark_channel_mean', 'dark_channel_p90', 'bright_frac', 'low_sat_frac'])


def image_features(rgb, hw=None, clahe=True):
    """rgb: uint8 RGB (letterboxed 256x256 allowed; hw = valid (h,w) region)."""
    if hw is not None: rgb = rgb[:hw[0], :hw[1]]
    pre = preprocess(rgb, clahe)
    hsv = cv2.cvtColor(pre, cv2.COLOR_RGB2HSV).astype(np.float32); ycc = cv2.cvtColor(pre, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    g = cv2.cvtColor(pre, cv2.COLOR_RGB2GRAY)
    f = [*hsv.reshape(-1, 3).mean(0), *hsv.reshape(-1, 3).std(0), *ycc.reshape(-1, 3)[:, [0, 1, 2]].mean(0), *ycc.reshape(-1, 3).std(0)]
    w = hsv[..., 1].ravel() / 255.0
    hh, _ = np.histogram(hsv[..., 0].ravel(), 8, (0, 180), weights=w); f += list(hh / max(hh.sum(), 1e-6))
    fire, smoke = masks(pre)
    fm, sm = fire > 0, smoke > 0
    f += [fm.mean(), *_blob_stats(fire), float(hsv[..., 2][fm].mean() / 255) if fm.any() else 0.0]
    f += [sm.mean(), *_blob_stats(smoke), float(hsv[..., 2][sm].mean() / 255) if sm.any() else 0.0]
    q = (g // 32).astype(np.uint8)
    M = graycomatrix(q, [1, 3], [0, np.pi / 2], levels=8, symmetric=True, normed=True)
    f += [float(graycoprops(M, p).mean()) for p in ['contrast', 'homogeneity', 'energy', 'correlation']]
    lbp = local_binary_pattern(g, 8, 1, 'uniform'); lh, _ = np.histogram(lbp, 10, (0, 10)); f += list(lh / lh.sum())
    LL, LH, HL, HH = D.haar_dwt2(g)
    dc = dark_channel(pre)
    f += [D.edge_density(g), float(D.gradient_magnitude(g).mean() / 100), float((LH ** 2 + HL ** 2 + HH ** 2).mean() / ((LL ** 2).mean() + 1e-6) * 100),
          float(dc.mean() / 255), float(np.percentile(dc, 90) / 255), float((hsv[..., 2] > 240).mean()), float((hsv[..., 1] < 40).mean())]
    return np.array(f, np.float32)


def stage_images(rgb):
    """Intermediate outputs for figures and the web app."""
    pre = preprocess(rgb)
    fire, smoke = masks(pre)
    over = pre.copy()
    for m, col in [(fire, (255, 60, 30)), (smoke, (80, 160, 255))]:
        for b in D.connected_blobs(m, 30):
            x, y, w, h = b['bbox']; cv2.rectangle(over, (x, y), (x + w, y + h), col, 2)
    tint = pre.copy(); tint[fire > 0] = (0.4 * tint[fire > 0] + 0.6 * np.array([255, 40, 0])).astype(np.uint8)
    tint[smoke > 0] = (0.4 * tint[smoke > 0] + 0.6 * np.array([60, 140, 255])).astype(np.uint8)
    return {'input': rgb, 'CLAHE + median': pre, 'YCbCr fire mask': cv2.cvtColor(D.fire_color_mask(pre), cv2.COLOR_GRAY2RGB),
            'grey low-texture smoke mask': cv2.cvtColor(smoke_mask(pre), cv2.COLOR_GRAY2RGB),
            'dark channel': cv2.cvtColor(dark_channel(pre), cv2.COLOR_GRAY2RGB),
            'morphology: fire (red) / smoke (blue)': tint, 'connected components': over}
