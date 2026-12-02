"""Classical Digital Image Processing operators used by the pipeline.

Every function is mapped to a CSE4462 syllabus lesson (see SYLLABUS_MAP at the bottom).
Convention: colour images are RGB uint8 unless the name says bgr; gray is uint8 or float32.
The SAME functions are imported by the training scripts and the web app, which
guarantees train/inference preprocessing parity.
"""
import cv2
import numpy as np

# ---------------------------------------------------------------- Week 2: gray-level transforms
def negative(g):            return 255 - g
def log_transform(g, c=None):
    g = g.astype(np.float32); c = c or 255.0 / np.log1p(max(g.max(), 1))
    return np.clip(c * np.log1p(g), 0, 255).astype(np.uint8)
def gamma_transform(g, gamma=0.5, c=1.0):
    return np.clip(255.0 * c * (g.astype(np.float32) / 255.0) ** gamma, 0, 255).astype(np.uint8)
def contrast_stretch(g, lo_pct=2, hi_pct=98):
    lo, hi = np.percentile(g, [lo_pct, hi_pct]); hi = max(hi, lo + 1)
    return np.clip((g.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
def intensity_slice(g, a=180, b=255, highlight=255, keep_bg=True):
    out = g.copy() if keep_bg else np.zeros_like(g)
    out[(g >= a) & (g <= b)] = highlight
    return out

# ---------------------------------------------------------------- Week 3: smoothing filters
def average_filter(g, k=3):   return cv2.blur(g, (k, k))
def weighted_filter(g):       return cv2.filter2D(g, -1, np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16)
def median_filter(g, k=3):    return cv2.medianBlur(g, k)
def min_filter(g, k=3):       return cv2.erode(g, np.ones((k, k), np.uint8))
def max_filter(g, k=3):       return cv2.dilate(g, np.ones((k, k), np.uint8))
def midpoint_filter(g, k=3):
    return ((min_filter(g, k).astype(np.uint16) + max_filter(g, k)) // 2).astype(np.uint8)
def gaussian_filter(g, sigma=1.0):
    return cv2.GaussianBlur(g, (0, 0), sigma)

# ---------------------------------------------------------------- Week 4: sharpening / noise removal
def laplacian_sharpen(g, c=-1.0):
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=1)
    return np.clip(g.astype(np.float32) + c * lap, 0, 255).astype(np.uint8)
def unsharp_mask(g, sigma=1.5, k=1.0):           # high-boost when k > 1
    blur = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma)
    return np.clip(g + k * (g - blur), 0, 255).astype(np.uint8)
def high_boost(g, A=2.0, sigma=1.5):  return unsharp_mask(g, sigma, A)
def gradient_magnitude(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)
def add_salt_pepper(g, p=0.03, seed=0):
    r = np.random.default_rng(seed).random(g.shape); o = g.copy(); o[r < p / 2] = 0; o[r > 1 - p / 2] = 255
    return o

# ---------------------------------------------------------------- Week 5: histograms
def hist_equalize(g):  return cv2.equalizeHist(g)
def clahe(g, clip=2.0, tiles=8):  return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(g)
def hist_match(src, ref):
    s_vals, s_idx, s_cnt = np.unique(src.ravel(), return_inverse=True, return_counts=True)
    r_vals, r_cnt = np.unique(ref.ravel(), return_counts=True)
    s_cdf = np.cumsum(s_cnt) / src.size; r_cdf = np.cumsum(r_cnt) / ref.size
    return np.interp(s_cdf, r_cdf, r_vals)[s_idx].reshape(src.shape).astype(np.uint8)
def enhance_rgb(rgb, clip=2.0):
    """CLAHE on the luminance (Y) channel only, so chromaticity used by fire rules is untouched."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb); ycc[..., 0] = clahe(ycc[..., 0], clip)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)

# ---------------------------------------------------------------- Week 6: thresholding
def global_threshold(g, t=127):  return ((g > t) * 255).astype(np.uint8)
def iterative_global_threshold(g, eps=0.5):      # Gonzalez basic global thresholding
    t = float(g.mean())
    while True:
        m1 = g[g > t].mean() if (g > t).any() else t; m2 = g[g <= t].mean() if (g <= t).any() else t
        tn = 0.5 * (m1 + m2)
        if abs(tn - t) < eps: return tn
        t = tn
def otsu(g):
    t, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU); return t, m
def adaptive_threshold(g, block=31, C=-5):
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)
def otsu_with_floor(g, floor=12):
    """Otsu fails on unimodal histograms (static scene: no motion) -> enforce a noise floor."""
    t, _ = otsu(g); t = max(t, floor); return t, ((g > t) * 255).astype(np.uint8)

# ---------------------------------------------------------------- Week 8: edges
def sobel_edges(g):     return np.clip(gradient_magnitude(g), 0, 255).astype(np.uint8)
def laplacian_edges(g): return np.clip(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (3, 3), 0), cv2.CV_32F)), 0, 255).astype(np.uint8)
def canny(g, lo=50, hi=150): return cv2.Canny(g, lo, hi)
def edge_density(g):    return float((canny(g) > 0).mean())

# ---------------------------------------------------------------- Week 9: Hough, region growing, k-means
def hough_lines(g, thresh=60):
    e = canny(g); L = cv2.HoughLinesP(e, 1, np.pi / 180, thresh, minLineLength=min(g.shape) // 4, maxLineGap=5)
    return [] if L is None else np.asarray(L).reshape(-1, 4).astype(int).tolist()
def region_grow(rgb, seed_mask, tol=40.0, max_iter=50):
    """Grow fire regions from high-confidence seeds into colour-similar neighbours (8-conn)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    reg = seed_mask > 0
    if not reg.any(): return reg.astype(np.uint8) * 255
    mean = lab[reg].mean(0); k = np.ones((3, 3), np.uint8)
    for _ in range(max_iter):
        ring = (cv2.dilate(reg.astype(np.uint8), k) > 0) & ~reg
        add = ring & (np.linalg.norm(lab - mean, axis=2) < tol)
        if not add.any(): break
        reg |= add
    return reg.astype(np.uint8) * 255
def kmeans_segment(rgb, k=4, seed=0):
    Z = rgb.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, lab, cen = cv2.kmeans(Z, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 3, cv2.KMEANS_PP_CENTERS)
    return lab.reshape(rgb.shape[:2]), cen.astype(np.uint8)

# ---------------------------------------------------------------- Week 11: SIFT (global motion compensation)
_SIFT = None; _ORB = None
def estimate_global_motion(prev_g, cur_g, method='sift', max_kp=300):
    """Similarity transform mapping prev -> cur from keypoint matches + RANSAC. Identity on failure."""
    global _SIFT, _ORB
    if method == 'sift':
        _SIFT = _SIFT or cv2.SIFT_create(nfeatures=max_kp); det = _SIFT; norm = cv2.NORM_L2
    else:
        _ORB = _ORB or cv2.ORB_create(nfeatures=max_kp); det = _ORB; norm = cv2.NORM_HAMMING
    k1, d1 = det.detectAndCompute(prev_g, None); k2, d2 = det.detectAndCompute(cur_g, None)
    I = np.float32([[1, 0, 0], [0, 1, 0]])
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8: return I, 0
    m = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [a for a, *b in m if b and a.distance < 0.75 * b[0].distance]   # Lowe ratio test
    if len(good) < 8: return I, len(good)
    p1 = np.float32([k1[x.queryIdx].pt for x in good]); p2 = np.float32([k2[x.trainIdx].pt for x in good])
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if A is None or inl.sum() < 8: return I, 0
    return A.astype(np.float32), int(inl.sum())
def warp(g, A):
    return cv2.warpAffine(g, A, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

# ---------------------------------------------------------------- Week 12: morphology + connected components
def morph_clean(mask, k=3, open_iter=1, close_iter=2):
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se, iterations=open_iter)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, se, iterations=close_iter)
def connected_blobs(mask, min_area=12):
    n, lab, st, cen = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < min_area: continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        per = max(cv2.arcLength(cnts[0], True), 1e-6)
        out.append(dict(bbox=[int(x), int(y), int(w), int(h)], area=int(a), centroid=cen[i].tolist(),
                        circularity=float(4 * np.pi * a / per ** 2), extent=float(a / (w * h)),
                        aspect=float(w / max(h, 1))))
    return out

# ---------------------------------------------------------------- Colour models for fire (Chen'04, Celik'09)
def fire_color_mask(rgb, t1=0, t2=0):
    """Celik & Demirel YCbCr rule:  Y>Cb, Cr>Cb, Y>mean(Y), Cr>mean(Cr), Cb<mean(Cb), plus |Cb-Cr| margin."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = (Y > Cb + t1) & (Cr > Cb + t2) & (Y > Y.mean()) & (Cr > Cr.mean()) & (Cb < Cb.mean()) & (np.abs(Cb - Cr) > 40)
    return (m * 255).astype(np.uint8)
def fire_color_mask_hsv(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)   # OpenCV H in [0,180)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (((H <= 30) | (H >= 170)) & (S >= 50) & (V >= 150)).astype(np.uint8) * 255
def fire_color_mask_rgb(rgb, RT=190):          # Chen et al. 2004
    R, G, B = [rgb[..., i].astype(np.int16) for i in range(3)]
    return ((R > RT) & (R >= G) & (G > B)).astype(np.uint8) * 255

# ---------------------------------------------------------------- Temporal operators (frame differencing)
def to_gray(rgb):  return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
def frame_deltas(grays, ks=(1, 2, 4), gmc=True, method='sift'):
    """grays: list of uint8 frames, last one is t.  Returns dict k -> |G_t - warp(G_{t-k})| (uint8).
    Differencing is a temporal high-pass filter: static content cancels, flicker survives."""
    gt = grays[-1]; out = {}
    for k in ks:
        gp = grays[-1 - k]
        if gmc:
            A, _ = estimate_global_motion(gp, gt, method); gp = warp(gp, A)
        out[k] = cv2.absdiff(gt, gp)
    return out
def temporal_variance(grays):
    st = np.stack(grays).astype(np.float32); return st.var(0)
def motion_history(deltas, rho=0.9):
    H = np.zeros_like(deltas[0], np.float32)
    for d in deltas: H = np.maximum(rho * H, d.astype(np.float32))
    return H
def temporal_spectrum(series, fps):
    s = np.asarray(series, np.float32); s = s - s.mean()
    F = np.abs(np.fft.rfft(s * np.hanning(len(s)))); f = np.fft.rfftfreq(len(s), 1.0 / fps)
    return f, F

# ---------------------------------------------------------------- Frequency domain: Haar DWT (smoke theory)
def haar_dwt2(g):
    g = g.astype(np.float32); h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2; g = g[:h, :w]
    a, b, c, d = g[0::2, 0::2], g[0::2, 1::2], g[1::2, 0::2], g[1::2, 1::2]
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2   # LL, LH, HL, HH
def hf_energy(g):
    _, LH, HL, HH = haar_dwt2(g); return float((LH ** 2 + HL ** 2 + HH ** 2).mean())
def fft_magnitude(g):
    F = np.fft.fftshift(np.fft.fft2(g.astype(np.float32))); return np.log1p(np.abs(F))

# ---------------------------------------------------------------- Static-imagery OOD gate
def long_baseline_motion(grays_long, roi_mask=None, gmc=True, method='orb'):
    """Mean |G_t - warp(G_{t-L})| inside the ROI over a 2-5 s baseline.  ~0 for printed/static fire."""
    g0, gt = grays_long[0], grays_long[-1]
    if gmc:
        A, _ = estimate_global_motion(g0, gt, method); g0 = warp(g0, A)
    st = np.stack([warp(g, estimate_global_motion(g, gt, method)[0]) if gmc else g
                   for g in grays_long[::max(1, len(grays_long) // 6)]]).astype(np.float32)
    sd = st.std(0)
    if roi_mask is not None and (roi_mask > 0).sum() > 10:
        return float(sd[roi_mask > 0].mean())
    return float(sd.mean())


SYLLABUS_MAP = {
    'W2 Gray-level transforms': ['negative', 'log_transform', 'gamma_transform', 'contrast_stretch', 'intensity_slice'],
    'W3 Smoothing filters': ['average_filter', 'weighted_filter', 'median_filter', 'min_filter', 'max_filter', 'midpoint_filter', 'gaussian_filter'],
    'W4 Sharpening / noise removal': ['laplacian_sharpen', 'unsharp_mask', 'high_boost', 'gradient_magnitude'],
    'W5 Histogram processing': ['hist_equalize', 'clahe', 'hist_match', 'enhance_rgb'],
    'W6 Thresholding': ['global_threshold', 'iterative_global_threshold', 'otsu', 'adaptive_threshold', 'otsu_with_floor'],
    'W8 Edge detection': ['sobel_edges', 'laplacian_edges', 'canny', 'edge_density'],
    'W9 Hough / region growing / K-means': ['hough_lines', 'region_grow', 'kmeans_segment'],
    'W10 Classification': ['see scripts/classical.py: minimum-distance, Bayes, NN'],
    'W11 SIFT': ['estimate_global_motion'],
    'W12 Morphology': ['morph_clean', 'connected_blobs', 'min_filter', 'max_filter'],
}
