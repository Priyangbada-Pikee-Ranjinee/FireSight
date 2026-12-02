"""Generate the DIP intermediate-output gallery (report figures F-P*), one per syllabus week."""
import json, os, sys
import cv2, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import dip_ops as D
from fsd import window as Wn

OUT = 'report_assets/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'figure.dpi': 150})


def load(vid, d='data/videos'):
    z = np.load(f'{d}/{vid}.npz'); c = np.load(f'data/cache/{vid}.npz')
    return z['rgb'], c['gray'], c['A'], json.loads(str(z['boxes']))


def grid(imgs, titles, fname, cols, cmap='gray', suptitle=None):
    rows = int(np.ceil(len(imgs) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(2.1 * cols, 1.35 * rows + (0.3 if suptitle else 0)))
    ax = np.atleast_1d(ax).ravel()
    for a, im, t in zip(ax, imgs, titles):
        a.imshow(im, cmap=None if im.ndim == 3 else cmap); a.set_title(t); a.axis('off')
    for a in ax[len(imgs):]: a.axis('off')
    if suptitle: fig.suptitle(suptitle, fontsize=9)
    fig.tight_layout(); fig.savefig(f'{OUT}/{fname}', bbox_inches='tight'); plt.close(fig)
    print('saved', fname)


def main():
    rgbF, grF, AF, bxF = load('furg_house1'); tF = 200
    rgbS, grS, AS, _ = load('furg_car2'); tS = 40           # heavy smoke scene
    rgbN, grN, AN, _ = load('intel_store-aisle-detection'); tN = 200
    zp = np.load('data/ood/ood_static_print_00.npz')['rgb']; cp = np.load('data/cache/ood_static_print_00.npz')
    rgbP, grP, AP = zp, cp['gray'], cp['A']; tP = 50
    f, g = rgbF[tF], grF[tF]
    night = np.load('data/videos/furg_hand_held_batteries_night.npz')['rgb'][100]; gn = D.to_gray(night)

    # F-P1 colour spaces
    ycc = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb); hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    grid([f, g, ycc[..., 0], ycc[..., 1], ycc[..., 2], hsv[..., 0], hsv[..., 1], hsv[..., 2]],
         ['RGB', 'Gray', 'Y', 'Cr', 'Cb', 'H', 'S', 'V'], 'F-P1_color_spaces.png', 4)
    # F-P2 Week 2 gray-level transforms (on night frame)
    grid([gn, D.negative(gn), D.log_transform(gn), D.gamma_transform(gn, 0.4), D.gamma_transform(gn, 2.0),
          D.contrast_stretch(gn), D.intensity_slice(gn, 200, 255)],
         ['input (night)', 'negative', 'log', 'gamma 0.4', 'gamma 2.0', 'contrast stretch', 'intensity slice [200,255]'],
         'F-P2_gray_level_transforms.png', 4)
    # F-P3 Week 3 smoothing on salt&pepper
    sp = D.add_salt_pepper(g, 0.05)
    grid([sp, D.average_filter(sp), D.weighted_filter(sp), D.median_filter(sp), D.min_filter(sp), D.max_filter(sp),
          D.midpoint_filter(sp), D.gaussian_filter(sp, 1.0)],
         ['salt & pepper 5%', 'average 3x3', 'weighted 3x3', 'median 3x3', 'min 3x3', 'max 3x3', 'midpoint 3x3', 'Gaussian s=1'],
         'F-P3_smoothing_filters.png', 4)
    # F-P4 Week 4 sharpening
    grid([g, D.laplacian_sharpen(g), D.unsharp_mask(g), D.high_boost(g, 2.5), np.clip(D.gradient_magnitude(g), 0, 255).astype(np.uint8)],
         ['input', 'Laplacian sharpen', 'unsharp mask', 'high-boost A=2.5', 'gradient |Sobel|'], 'F-P4_sharpening.png', 5)
    # F-P5 Week 5 histograms
    fig, ax = plt.subplots(2, 4, figsize=(9, 3.4))
    ref = grF[50]
    for j, (im, t) in enumerate([(gn, 'night input'), (D.hist_equalize(gn), 'hist. equalisation'), (D.clahe(gn), 'CLAHE clip=2, 8x8'),
                                 (D.hist_match(gn, ref), 'hist. matching to day frame')]):
        ax[0, j].imshow(im, cmap='gray'); ax[0, j].set_title(t); ax[0, j].axis('off')
        ax[1, j].hist(im.ravel(), 64, (0, 255), color='k'); ax[1, j].set_yticks([])
    fig.tight_layout(); fig.savefig(f'{OUT}/F-P5_histograms.png', bbox_inches='tight'); plt.close(fig); print('saved F-P5')
    # F-P6 temporal deltas: fire / smoke / static print / normal  (core contribution)
    rows, titles = [], []
    for name, rgb, gr, A, t in [('real fire', rgbF, grF, AF, tF), ('smoke+fire', rgbS, grS, AS, tS),
                                ('printed fire (static)', rgbP, grP, AP, tP), ('normal scene', rgbN, grN, AN, tN)]:
        x = Wn.build_window(rgb, gr, A, t)
        rows += [rgb[t], x[3], x[4], x[5], x[6]]
        titles += [name, 'D1 |Gt-Gt-1|', 'D2', 'D4', 'temporal var V']
    fig, ax = plt.subplots(4, 5, figsize=(10.5, 5.2))
    for a, im, t in zip(ax.ravel(), rows, titles):
        a.imshow(im, cmap='inferno', vmin=0, vmax=1.5) if im.ndim == 2 else a.imshow(im); a.set_title(t); a.axis('off')
    fig.tight_layout(); fig.savefig(f'{OUT}/F-P6_delta_stack.png', bbox_inches='tight'); plt.close(fig); print('saved F-P6')
    # F-P7 Week 6 thresholding of |delta|
    d1 = cv2.absdiff(grF[tF], D.warp(grF[tF - 2], Wn.compose_to_t(AF, tF, 2)))
    t_otsu, m_otsu = D.otsu(d1); t_it = D.iterative_global_threshold(d1)
    fig, ax = plt.subplots(1, 5, figsize=(11, 2))
    ax[0].imshow(d1, cmap='inferno'); ax[0].set_title('|D2| fire scene')
    ax[1].hist(d1.ravel(), 64, (0, 64), color='k'); ax[1].axvline(t_otsu, c='r', label=f'Otsu {t_otsu:.0f}'); ax[1].axvline(t_it, c='b', ls='--', label=f'iterative {t_it:.0f}'); ax[1].legend(fontsize=6); ax[1].set_title('histogram (unimodal!)')
    ax[2].imshow(D.global_threshold(d1, 20), cmap='gray'); ax[2].set_title('global T=20')
    ax[3].imshow(m_otsu, cmap='gray'); ax[3].set_title(f'Otsu T={t_otsu:.0f}')
    ax[4].imshow(D.adaptive_threshold(d1, 31, -8), cmap='gray'); ax[4].set_title('adaptive Gaussian')
    for a in ax[[0, 2, 3, 4]]: a.axis('off')
    fig.tight_layout(); fig.savefig(f'{OUT}/F-P7_thresholding.png', bbox_inches='tight'); plt.close(fig); print('saved F-P7')
    # F-P8 Week 8 edges + smoke HF energy
    grid([g, D.sobel_edges(g), D.laplacian_edges(g), D.canny(g), grS[tS], D.canny(grS[tS])],
         ['input', 'Sobel', 'Laplacian (LoG)', 'Canny', 'smoke scene', 'Canny (edges lost under smoke)'], 'F-P8_edges.png', 3)
    # F-P9 Week 9 K-means + region growing + Hough
    lab, cen = D.kmeans_segment(f, 4); km = cen[lab]
    seeds = cv2.erode(D.fire_color_mask(f), np.ones((5, 5), np.uint8)); rg = D.region_grow(f, seeds, 30)
    scr = np.load('data/ood/ood_screen_replay_00.npz')['rgb'][50].copy(); hl = scr.copy()
    for x1, y1, x2, y2 in D.hough_lines(D.to_gray(scr), 40): cv2.line(hl, (x1, y1), (x2, y2), (0, 255, 0), 1)
    grid([f, km, seeds, rg, scr, hl], ['input', 'K-means k=4 (colour)', 'seed = eroded fire mask', 'region growing (Lab tol 30)',
                                       'screen-replay OOD', 'Hough lines (screen bezel cue)'], 'F-P9_kmeans_region_hough.png', 3)
    # F-P10 Week 11 SIFT GMC on hand-held clip
    rgbH, grH, AH, _ = load('furg_hand_held_winnebago'); tH = 150
    sift = cv2.SIFT_create(300); k1, d1_ = sift.detectAndCompute(grH[tH - 4], None); k2, d2_ = sift.detectAndCompute(grH[tH], None)
    mm = [a for a, b in cv2.BFMatcher().knnMatch(d1_, d2_, k=2) if a.distance < 0.75 * b.distance]
    vis = cv2.drawMatches(rgbH[tH - 4], k1, rgbH[tH], k2, mm[:40], None, flags=2)
    raw = cv2.absdiff(grH[tH], grH[tH - 4]); comp = cv2.absdiff(grH[tH], D.warp(grH[tH - 4], Wn.compose_to_t(AH, tH, 4)))
    fig = plt.figure(figsize=(10, 2.3)); gs = fig.add_gridspec(1, 4)
    a = fig.add_subplot(gs[0, :2]); a.imshow(vis); a.set_title(f'SIFT matches t-4 -> t (Lowe ratio, {len(mm)} kept)'); a.axis('off')
    a = fig.add_subplot(gs[0, 2]); a.imshow(raw, cmap='inferno', vmin=0, vmax=60); a.set_title(f'|D4| no GMC  mean={raw.mean():.1f}'); a.axis('off')
    a = fig.add_subplot(gs[0, 3]); a.imshow(comp, cmap='inferno', vmin=0, vmax=60); a.set_title(f'|D4| SIFT+RANSAC GMC  mean={comp.mean():.1f}'); a.axis('off')
    fig.tight_layout(); fig.savefig(f'{OUT}/F-P10_sift_gmc.png', bbox_inches='tight'); plt.close(fig); print('saved F-P10')
    # F-P11 Week 12 morphology + CCA -> boxes
    raw_m = cv2.bitwise_and(D.fire_color_mask(f), D.otsu_with_floor(cv2.absdiff(grF[tF], grF[tF - 2]), 8)[1])
    raw_m = cv2.dilate(raw_m, np.ones((2, 2), np.uint8))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    op = cv2.morphologyEx(raw_m, cv2.MORPH_OPEN, se); cl = cv2.morphologyEx(op, cv2.MORPH_CLOSE, se, iterations=3)
    bx = f.copy()
    for b in D.connected_blobs(cl, 15):
        x, y, w, h = b['bbox']; cv2.rectangle(bx, (x, y), (x + w, y + h), (0, 255, 0), 1)
    for x, y, w, h in bxF[tF]: cv2.rectangle(bx, (int(x), int(y)), (int(x + w), int(y + h)), (255, 255, 0), 1)
    grid([D.fire_color_mask(f), raw_m, D.min_filter(raw_m), D.max_filter(raw_m), op, cl, bx],
         ['YCbCr fire colour', 'colour AND Otsu|D2|', 'erosion', 'dilation', 'opening', 'closing', 'CCA boxes (green) vs GT (cyan)'],
         'F-P11_morphology_cca.png', 4)
    # F-P12 frequency: temporal FFT of fire ROI vs static print, DWT smoke
    x, y, w, h = [int(v) for v in bxF[tF][0]] if bxF[tF] else (100, 50, 30, 30)
    fire_series = [grF[i][y:y + h, x:x + w].mean() for i in range(tF - 63, tF + 1)]
    print_series = [grP[i][40:80, 100:150].mean() for i in range(0, 64)]
    ff, FF = D.temporal_spectrum(fire_series, 10); fp, FP = D.temporal_spectrum(print_series, 10)
    LL, LH, HL, HH = D.haar_dwt2(grS[5]); LLs, LHs, HLs, HHs = D.haar_dwt2(grS[tS + 100])
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.2))
    ax[0].plot(ff, FF, 'r', label='real fire ROI'); ax[0].plot(fp, FP, 'k', label='printed fire ROI'); ax[0].set_xlabel('Hz (fs=10, Nyquist=5)'); ax[0].set_title('temporal spectrum of ROI mean'); ax[0].legend(fontsize=6)
    ax[1].imshow(D.fft_magnitude(g), cmap='gray'); ax[1].set_title('2-D FFT log|F| (fire frame)'); ax[1].axis('off')
    ax[2].imshow(np.abs(HH), cmap='gray', vmax=20); ax[2].set_title(f'Haar HH, clearer frame E={D.hf_energy(grS[5]):.0f}'); ax[2].axis('off')
    ax[3].imshow(np.abs(HHs), cmap='gray', vmax=20); ax[3].set_title(f'Haar HH, smoky frame E={D.hf_energy(grS[tS+100]):.0f}'); ax[3].axis('off')
    fig.tight_layout(); fig.savefig(f'{OUT}/F-P12_frequency.png', bbox_inches='tight'); plt.close(fig); print('saved F-P12')


if __name__ == '__main__':
    main()
