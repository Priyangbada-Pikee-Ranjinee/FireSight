"""Builds notebooks/FireSmoke_DIP_Lab.ipynb (run it, then execute with nbclient)."""
import nbformat as nbf
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Fire and Smoke Detection — CSE4462 Digital Image Processing Lab (Open-Ended Lab)

**Problem.** Detect and recognise **fire**, **smoke** and **normal** scenes from images using DIP techniques, and evaluate the system with suitable metrics.

**Known:** an RGB image (any size). Fire is bright, red-orange-yellow and has high Cr; smoke is grey (low chroma), smooth (it blurs what is behind it) and raises the haze level; normal scenes can still contain red objects, skin, sunsets, fog or grey walls (confusers).
**To determine:** the class of each image (fire / smoke / normal), where the fire or smoke is (masks, boxes, heat map), and how well the system performs (accuracy, precision, recall, F1, confusion matrix).

**Pipeline:** preprocessing (CLAHE + median) → segmentation (YCbCr fire rule, grey low-texture smoke rule, Otsu, morphology, connected components) → 55 colour / shape / texture / frequency features → classifiers (minimum-distance, Bayes, k-NN, SVM, random forest, MLP) and a CNN → evaluation.
**Extension:** the same ideas on video, where frame differencing separates real fire from pictures of fire.

All code lives in the `fsd/` package so the notebook, the experiments and the web app use exactly the same functions.
""")
code("""
import os, sys, json, csv, numpy as np, cv2, pandas as pd, matplotlib.pyplot as plt
if os.path.basename(os.getcwd()) == 'notebooks': os.chdir('..')
sys.path.insert(0, os.getcwd())
from fsd import dip_ops as D, img_features as IF
plt.rcParams.update({'figure.dpi': 110, 'font.size': 8})
def show(imgs, titles, cols=4, size=2.6, cmap='gray'):
    rows = int(np.ceil(len(imgs) / cols)); fig, ax = plt.subplots(rows, cols, figsize=(size * cols, size * 0.75 * rows)); ax = np.atleast_1d(ax).ravel()
    for a, im, t in zip(ax, imgs, titles): a.imshow(im, cmap=None if im.ndim == 3 else cmap); a.set_title(t); a.axis('off')
    for a in ax[len(imgs):]: a.axis('off')
    plt.tight_layout(); plt.show()
print('working directory:', os.getcwd())
""")
md("""
## 1. Dataset
**DeepQuestAI Fire-Smoke-Dataset** (https://github.com/DeepQuestAI/Fire-Smoke-Dataset): 3,000 web images, 1,000 per class (Fire, Smoke, Neutral), official split 900 train / 100 test per class.

Web-scraped data often repeats the same picture, so I checked every image with a 64-bit **difference hash (dHash)**. Two images are near-duplicates if their hashes differ in ≤ 4 bits. Test images that duplicate a training image were removed (otherwise the test measures memory, not recognition), and duplicate groups inside training were collapsed before making a stratified 85/15 train/validation split.
""")
code("""
pd.read_csv('report_assets/tables/T-IMG-DATA.csv')
""")
code("""
tr = np.load('data/images/train.npz'); te = np.load('data/images/test.npz'); CN = IF.CLASS_NAMES
idx = [int(np.where(tr['y'] == c)[0][k]) for c in range(3) for k in (0, 40, 80, 120)]
show([tr['x224'][i] for i in idx], [CN[tr['y'][i]] for i in idx], cols=4)
""")
md("""
## 2. Preprocessing (Task 1)
Web photos vary a lot in exposure and contrast, so before segmenting I tried the gray-level transforms, filters and histogram methods from the course and kept the ones that helped.

* **Gray-level transforms** (negative, log, gamma, contrast stretching, intensity slicing): gamma < 1 and log brighten dark images, and intensity slicing at [200, 255] isolates the brightest (flame-core) pixels.
* **Smoothing filters** (average, weighted, median, min, max, mid-point, Gaussian): a **3×3 median** removes impulse noise and JPEG speckle while keeping the edges of flames. Average and Gaussian filters blur those edges.
* **Histogram processing**: global equalisation over-amplifies sky and smoke; **CLAHE (clip limit 2.0, 8×8 tiles)** limits that. I apply it to the **Y (luminance) channel only** so that the Cr/Cb colours used by the fire rule are unchanged.
""")
code("""
im = te['x256'][int(np.where(te['y'] == 1)[0][5])]; g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
show([g, D.negative(g), D.log_transform(g), D.gamma_transform(g, 0.5), D.gamma_transform(g, 2.0), D.contrast_stretch(g), D.intensity_slice(g, 200, 255)],
     ['input', 'negative', 'log', 'gamma 0.5', 'gamma 2.0', 'contrast stretch', 'intensity slice 200-255'], cols=4)
""")
code("""
sp = D.add_salt_pepper(g, 0.05)
show([sp, D.average_filter(sp), D.weighted_filter(sp), D.median_filter(sp), D.min_filter(sp), D.max_filter(sp), D.midpoint_filter(sp), D.gaussian_filter(sp, 1.0)],
     ['salt & pepper 5%', 'average 3x3', 'weighted 3x3', 'median 3x3', 'min 3x3', 'max 3x3', 'mid-point 3x3', 'Gaussian sigma 1'], cols=4)
for name, f in [('average', D.average_filter(sp)), ('median', D.median_filter(sp)), ('Gaussian', D.gaussian_filter(sp, 1.0))]:
    print(f'{name:9s} PSNR vs clean = {cv2.PSNR(g, f):.2f} dB')
""")
code("""
show([g, D.laplacian_sharpen(g), D.unsharp_mask(g), D.high_boost(g, 2.5), np.clip(D.gradient_magnitude(g), 0, 255).astype(np.uint8)],
     ['input', 'Laplacian sharpening', 'unsharp mask', 'high-boost A=2.5', 'gradient (Sobel)'], cols=5, size=2.4)
""")
code("""
sm = te['x256'][int(np.where(te['y'] == 2)[0][7])]; gs = cv2.cvtColor(sm, cv2.COLOR_RGB2GRAY)
fig, ax = plt.subplots(2, 4, figsize=(11, 4))
for j, (img, t) in enumerate([(gs, 'smoke image'), (D.hist_equalize(gs), 'histogram equalisation'), (D.clahe(gs), 'CLAHE 2.0, 8x8'), (D.hist_match(gs, g), 'histogram matching')]):
    ax[0, j].imshow(img, cmap='gray'); ax[0, j].set_title(t); ax[0, j].axis('off'); ax[1, j].hist(img.ravel(), 64, range=(0, 255), color='k'); ax[1, j].set_yticks([])
plt.tight_layout(); plt.show()
""")
md("""
**Does preprocessing help?** The same six classifiers were trained on features from raw images and from CLAHE + median images. CLAHE + median improves test accuracy for five of the six classifiers (largest gain for the SVM, +4.4 points); k-NN is the exception (−1.0 point).
""")
code("""
cl = pd.read_csv('report_assets/tables/T-IMG-CLASSICAL.csv')
cl.pivot(index='method', columns='preprocessing', values='test_acc').round(3)
""")
md("""
## 3. Segmentation (Task 2)
* **Fire — YCbCr rule (Çelik & Demirel 2009):** `Y > Cb`, `Cr > Cb`, `Y > mean(Y)`, `Cr > mean(Cr)`, `Cb < mean(Cb)`, `|Cr − Cb| > 40`. YCbCr separates brightness from colour, so the rule is less sensitive to lighting than RGB thresholds. It is confirmed with an HSV/RGB rule (hue ≤ 30°, S ≥ 50, V ≥ 150 or R > 150 ≥ G > B).
* **Smoke — grey, low-texture rule:** chroma `max(RGB) − min(RGB) < 28` (grey), `70 < V < 235` (not black, not sky-white), and local standard deviation (7×7) `< 14` (smoke is a spatial low-pass filter: it blurs the background).
* **Dark channel** (min over colour and a 15×15 patch): haze and smoke lift it, so its mean is used as a feature.
* **Morphology:** opening (3×3 ellipse) removes isolated specks, closing (×2) fills holes. **Connected components (8-connected)** turn masks into regions with area, circularity `4πA/P²`, extent and aspect ratio.
""")
code("""
for c in [1, 2, 0]:
    i = int(np.where(te['y'] == c)[0][5]); st = IF.stage_images(te['x256'][i][:te['hw'][i][0], :te['hw'][i][1]])
    show(list(st.values()), list(st.keys()), cols=7, size=2.0)
""")
md("""
**Thresholding comparison.** Otsu's method picks the threshold that maximises between-class variance, which works when the histogram is bimodal (fire vs background on the Cr channel). Adaptive thresholding handles uneven lighting but responds to texture everywhere.
""")
code("""
cr = cv2.cvtColor(D.enhance_rgb(im), cv2.COLOR_RGB2YCrCb)[..., 1]
t_otsu, m_otsu = D.otsu(cr); t_it = D.iterative_global_threshold(cr)
fig, ax = plt.subplots(1, 5, figsize=(13, 2.4))
ax[0].imshow(cr, cmap='gray'); ax[0].set_title('Cr channel'); ax[1].hist(cr.ravel(), 64, color='k'); ax[1].axvline(t_otsu, c='r', label=f'Otsu {t_otsu:.0f}'); ax[1].axvline(t_it, c='b', ls='--', label=f'iterative {t_it:.0f}'); ax[1].legend()
ax[2].imshow(D.global_threshold(cr, 150), cmap='gray'); ax[2].set_title('global T=150'); ax[3].imshow(m_otsu, cmap='gray'); ax[3].set_title('Otsu'); ax[4].imshow(D.adaptive_threshold(cr, 31, -5), cmap='gray'); ax[4].set_title('adaptive Gaussian')
for a in ax[[0, 2, 3, 4]]: a.axis('off')
plt.tight_layout(); plt.show()
""")
code("""
lab, cen = D.kmeans_segment(im, 4); seeds = cv2.erode(D.fire_color_mask(im), np.ones((5, 5), np.uint8))
show([im, cen[lab], D.sobel_edges(g), D.canny(g), D.region_grow(im, seeds, 30), D.morph_clean(D.fire_color_mask(im))],
     ['input', 'K-means colour clusters (k=4)', 'Sobel edges', 'Canny edges', 'region growing from fire seeds', 'fire mask after opening + closing'], cols=3, size=3.2)
""")
md("""
**How good is the fire mask?** The Furg-Fire videos have hand-drawn boxes around every flame. On 81 test frames, the share of fire-mask pixels inside a true flame box, and how often the mask touches the flame at all:
""")
code("""
json.load(open('report_assets/tables/T-SEG.json'))
""")
md("""
## 4. Feature extraction (Task 2)
Each image becomes a 55-number vector:
1. **Colour:** mean/std of H, S, V, Y, Cr, Cb and a saturation-weighted 8-bin hue histogram.
2. **Fire region:** mask fraction, number of blobs, area/circularity/extent/aspect of the largest blob, mean brightness.
3. **Smoke region:** the same seven measurements on the smoke mask.
4. **Texture:** GLCM contrast, homogeneity, energy, correlation (8 gray levels, distances 1 and 3, 0° and 90°), and a 10-bin uniform LBP histogram.
5. **Edges and frequency:** Canny edge density, mean Sobel gradient, Haar-wavelet high-frequency / low-frequency energy ratio, dark-channel mean and 90th percentile, fraction of very bright and of low-saturation pixels.
""")
code("""
f = IF.image_features(im); pd.DataFrame({'feature': IF.FEATURE_NAMES, 'value': np.round(f, 4)}).head(30).T
""")
code("""
X = np.nan_to_num(np.load('data/images/feat_train_clahe.npy')); y = tr['y']
sel = ['fire_frac', 'smoke_frac', 'mean_Cr', 'dark_channel_mean', 'glcm_homogeneity', 'haar_hf_ratio']
fig, ax = plt.subplots(1, len(sel), figsize=(14, 2.6))
for a, s in zip(ax, sel):
    k = IF.FEATURE_NAMES.index(s); a.boxplot([X[y == c, k] for c in range(3)], showfliers=False); a.set_xticks([1, 2, 3], CN); a.set_title(s)
plt.tight_layout(); plt.show()
pd.read_csv('report_assets/tables/T-IMG-FEATURE-IMPORTANCE.csv').head(10)
""")
md("""
## 5. Recognition and evaluation (Task 2)
Classical classifiers on the 55 features (standardised), trained on the training split, tuned on validation, reported on the **clean test set (294 images)** and the **official test set (300)**:
* **Minimum-distance** (nearest class mean) and **Gaussian Bayes** (course week 10) are simple and fast but assume compact or Gaussian classes.
* **k-NN**, **SVM (RBF kernel, C = 10)**, **random forest (500 trees)** and a **shallow MLP (128-64)** can fit non-linear boundaries.

A **CNN** (MobileNetV3-Small pre-trained on ImageNet, fine-tuned 10 epochs, flips, crops and brightness jitter but **no hue jitter**, because hue is the main fire cue) is the neural-network classifier. **Fusion** averages the CNN and SVM probabilities.
""")
code("""
cl[cl.preprocessing == 'CLAHE+median'][['method', 'val_acc', 'test_acc', 'test_macroF1', 'test_official_acc']]
""")
code("""
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report
Xtr = np.nan_to_num(np.load('data/images/feat_train_clahe.npy')); Xte = np.nan_to_num(np.load('data/images/feat_test_clahe.npy'))
sc = StandardScaler().fit(Xtr); svm = SVC(C=10, gamma='scale').fit(sc.transform(Xtr), tr['y'])
print(classification_report(te['y'], svm.predict(sc.transform(Xte)), target_names=CN, digits=3))
""")
code("""
pd.read_csv('report_assets/tables/T-IMG-CNN.csv')
""")
code("""
import torch
from fsd.model import FireNetT
from scripts.image_cnn import to_tensor, predict
ck = torch.load('ckpts/img_cnn.pt', map_location='cpu'); cnn = FireNetT(ck['channels'], n_classes=3, pretrained=False); cnn.load_state_dict(ck['state'])
P = predict(cnn, te['x224'])
print(classification_report(te['y'], P.argmax(1), target_names=CN, digits=3))
log = json.load(open('ckpts/img_cnn_log.json')); plt.figure(figsize=(5, 2.4)); plt.plot([l['epoch'] for l in log], [l['loss'] for l in log], 'k-o', label='train loss')
plt.plot([l['epoch'] for l in log], [l['val_acc'] for l in log], 'r-o', label='val accuracy'); plt.xlabel('epoch'); plt.legend(); plt.tight_layout(); plt.show()
""")
code("""
from IPython.display import Image, display
for f in ['F-IMG-CM.png', 'F-IMG-CAM.png', 'F-IMG-ERRORS.png', 'F-IMG-FEAT-ABL.png']:
    display(Image(filename=f'report_assets/figures/{f}', width=900))
""")
md("""
**Reading the results.**
* The CNN is the best classifier (≈97% on the clean test set, far above the 85% the dataset authors reported for ResNet50), and Grad-CAM shows it looks at the flames and the smoke plume rather than the background.
* Hand-crafted DIP features reach ≈81% with an SVM. They are interpretable: the largest fire blob area, fire-mask fraction and brightness, the Cr statistics and LBP texture are the most important features.
* Most remaining errors are fire ↔ smoke, because many "smoke" photos also contain small flames and many "fire" photos contain thick smoke. A multi-label setup (fire *and* smoke) would describe these images better.
* Fusion did not beat the CNN alone here: the SVM's errors are not independent enough to help.
""")
md("""
## 6. Extension: video — real fire vs pictures of fire
A photo of a fire and a real fire look the same in one frame. Over time they differ: real flames flicker. Frame differencing `Δk = |G_t − G_{t−k}|` is a **temporal high-pass filter** that cancels anything static. Camera shake is removed first with **SIFT keypoints + RANSAC** (course week 11). A motion gate ignores fire-coloured regions that have not moved for 3 s. Dataset: 40 public videos (Furg-Fire + Intel), split by scene.
""")
code("""
for f in ['F-P6_delta_stack.png', 'F-P10_sift_gmc.png', 'F-OOD.png']:
    display(Image(filename=f'report_assets/figures/{f}', width=900))
pd.read_csv('report_assets/tables/T-OOD-AUROC.csv')[['method', 'auroc_static_print', 'auroc_static_shake', 'auroc_poster', 'auroc_screen_replay']].round(2)
""")
md("""
## 7. Conclusion
The DIP pipeline (CLAHE + median → YCbCr / grey-texture segmentation → morphology and connected components → colour, shape, texture and frequency features) recognises fire, smoke and normal images with up to ≈81% accuracy using classical classifiers, and a fine-tuned CNN reaches ≈97%. Preprocessing measurably helps. On video, frame differencing and a motion gate stop pictures of fire from raising alarms, while fire replayed on a screen remains a limitation.
""")
nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/FireSmoke_DIP_Lab.ipynb'); print('notebook written,', len(C), 'cells')
