// CSE4462 open-ended lab technical report (.docx). Numbers are read from report_assets/tables.
const fs = require('fs'), path = require('path');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType, HeadingLevel,
  ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TableLayoutType, PageBreak, TableOfContents } = require('docx');
const ROOT = path.join(__dirname, '..'), T = (f) => path.join(ROOT, 'report_assets/tables', f);
const SZ = JSON.parse(fs.readFileSync(path.join(__dirname, 'figsizes.json')));
function csv(f) { const [h, ...rows] = fs.readFileSync(T(f), 'utf8').trim().split(/\r?\n/); const H = h.split(',');
  return rows.map((r) => { const v = r.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((x) => x.replace(/,$/, '').replace(/^"|"$/g, '').replace(/""/g, '"')); return Object.fromEntries(H.map((k, i) => [k, v[i]])); }); }
const IMGD = csv('T-IMG-DATA.csv'), ICL = csv('T-IMG-CLASSICAL.csv'), ICNN = csv('T-IMG-CNN.csv'), IPC = csv('T-IMG-PERCLASS.csv');
const MAIN = csv('T-MAIN.csv'), AUR = csv('T-OOD-AUROC.csv'), CV = csv('T-CV.csv'), EFF = csv('T-EFF.csv'), OOD = csv('T-OOD.csv'), GATE = csv('T-GATE.csv');
const SEG = JSON.parse(fs.readFileSync(T('T-SEG.json'))), DEP = JSON.parse(fs.readFileSync(path.join(ROOT, 'ckpts/deploy_config.json')));
const IMP = csv('T-IMG-FEATURE-IMPORTANCE.csv');
const f3 = (v) => (+v).toFixed(3), f2 = (v) => (+v).toFixed(2), pc = (v) => (100 * +v).toFixed(1) + '%';
const icl = (m, p = 'CLAHE+median') => ICL.find((r) => r.method === m && r.preprocessing === p);
const icnn = (m, s) => ICNN.find((r) => r.method.startsWith(m) && r.set === s);
const main = (m) => MAIN.find((r) => r.method === m), aur = (m) => AUR.find((r) => r.method === m), cv = (v) => CV.find((r) => r.variant === v);
const eff = (k) => (EFF.find((r) => r.item.startsWith(k)) || {}).value;
const ood = (m, k) => (OOD.find((r) => r.method === m && r.kind === k) || {}).clip_alarm_rate;
const gate = GATE.reduce((b, g) => Math.abs(+g.eps - DEP.gate_eps) < Math.abs(+b.eps - DEP.gate_eps) ? g : b, GATE[0]);

const FONT = 'Calibri';
let figN = 0, tabN = 0;
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: 22, ...o });
const P = (parts, o = {}) => new Paragraph({ spacing: { after: 120, line: 288 }, alignment: o.align || AlignmentType.LEFT,
  children: (Array.isArray(parts) ? parts : [parts]).map((x) => typeof x === 'string' ? run(x) : x) });
const B = (t) => run(t, { bold: true }), I = (t) => run(t, { italics: true });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const L = (parts, ref = 'num') => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 60, line: 276 },
  children: (Array.isArray(parts) ? parts : [parts]).map((x) => typeof x === 'string' ? run(x) : x) });
let listId = 0; const NUMREFS = [];
function list(items) { const ref = `n${listId++}`; NUMREFS.push(ref); return items.map((it) => L(it, ref)); }
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 }, children: [new TextRun({ text: t, font: 'Cambria Math', size: 22, italics: true })] });
function fig(file, cap, w = 6.3) {
  const [a, b] = SZ[file]; const W = w * 96; figN++;
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true, children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(ROOT, 'report_assets/figures', file)), transformation: { width: Math.round(W), height: Math.round(W * b / a) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run(`Figure ${figN}. `, { bold: true, size: 19 }), run(cap, { size: 19 })] })];
}
const bd = { style: BorderStyle.SINGLE, size: 4, color: 'A0A8B0' };
function table(cap, head, rows, widths, hi = []) {
  tabN++; const tot = widths.reduce((a, b) => a + b, 0);
  const cell = (t, w, h, b) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: { top: bd, bottom: bd, left: bd, right: bd },
    shading: h ? { fill: 'E3E8ED', type: ShadingType.CLEAR, color: 'auto' } : b ? { fill: 'FCEDE9', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 40, bottom: 40, left: 90, right: 90 }, children: [new Paragraph({ children: [run(String(t), { size: 19, bold: h || b })] })] });
  return [new Paragraph({ spacing: { before: 160, after: 60 }, keepNext: true, children: [run(`Table ${tabN}. `, { bold: true, size: 19 }), run(cap, { size: 19 })] }),
    new Table({ width: { size: tot, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
      rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }), ...rows.map((r, j) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, hi.includes(j))) }))] }),
    new Paragraph({ spacing: { after: 100 }, children: [] })];
}
const nb = (t) => new Paragraph({ spacing: { after: 120 }, shading: { fill: 'F1F4F7', type: ShadingType.CLEAR, color: 'auto' }, border: { left: { style: BorderStyle.SINGLE, size: 18, color: '7A1F6C', space: 8 } },
  children: [run(t, { size: 21 })] });

const cnnT = icnn('CNN', 'test'), cnnO = icnn('CNN', 'test_official'), fusT = icnn('Fusion', 'test');
const svm = icl('SVM_RBF'), svmRaw = icl('SVM_RBF', 'none');
const B_ = [];
// ------------------------------------------------------------------ cover
B_.push(new Paragraph({ spacing: { before: 1800, after: 120 }, alignment: AlignmentType.CENTER, children: [run('University of Liberal Arts Bangladesh', { size: 26 })] }));
B_.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [run('Department of Computer Science and Engineering', { size: 24 })] }));
B_.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run('Fire and Smoke Detection Using Digital Image Processing', { bold: true, size: 40 })] }));
B_.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 }, children: [run('Open-Ended Lab Technical Report — with a video extension that tells real fire from pictures of fire', { size: 24, italics: true })] }));
for (const [k, v] of [['Course', 'CSE 4462 Digital Image Processing Lab, Section 1, Fall 2026'], ['Submitted to', 'Dewan Ahmed Muhtasim, Lecturer, Dept. of CSE'],
  ['Submitted by', 'Priyangbada Pikee Ranjinee'], ['Student ID', '[Student ID]'], ['Date of submission', '[Date]'], ['Code and app', 'firesight.zip (README inside) · GitHub: [repository link]']])
  B_.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [run(`${k}: `, { bold: true }), run(v)] }));
B_.push(new Paragraph({ children: [new PageBreak()] }));
B_.push(new Paragraph({ spacing: { after: 120 }, children: [run('Contents', { bold: true, size: 28 })] }));
B_.push(new TableOfContents('Contents', { hyperlink: true, headingStyleRange: '1-2' }));
B_.push(P(I('(Right-click the table and choose Update Field if page numbers are missing.)')));
B_.push(new Paragraph({ children: [new PageBreak()] }));

// ------------------------------------------------------------------ abstract
B_.push(H1('Abstract'));
B_.push(P(`I built a complete digital image processing pipeline that classifies an image as fire, smoke or normal. Each image is enhanced with CLAHE on the luminance channel and a 3×3 median filter, then segmented with a YCbCr fire-colour rule and a grey, low-texture smoke rule, cleaned with morphological opening and closing, and split into regions with connected-component analysis. From the masks and the whole image I extract 55 colour, shape, texture and frequency features and compare six classifiers from the course (minimum distance, Bayes, k-NN, SVM, random forest, MLP) with a fine-tuned MobileNetV3-Small CNN. On ${IMGD.find((r) => r.set === 'test (clean)').total} held-out test images of the public DeepQuestAI Fire-Smoke dataset, after removing near-duplicate images with a perceptual hash, the best hand-crafted pipeline (SVM) reaches ${pc(svm.test_acc)} accuracy and the CNN reaches ${pc(cnnT.acc)} (${pc(cnnO.acc)} on the official test set, against 85% reported by the dataset authors). CLAHE + median preprocessing improved five of the six classical classifiers (all except k-NN). As an extension I applied the same ideas to video: frame differencing with SIFT-based camera-shake removal and a motion gate stop printed pictures of fire from raising alarms, which a single-image method cannot do. A web application demonstrates photo, video, webcam and stream input with every intermediate output visible.`));

// ------------------------------------------------------------------ 1 problem
B_.push(H1('1. Problem Definition'));
B_.push(P('Fire detection by cameras is useful because cameras are already everywhere and can see flames or smoke before a ceiling detector reacts. The lab problem asks for a DIP pipeline that detects and recognises fire and smoke in images, separates them from normal scenes, and is evaluated with suitable metrics.'));
B_.push(H2('1.1 What is known'));
B_.push(...list([
  [B('Input: '), 'a colour (RGB) image of any size, taken in uncontrolled conditions (web photos: different cameras, exposure, compression and resolution).'],
  [B('Fire: '), 'bright, red-orange-yellow, high red chrominance (Cr) and high luminance at the core; irregular, ragged shape.'],
  [B('Smoke: '), 'grey (red ≈ green ≈ blue, so low chroma), medium-to-bright, and smooth. It acts like a spatial low-pass filter on whatever is behind it, so local texture and high-frequency energy drop, and it makes the scene hazier.'],
  [B('Confusers: '), 'normal images can contain red or orange objects, skin, sunsets, lamps, fog, clouds, steam and grey walls or roads. A photo or poster of a fire looks exactly like fire in a single frame.'],
]));
B_.push(H2('1.2 What needs to be determined'));
B_.push(...list([
  'The class of each image: fire, smoke or normal.',
  'Where the fire and smoke are: binary masks, bounding boxes and a CNN heat map (Grad-CAM).',
  'How well the system works: accuracy, per-class precision, recall and F1, macro-F1 and confusion matrices on images it has never seen; and which processing steps actually help.',
  'For the video extension: whether a fire is live (moving) or a still picture of fire, and how quickly an alarm is raised.',
]));
B_.push(H2('1.3 Constraints and approach'));
B_.push(P('The solution must use DIP techniques explicitly and should run on an ordinary laptop. I therefore built the classical pipeline first (enhancement → segmentation → features → classical recognition), so every step can be shown and explained, and then added a small CNN (1.5 M parameters) as the neural-network classifier and for comparison. Course outcome CO1 is covered by the preprocessing and analysis of outputs (Sections 3.2, 5.2), CO2 by segmentation, feature extraction, recognition and evaluation (Sections 3.3–3.6, 5).'));
B_.push(...fig('F-BLOCK.png', 'Overall pipeline. Top: the single-image pipeline that answers the lab problem. Bottom: the video extension.'));

// ------------------------------------------------------------------ 2 dataset
B_.push(H1('2. Dataset Collection and Preparation'));
B_.push(H2('2.1 Image dataset (main task)'));
B_.push(P(['I used the ', B('DeepQuestAI Fire-Smoke-Dataset'), ' (github.com/DeepQuestAI/Fire-Smoke-Dataset): 3,000 web images in three classes, Fire, Smoke and Neutral (normal), with an official split of 900 training and 100 test images per class. I chose it because its three classes match the lab problem exactly, it is public, and the authors report a baseline (ResNet50, 85% test accuracy) that I can compare with.']));
B_.push(P(['Web-scraped datasets often contain the same picture more than once. I computed a 64-bit ', B('difference hash (dHash)'), ' for every image: shrink to 9×8 grey pixels and record whether each pixel is brighter than its right neighbour. Two images with hashes differing in at most 4 bits were treated as near-duplicates. Test images that duplicated a training image were removed, because otherwise the test would measure memory rather than recognition. When I looked at the 6 flagged test images, 4 were true copies of training images and 2 were mostly-dark pictures that the hash cannot tell apart; removing those 2 cannot make the results look better. Duplicates inside the training set were collapsed into one image before a stratified 85/15 train/validation split.']));
B_.push(...table('Image dataset after duplicate checking.', ['Set', 'Total', 'Normal', 'Fire', 'Smoke'],
  IMGD.map((r) => [r.set, r.total, r.Neutral, r.Fire, r.Smoke]), [3700, 1200, 1200, 1200, 1200]));
B_.push(P('All images are stored twice: letterboxed to 256 px on the long side for the DIP pipeline (the aspect ratio is kept, so shapes are not distorted) and resized to 224 × 224 for the CNN.'));
B_.push(H2('2.2 Video dataset (extension)'));
B_.push(P(['For the video extension I used ', B('Furg-Fire-Dataset'), ' (github.com/steffensbola/furg-fire-dataset; 23 videos with a hand-drawn box around every flame in every frame) and ', B('Intel IoT DevKit sample videos'), ' (github.com/intel-iot-devkit/sample-videos; 17 real non-fire indoor and street scenes). I resampled all 40 videos to 10 frames per second (by timestamp, never by copying frames) and 256 × 144 pixels, giving 20,328 labelled frames. While checking the videos I found that several Furg files are cuts of the same scene (for example house2/house3), so I split the data by scene rather than by file: 18 training, 6 validation and 7 test scenes, with a check that no scene appears in two splits.']));
B_.push(P('From the test scenes only, I also generated 24 ten-second "fake fire" clips: a still fire frame held steady (printed fire), the same with hand shake, a still fire poster pasted into a live street scene, and a playing fire video pasted in as if on a screen. The correct answer for all of them is "no fire".'));

// ------------------------------------------------------------------ 3 methodology
B_.push(H1('3. Methodology'));
B_.push(H2('3.1 Why this approach'));
B_.push(P('Colour alone is the classic first cue for fire, but red objects and skin pass colour rules, and smoke has almost no colour at all. I therefore combine three kinds of evidence: colour (where fire is distinctive), region shape after segmentation (fire regions are ragged, smoke regions are large and smooth), and texture and frequency content (smoke removes fine detail). Hand-crafted features keep every decision explainable, and comparing them with a CNN shows how much a learned representation adds.'));
B_.push(H2('3.2 Preprocessing'));
B_.push(P('I tested the gray-level transforms, smoothing filters, sharpening filters and histogram methods from Weeks 2–5 and kept those that measurably helped.'));
B_.push(...list([
  [B('Gray-level transforms. '), 'Negative s = 255 − r; log s = c·log(1 + r); power-law (gamma) s = 255·(r/255)^γ; contrast stretching between the 2nd and 98th percentiles; intensity-level slicing of [200, 255]. Gamma < 1 and log brighten dark night scenes; slicing isolates the brightest flame cores (Figure 2).'],
  [B('Smoothing. '), 'Average, weighted (1-2-1), median, minimum, maximum, mid-point and Gaussian filters on an image with 5% salt-and-pepper noise (Figure 3). The 3×3 median filter gave 35.8 dB PSNR, against 25.9 dB for the average filter and 26.9 dB for Gaussian σ = 1, because the median rejects impulse values instead of spreading them. I therefore use a 3×3 median to remove JPEG speckle without blurring flame edges.'],
  [B('Sharpening. '), 'Laplacian sharpening, unsharp masking and high-boost filtering (A = 2.5) emphasise edges (Figure 4). I did not keep sharpening in the pipeline because it amplifies JPEG noise inside smoke, where the useful cue is precisely the lack of edges.'],
  [B('Histogram processing. '), 'Global histogram equalisation over-stretches bright skies and smoke; CLAHE limits the contrast gain per tile. I apply CLAHE (clip limit 2.0, 8 × 8 tiles) to the Y channel only, so the Cr/Cb chrominance used by the fire rule is not changed. Histogram matching is shown for comparison (Figure 5).'],
]));
B_.push(...fig('F-P2_gray_level_transforms.png', 'Gray-level transforms on a dark (night) frame.', 5.8));
B_.push(...fig('F-P3_smoothing_filters.png', 'Smoothing filters on 5% salt-and-pepper noise. The median filter removes the impulses best.', 5.8));
B_.push(...fig('F-P4_sharpening.png', 'Sharpening: Laplacian, unsharp mask, high-boost and Sobel gradient magnitude.', 6.2));
B_.push(...fig('F-P5_histograms.png', 'Histogram equalisation, CLAHE and histogram matching with their histograms.', 6.0));
B_.push(H2('3.3 Segmentation'));
B_.push(H3('Fire mask (YCbCr colour model)'));
B_.push(P('YCbCr separates luminance (Y) from chrominance (Cb, Cr), so a rule on Cb and Cr is less affected by lighting than an RGB threshold. Following Çelik and Demirel [1], a pixel is fire-coloured when'));
B_.push(EQ('Y > Cb,   Cr > Cb,   Y > mean(Y),   Cr > mean(Cr),   Cb < mean(Cb),   |Cr − Cb| > 40'));
B_.push(P('To reduce false positives the result is intersected with an HSV rule (hue ≤ 30° or ≥ 340°, S ≥ 50, V ≥ 150) or Chen\'s RGB rule (R > 150, R ≥ G > B) [2].'));
B_.push(H3('Smoke mask (grey, smooth regions)'));
B_.push(P('Smoke has little colour and little texture. A pixel is smoke-like when'));
B_.push(EQ('max(R,G,B) − min(R,G,B) < 28,    70 < V < 235,    σ_7×7(gray) < 14'));
B_.push(P('The first test asks for a grey pixel, the second excludes black shadows and white sky, and the third uses the local standard deviation in a 7 × 7 window as a texture measure: smoke blurs what lies behind it. Fire pixels (dilated by 5 × 5) are removed from the smoke mask. I also compute the dark channel (minimum over the three colours and a 15 × 15 patch), which rises in hazy and smoky images.'));
B_.push(H3('Thresholding, morphology and connected components'));
B_.push(P('Otsu\'s method chooses the threshold that maximises the between-class variance of the histogram and works well on bimodal histograms such as the Cr channel of a fire image. On a frame-difference image of a static scene the histogram is unimodal, and Otsu then splits pure noise, so I add a noise floor (minimum threshold of 10 grey levels) there. Each mask is then cleaned with morphological opening (3 × 3 ellipse, removes isolated specks smaller than the element) followed by two closings (fills small holes and joins broken flame parts). 8-connected component labelling turns the mask into regions, from which I measure area, circularity 4πA/P², extent (area / bounding-box area) and aspect ratio, and draw bounding boxes (Figure 6).'));
B_.push(...fig('F-IMG-STAGES.png', 'Segmentation stages for a normal, a fire and a smoke test image: input, CLAHE + median, YCbCr fire mask, grey low-texture smoke mask, dark channel, cleaned masks (fire red, smoke blue) and connected-component boxes.'));
B_.push(P('Figure 6 also shows two weaknesses that I return to in Section 6: skin passes the fire colour rule (normal image), and a grey road passes the smoke rule (smoke image). This is why the masks are used as features for a classifier rather than as the final answer.'));
B_.push(...fig('F-P7_thresholding.png', 'Global, Otsu and adaptive thresholding of a frame-difference image. The histogram is unimodal, which is why Otsu needs a noise floor here.', 6.2));
B_.push(...fig('F-P9_kmeans_region_hough.png', 'Other segmentation methods from Week 9: K-means colour clustering, region growing from fire seeds, and Hough lines (which find a screen\'s straight edges).', 5.8));
B_.push(...fig('F-P11_morphology_cca.png', 'Morphology on a fire mask: erosion, dilation, opening, closing and connected-component boxes (green) against the ground-truth flame box (cyan).', 5.8));
B_.push(H2('3.4 Feature extraction'));
B_.push(P('Each image is described by 55 numbers:'));
B_.push(...list([
  [B('Colour (20): '), 'mean and standard deviation of H, S, V, Y, Cr and Cb, and an 8-bin hue histogram weighted by saturation, so grey pixels do not vote for a hue.'],
  [B('Fire region (7): '), 'fraction of fire pixels, number of fire blobs, area, circularity, extent and aspect ratio of the largest blob, and its mean brightness.'],
  [B('Smoke region (7): '), 'the same seven measurements for the smoke mask.'],
  [B('Texture (14): '), 'grey-level co-occurrence matrix (GLCM) contrast, homogeneity, energy and correlation (8 grey levels, distances 1 and 3, angles 0° and 90°), and a 10-bin uniform local binary pattern (LBP) histogram.'],
  [B('Edges and frequency (7): '), 'Canny edge density, mean Sobel gradient magnitude, Haar-wavelet high-frequency to low-frequency energy ratio, dark-channel mean and 90th percentile, fraction of very bright pixels (V > 240) and fraction of grey pixels (S < 40).'],
]));
B_.push(H2('3.5 Recognition'));
B_.push(P('Features are standardised (zero mean, unit variance, fitted on the training set only). I compare the classifiers from Week 10 and some stronger ones:'));
B_.push(...list([
  [B('Minimum-distance classifier: '), 'assign the class whose mean feature vector is nearest (Euclidean).'],
  [B('Gaussian Bayes classifier: '), 'assume each feature is Gaussian within a class and pick the class with the highest posterior.'],
  [B('k-nearest neighbours: '), 'k = 5, majority vote.'],
  [B('Support vector machine: '), 'RBF kernel, C = 10, γ = 1/(n_features·var).'],
  [B('Random forest: '), '500 trees, minimum 2 samples per leaf; also gives feature importances.'],
  [B('Multi-layer perceptron: '), 'two hidden layers (128, 64), L2 penalty 10⁻³, early stopping.'],
  [B('CNN: '), 'MobileNetV3-Small pre-trained on ImageNet, last layer replaced by a 3-class layer, fine-tuned for 10 epochs (AdamW, learning rate 5×10⁻⁴, one-cycle schedule, batch 32, label smoothing 0.05). Augmentation: random crops (70–100% of the image), horizontal flips and brightness/contrast changes. I deliberately used no hue jitter, because hue is the main evidence for fire. Grad-CAM [3] shows which pixels drove the decision.'],
  [B('Fusion: '), 'the average of the CNN and SVM class probabilities.'],
]));
B_.push(H2('3.6 Evaluation'));
B_.push(P('All choices (features, classifier settings, the best CNN epoch) were made on the validation set. Results are reported once on the clean test set and, for comparison with the dataset authors, on the official test set. Metrics: accuracy; per-class precision = TP/(TP+FP), recall = TP/(TP+FN) and F1 = 2PR/(P+R); macro-F1 (mean of the three F1 values, so each class counts equally); and confusion matrices. To check the segmentation itself, I compared the fire mask with the hand-drawn flame boxes of the Furg videos.'));
B_.push(H2('3.7 Extension: video and pictures of fire'));
B_.push(P('A single image cannot tell a real fire from a photograph of one. A video can, because real flames flicker. For every frame t I compute grey frame differences at lags 1, 2 and 4 and the temporal variance over the last 5 frames:'));
B_.push(EQ('Δ_k = | G_t − W(G_{t−k}) |,      V = (1/5) Σ ( W(G_{t−i}) − Ḡ )²'));
B_.push(P('Differencing is a temporal high-pass filter: anything static cancels, while flicker survives. Before differencing, camera shake is removed (W) by matching SIFT keypoints between frames (Week 11), keeping matches that pass Lowe\'s ratio test, and fitting a similarity transform with RANSAC. These four motion channels are stacked with the RGB image into a 7-channel CNN, which I also trained with synthetic "still fire" examples labelled no-fire. Finally, a motion gate suppresses the alarm when the fire-coloured region has almost no motion over the last 3 seconds (Figures 10 and 11).'));
B_.push(...fig('F-P6_delta_stack.png', 'Video input channels for a real fire, smoke and fire, a printed (static) fire and a normal scene. The printed fire has fire colour but almost no temporal signal.', 6.0));
B_.push(...fig('F-P10_sift_gmc.png', 'SIFT matches between frames t−4 and t of a hand-held video; the frame difference before and after SIFT + RANSAC motion compensation (mean drops from 20.1 to 7.6 grey levels).', 6.2));

// ------------------------------------------------------------------ 4 implementation
B_.push(H1('4. Implementation Details'));
B_.push(...table('Software and hardware.', ['Item', 'Used'], [
  ['Language', 'Python 3'], ['Image processing', 'OpenCV (colour spaces, filters, CLAHE, Otsu, morphology, connected components, SIFT, RANSAC), NumPy'],
  ['Features', 'scikit-image (GLCM, LBP), own Haar DWT and dark channel'], ['Classifiers', 'scikit-learn (minimum distance, Bayes, k-NN, SVM, random forest, MLP)'],
  ['Deep learning', 'PyTorch, MobileNetV3-Small ImageNet weights (d-li14/mobilenetv3.pytorch), own Grad-CAM'], ['Web app', 'Flask back end, HTML/CSS/JavaScript front end'],
  ['Hardware', `2-core CPU, no GPU (all results in this report); a Kaggle GPU notebook is included for longer training`]], [2400, 6700]));
B_.push(P('The code is organised as a small package so that the notebook, the experiments and the web app all call the same functions:'));
B_.push(...list([
  [B('fsd/dip_ops.py: '), 'every classical operator, each tagged with the syllabus week it comes from.'],
  [B('fsd/img_features.py: '), 'preprocessing, fire and smoke masks, the 55 features and the stage images.'],
  [B('fsd/window.py, fsd/pipeline.py: '), 'video channels, motion gate and the streaming detector.'],
  [B('scripts/: '), 'dataset building, experiments, figures; notebooks/FireSmoke_DIP_Lab.ipynb: the executed step-by-step notebook.'],
  [B('app/: '), 'the FireSight web application (Section 5.6).'],
]));
B_.push(H2('4.1 Parameter choices and justification'));
B_.push(...table('Parameters and why they were chosen.', ['Parameter', 'Value', 'Why'], [
  ['CLAHE clip limit, tiles', '2.0, 8 × 8', 'Common default; enough local contrast without amplifying noise in flat sky/smoke. Applied to Y only to keep Cr/Cb for the fire rule.'],
  ['Median filter', '3 × 3', 'Highest PSNR of all smoothing filters tested (35.8 dB vs 25.9 dB average); keeps flame edges.'],
  ['Fire rule margin |Cr − Cb|', '> 40', 'Rejects pale orange walls and skin with weak chrominance while keeping saturated flames.'],
  ['Smoke chroma / V range / texture', '< 28 / 70–235 / σ < 14', 'Grey but not black shadow or white sky; smoke blurs detail so local σ is low. Set from these properties and checked visually on training images, never on test images.'],
  ['Morphology element', '3 × 3 ellipse (fire), 5 × 5 (smoke)', 'Removes specks smaller than the element; smoke regions are larger so a bigger element is safe.'],
  ['Minimum blob area', '30 px (images), 8–25 px (video)', 'Ignores single-pixel noise components at 256 px resolution.'],
  ['Otsu noise floor', '10 grey levels', 'Otsu splits noise on unimodal (static-scene) difference histograms.'],
  ['dHash duplicate distance', '≤ 4 of 64 bits', 'Catches re-encoded or resized copies. Visual check of the 6 flagged test images: 4 true duplicates, 2 mostly-dark images the hash confuses (removing them can only make the test harder).'],
  ['SVM C, kernel', '10, RBF', 'Validation accuracy 82.3% for C = 10 and C = 100, 81.5% for C = 1; I kept the smaller C. RBF fits non-linear class boundaries.'],
  ['CNN epochs, learning rate', '10, 5×10⁻⁴', 'Validation accuracy peaked at epoch 7 (98.0%) and that checkpoint is used; later epochs did not improve it.'],
  ['Video rate, size', '10 fps, 256 × 144', 'Enough temporal resolution for flicker sub-band energy (Nyquist 5 Hz); runs in real time on a CPU.'],
  ['Frame-difference lags', '1, 2, 4 frames', '0.1–0.4 s covers fast flicker and slower flame growth.'],
  ['Motion-gate ε', `${f2(DEP.gate_eps)} grey levels`, `Keeps ${pc(gate.fire_frames_kept)} of real fire frames on validation video; static images fall below it.`],
], [2500, 1900, 4700]));

// ------------------------------------------------------------------ 5 results
B_.push(H1('5. Experimental Results'));
B_.push(H2('5.1 Fire / smoke / normal classification'));
const methods = [['MinDistance', 'Minimum-distance (DIP features)'], ['Bayes_Gaussian', 'Gaussian Bayes (DIP features)'], ['kNN_k5', 'k-NN, k = 5 (DIP features)'],
  ['RandomForest', 'Random forest (DIP features)'], ['MLP_NN', 'MLP (DIP features)'], ['SVM_RBF', 'SVM, RBF (DIP features)']];
B_.push(...table('Classification results. Clean test set = 294 images; official test set = 300 images.', ['Method', 'Validation acc.', 'Test acc.', 'Test macro-F1', 'Official test acc.'],
  [...methods.map(([k, n]) => { const r = icl(k); return [n, f3(r.val_acc), f3(r.test_acc), f3(r.test_macroF1), f3(r.test_official_acc)]; }),
   ['CNN, MobileNetV3-Small', f3(icnn('CNN', 'val').acc), f3(cnnT.acc), f3(cnnT.macroF1), f3(cnnO.acc)],
   ['Fusion: CNN + SVM', f3(icnn('Fusion', 'val').acc), f3(fusT.acc), f3(fusT.macroF1), f3(icnn('Fusion', 'test_official').acc)],
   ['ResNet50 (dataset authors)', '–', '–', '–', '0.850']], [3400, 1400, 1300, 1500, 1500], [6]));
B_.push(...table('Per-class precision, recall and F1 on the clean test set.', ['Method', 'Class', 'Precision', 'Recall', 'F1', 'Images'],
  IPC.map((r) => [r.method, r.cls, f3(r.precision), f3(r.recall), f3(r.f1), r.support]), [3000, 1300, 1200, 1200, 1100, 1100]));
B_.push(...fig('F-IMG-CM.png', 'Confusion matrices on the clean test set.', 6.2));
B_.push(...fig('F-IMG-CAM.png', 'Grad-CAM of the CNN on test images: it focuses on the flames (top) and on the smoke plume (bottom).', 6.2));
B_.push(...fig('F-IMG-ERRORS.png', 'Test images the fused model got wrong. Most errors are fire ↔ smoke on images that contain both.', 6.0));
B_.push(H2('5.2 Does preprocessing help?'));
B_.push(...table('Test accuracy with and without CLAHE + median preprocessing (same features and classifiers).', ['Classifier', 'No preprocessing', 'CLAHE + median', 'Change'],
  methods.map(([k, n]) => { const a = +icl(k, 'none').test_acc, b = +icl(k).test_acc; return [n.replace(' (DIP features)', ''), f3(a), f3(b), (b - a >= 0 ? '+' : '') + (100 * (b - a)).toFixed(1) + ' pts']; }),
  [3400, 1900, 1900, 1900]));
B_.push(...fig('F-IMG-FEAT-ABL.png', 'Left: the 15 most important DIP features (random forest). Right: test accuracy with and without preprocessing.', 6.3));
B_.push(H2('5.3 Segmentation quality'));
B_.push(P(`On ${SEG.frames} test frames of the Furg videos, which have hand-drawn flame boxes, ${pc(SEG.mask_pixels_inside_gt_box)} of the fire-mask pixels lie inside a true flame box, and the mask touches the flame in ${pc(SEG.frames_with_mask_hit)} of frames. The mask covers only ${pc(SEG.gt_box_fraction_covered)} of each box, which is expected: boxes are rectangles that include dark gaps and smoke, while the colour rule only marks flame pixels. So the fire mask is precise but conservative.`));
B_.push(H2('5.4 Video extension results'));
B_.push(P(`On the 7 held-out video scenes, all methods detected all three test fires. The hand-crafted features with a random forest reached frame-level AUC ${f3(main('RandomForest').auc)} and F1 ${f3(main('RandomForest').f1)}; my 7-channel CNN reached AUC ${f3(main('CNN_rgbdv_sn').auc)} and raised its first alarm ${f2(main('CNN_rgbdv_sn').delay_s)} s after the fire appeared. With five-fold cross-validation by scene, the random forest was the most stable (AUC ${f3(cv('RandomForest').auc_mean)} ± ${f3(cv('RandomForest').auc_std)}), while the CNNs varied a lot between folds (${f3(cv('rgbdv_sn').auc_mean)} ± ${f3(cv('rgbdv_sn').auc_std)}) because 40 videos are few for a neural network.`));
B_.push(...table('Can the system tell real fire from fake fire? AUROC between real test fire frames and each fake-fire set (1 = always ranks the real fire higher, 0.5 = cannot tell).', ['Method', 'Printed fire', 'Printed, shaky', 'Poster in scene', 'Fire on a screen'],
  [['CNN_rgb', 'CNN, colour only'], ['CNN_rgbdv', 'CNN, colour + motion channels'], ['CNN_rgbdv_sn', 'CNN, colour + motion + still-fire training'], ['CNN_dv', 'CNN, motion channels only'], ['RandomForest', 'Random forest, DIP features']]
    .map(([k, n]) => { const r = aur(k); return [n, f2(r.auroc_static_print), f2(r.auroc_static_shake), f2(r.auroc_poster), f2(r.auroc_screen_replay)]; }), [3700, 1350, 1350, 1350, 1350], [2]));
B_.push(P(`The motion gate removes every alarm on printed fire (${ood('CNN_rgbdv_sn', 'static_print')} → ${ood('CNN_rgbdv_sn +gate', 'static_print')} of clips alarmed) and reduces shaky prints to ${ood('CNN_rgbdv_sn +gate', 'static_shake')}, while keeping ${pc(gate.fire_frames_kept)} of real-fire frames. Fire playing on a screen is not rejected by any method (Figure 16).`));
B_.push(...fig('F-OOD.png', 'Fire probability over time on three fake-fire clips. Shaded: motion gate closed. On the shaky print, colour-only models stay near 0.9 while the model trained with still-fire examples stays near 0.1.', 6.2));
B_.push(H2('5.5 Speed'));
B_.push(P(`On a 2-core laptop-class CPU the image pipeline takes about 0.15 s per photo including all DIP stages and Grad-CAM. For video, the CNN forward pass takes ${eff('CNN rgbdv: forward')} ms, SIFT motion compensation ${eff('SIFT+RANSAC')} ms (ORB: ${eff('ORB+RANSAC')} ms), and the whole streaming step ${eff('full streaming step')} ms, i.e. ${eff('streaming throughput')} frames per second, faster than the 10 fps it needs.`));
B_.push(H2('5.6 Web application'));
B_.push(P('FireSight (python app/server.py) lets the examiner upload a photo and see the class, the CNN and SVM probabilities, the Grad-CAM heat map and all DIP stages; or play a video, webcam or OBS/RTMP stream and watch a fire-score timeline that can be clicked to inspect the pipeline at any moment (Figures 17 and 18).'));
B_.push(...fig('F-APP-photo.png', 'Photo mode: a held-out test image classified as fire, with probabilities and pipeline stages.', 6.0));
B_.push(...fig('F-APP-poster.png', 'Video mode: a fire poster in a street scene. The fire-colour score is high, but the motion gate marks it as a still image (violet band) and no alarm is raised.', 6.0));

// ------------------------------------------------------------------ 6 analysis
B_.push(H1('6. Analysis and Discussion'));
B_.push(...list([
  [B('Preprocessing matters, and for a reason. '), `CLAHE + median improved five of the six classical classifiers (SVM ${pc(svmRaw.test_acc)} → ${pc(svm.test_acc)}). CLAHE evens out exposure, so the brightness- and texture-based features mean the same thing in dark and bright photos; the median filter removes JPEG speckle that would otherwise look like texture inside smoke. Equalising only the Y channel was important: it leaves the Cr/Cb values that the fire rule depends on unchanged.`],
  [B('YCbCr is a better colour space for fire than RGB. '), 'Fire pixels sit in a compact region of the Cb–Cr plane regardless of brightness. The weakness is skin and orange objects, which share that region (Figure 6, normal image); shape and texture features are what let the classifier correct these cases.'],
  [B('Smoke is detected through what it removes. '), 'Smoke behaves like a spatial low-pass filter: GLCM homogeneity rises and Haar high-frequency energy and edge density fall where smoke covers the scene (the Canny edges disappear under smoke in the notebook’s edge gallery). This frequency-domain view explains why texture features (LBP, GLCM) rank high in Figure 15.'],
  [B('Otsu needs a bimodal histogram. '), 'It works on the Cr channel of a fire image, where flame and background form two peaks, but on frame differences of a still scene the histogram has a single noise peak and Otsu would split noise. The noise floor fixes this.'],
  [B('Morphology turns pixels into objects. '), 'Opening removes specks smaller than the structuring element, closing joins the broken parts of a flame, and connected components give region shape. Fire regions have low circularity and extent (ragged), which the random forest uses.'],
  [B('Why the CNN wins on images. '), `It learns colour, texture and context together from millions of ImageNet images before seeing any fire. It reached ${pc(cnnT.acc)} against ${pc(svm.test_acc)} for the best hand-crafted pipeline. The DIP features are still valuable: they are interpretable, fast, need no GPU and were the more reliable choice on the small video dataset.`],
  [B('Most errors are fire ↔ smoke. '), 'Many smoke photos also show small flames and many fire photos show thick smoke, so a single label is sometimes ambiguous (Figure 14).'],
  [B('Time is the missing cue in single images. '), 'A photo of a fire and a fire look identical in one frame. Frame differencing (a temporal high-pass filter) and the motion gate solve this for printed fire and posters. Interestingly, simply giving the CNN motion channels was not enough: it kept relying on colour until it was also trained on still fire images labelled no-fire.'],
]));

// ------------------------------------------------------------------ 7-9
B_.push(H1('7. Conclusion'));
B_.push(P(`I designed and implemented a complete DIP pipeline for fire and smoke detection: CLAHE and median preprocessing, YCbCr fire and grey-texture smoke segmentation with Otsu thresholding, morphology and connected components, 55 colour, shape, texture and frequency features, and six classical classifiers plus a CNN. The best hand-crafted pipeline classifies fire, smoke and normal images with ${pc(svm.test_acc)} accuracy, and the fine-tuned CNN reaches ${pc(cnnT.acc)}, above the published baseline for this dataset. Preprocessing improved five of the six classical classifiers; only k-NN, which compares raw feature distances, lost 1 point. The video extension shows that temporal processing lets the system ignore pictures of fire, something no single-image method can do.`));
B_.push(H1('8. Limitations'));
B_.push(...list([
  'The image dataset is web photos. Real CCTV images (low resolution, night, infrared, compression) may perform worse.',
  'Each image has one label, but many images contain both fire and smoke.',
  'Colour rules confuse skin, sunsets and orange lights with fire, and grey roads, walls, fog and steam with smoke.',
  'Smoke-only video, steam and fog were not evaluated in the video part, because the Furg labels cover flames only.',
  'The video test set is small (7 scenes) and the fake-fire clips are synthetic composites.',
  'A fire video playing on a screen really moves, so neither the motion features nor the gate can reject it.',
  'All training ran on a CPU with short schedules. The CNN results, especially on video, would likely improve with longer GPU training.',
  'Very small, distant fires (a few pixels at 256 px) are below the working resolution.',
]));
B_.push(H1('9. Future Improvements'));
B_.push(...list([
  'Treat fire and smoke as two separate yes/no outputs (multi-label) instead of one of three classes.',
  'Collect and label real CCTV footage, including night and infrared, and smoke-only, steam and fog videos.',
  'Detect screens with Hough lines (straight bezel edges) and moiré patterns to reject replayed fire.',
  'Use a pixel-level segmentation network for exact fire and smoke regions.',
  'Train longer on a GPU (notebook provided), and try temporal models such as a ConvLSTM on top of the frame-difference channels.',
  'Deploy on a small edge device (Raspberry Pi / Jetson) using the fast ORB variant of motion compensation.',
]));

// ------------------------------------------------------------------ refs + appendix
B_.push(H1('References'));
['T. Çelik and H. Demirel, "Fire detection in video sequences using a generic color model," Fire Safety Journal, vol. 44, no. 2, pp. 147–158, 2009.',
 'T.-H. Chen, P.-H. Wu, and Y.-C. Chiou, "An early fire-detection method based on image processing," Proc. IEEE ICIP, 2004, pp. 1707–1710.',
 'R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," Proc. IEEE ICCV, 2017, pp. 618–626.',
 'B. U. Töreyin, Y. Dedeoğlu, U. Güdükbay, and A. E. Çetin, "Computer vision based method for real-time fire and flame detection," Pattern Recognition Letters, vol. 27, no. 1, pp. 49–58, 2006.',
 'B. U. Töreyin, Y. Dedeoğlu, and A. E. Çetin, "Wavelet based real-time smoke detection in video," Proc. EUSIPCO, 2005.',
 'K. He, J. Sun, and X. Tang, "Single image haze removal using dark channel prior," IEEE Trans. Pattern Anal. Mach. Intell., vol. 33, no. 12, pp. 2341–2353, 2011.',
 'N. Otsu, "A threshold selection method from gray-level histograms," IEEE Trans. Syst., Man, Cybern., vol. 9, no. 1, pp. 62–66, 1979.',
 'K. Zuiderveld, "Contrast limited adaptive histogram equalization," in Graphics Gems IV, Academic Press, 1994, pp. 474–485.',
 'R. M. Haralick, K. Shanmugam, and I. Dinstein, "Textural features for image classification," IEEE Trans. Syst., Man, Cybern., vol. 3, no. 6, pp. 610–621, 1973.',
 'T. Ojala, M. Pietikäinen, and T. Mäenpää, "Multiresolution gray-scale and rotation invariant texture classification with local binary patterns," IEEE Trans. Pattern Anal. Mach. Intell., vol. 24, no. 7, pp. 971–987, 2002.',
 'D. G. Lowe, "Distinctive image features from scale-invariant keypoints," Int. J. Comput. Vis., vol. 60, no. 2, pp. 91–110, 2004.',
 'A. Howard et al., "Searching for MobileNetV3," Proc. IEEE/CVF ICCV, 2019, pp. 1314–1324.',
 'C. R. Steffens, R. N. Rodrigues, and S. S. da C. Botelho, "An unconstrained dataset for non-stationary video based fire detection," Proc. LARS-SBR, 2015, pp. 25–30.',
 'DeepQuestAI, "Fire-Smoke-Dataset," GitHub repository, 2019. https://github.com/DeepQuestAI/Fire-Smoke-Dataset',
 'R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. Pearson, 2018.',
].forEach((r, i) => B_.push(new Paragraph({ spacing: { after: 60 }, indent: { left: 440, hanging: 440 }, children: [run(`[${i + 1}] ${r}`, { size: 20 })] })));
B_.push(H1('Appendix A. Where each lab topic is used'));
B_.push(...table('Course topics and their role in this project.', ['Lab topic', 'Operators implemented', 'Role'], [
  ['Week 1 basics', 'reading, channels, ROI, colour conversion', 'loading, RGB/HSV/YCbCr/grey channels'], ['Week 2 gray-level transforms', 'negative, log, gamma, contrast stretch, intensity slicing', 'night enhancement; bright-core slicing (Fig. 2)'],
  ['Week 3 smoothing', 'average, weighted, median, min, max, mid-point, Gaussian', '3×3 median in the pipeline (Fig. 3)'], ['Week 4 sharpening', 'Laplacian, unsharp, high-boost, Sobel', 'compared, Sobel used as a feature (Fig. 4)'],
  ['Week 5 histograms', 'equalisation, CLAHE, matching', 'CLAHE on Y in the pipeline (Fig. 5)'], ['Week 6 thresholding', 'global, iterative, adaptive, Otsu', 'motion and colour masks (Fig. 7)'],
  ['Week 8 edges', 'Sobel, Laplacian, Canny', 'edge-density and gradient features'], ['Week 9 Hough, region growing, K-means', 'Hough lines, seeded region growing, K-means', 'compared segmentations; screen-edge cue (Fig. 8)'],
  ['Week 10 classification', 'minimum distance, Bayes, neural networks', 'Table 4 classifiers and the CNN'], ['Week 11 SIFT', 'keypoints, ratio test, RANSAC', 'camera-shake removal in video (Fig. 11)'],
  ['Week 12 morphology', 'erosion, dilation, opening, closing, connected components', 'mask cleanup, region shape, boxes (Fig. 9)'], ['Frequency domain', 'Haar DWT, FFT, temporal spectrum', 'smoke high-frequency loss; flicker'],
], [2500, 3600, 3000]));
B_.push(H1('Appendix B. How to run'));
B_.push(...list([
  'Install Python 3.10–3.12, then in the project folder run: pip install -r requirements.txt',
  'Start the app: python app/server.py and open http://127.0.0.1:5000',
  'Open notebooks/FireSmoke_DIP_Lab.ipynb to see every step with its outputs.',
  'To rebuild the data and results from scratch, follow SETUP_GUIDE.md (download links and the exact commands).',
]));

const doc = new Document({ creator: 'Priyangbada Pikee Ranjinee', title: 'Fire and Smoke Detection Using Digital Image Processing',
  styles: { default: { document: { run: { font: FONT, size: 22 } } }, paragraphStyles: [
    { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 30, bold: true, color: '3A1446' }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
    { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 25, bold: true, color: '18232E' }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } }] },
  numbering: { config: NUMREFS.map((ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 520, hanging: 360 } } } }] })) },
  features: { updateFields: true },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [run('CSE 4462 Open-Ended Lab · Fire and Smoke Detection · ', { size: 18, color: '5A6875' }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: B_ }] });
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, 'CSE4462_FireSmoke_Lab_Report.docx'), b); console.log('report written:', figN, 'figures,', tabN, 'tables'); });
