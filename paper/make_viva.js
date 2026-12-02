// Viva preparation sheet (.docx): numbered Q&A, comparison table, memory hooks, cram sheet.
const fs = require('fs'), path = require('path');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType, HeadingLevel, ShadingType, BorderStyle, LevelFormat, TableLayoutType, PageBreak } = require('docx');
const F = 'Calibri';
const r = (t, o = {}) => new TextRun({ text: t, font: F, size: 22, ...o });
const P = (parts, o = {}) => new Paragraph({ spacing: { after: 100, line: 276 }, ...o, children: (Array.isArray(parts) ? parts : [parts]).map((x) => typeof x === 'string' ? r(x) : x) });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: F })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: F })] });
let refs = [], k = 0;
const list = (items, start) => { const ref = `l${k++}`; refs.push(ref); return items.map((it) => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 60, line: 276 }, children: (Array.isArray(it) ? it : [it]).map((x) => typeof x === 'string' ? r(x) : x) })); };
const bd = { style: BorderStyle.SINGLE, size: 4, color: 'A0A8B0' };
function table(head, rows, widths) {
  const cell = (t, w, h) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: { top: bd, bottom: bd, left: bd, right: bd }, shading: h ? { fill: 'E3E8ED', type: ShadingType.CLEAR, color: 'auto' } : undefined,
    margins: { top: 40, bottom: 40, left: 90, right: 90 }, children: [new Paragraph({ children: [r(t, { size: 20, bold: h })] })] });
  return [new Table({ width: { size: widths.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }), ...rows.map((rw) => new TableRow({ children: rw.map((c, i) => cell(c, widths[i])) }))] }), P('')];
}
const hook = (t) => new Paragraph({ spacing: { after: 120 }, shading: { fill: 'FCEDE9', type: ShadingType.CLEAR, color: 'auto' }, children: [r('Memory hook: ', { bold: true, color: 'A12614' }), r(t, { italics: true })] });

const QA = [
  ['Problem', [
    ['What problem did you solve?', 'Classify an image as fire, smoke or normal using DIP techniques, show where the fire or smoke is, and measure how well it works. As an extension, tell a real fire in video from a picture of fire.'],
    ['What is "known" and what is "to be determined"?', 'Known: an RGB image; fire is bright, red-orange, high Cr; smoke is grey, smooth and hazy; confusers like skin, sunsets and fog. To determine: the class, the location (masks, boxes, Grad-CAM) and the performance (accuracy, P, R, F1, confusion matrix).'],
    ['Why is this a hard problem?', 'Fire colour also appears in skin, sunsets and lamps; smoke looks like fog, clouds, steam and grey walls; and a photo of a fire is identical to a fire in one frame.'],
  ]],
  ['Dataset', [
    ['Which dataset did you use and why?', 'DeepQuestAI Fire-Smoke-Dataset: 3,000 images, 1,000 per class (fire, smoke, neutral). Its three classes match the problem exactly, it is public, and it has a published baseline (ResNet50, 85%).'],
    ['Why did you check for duplicates?', 'Web datasets repeat images. A test image copied from training measures memory, not recognition. I used dHash (difference hash): 73 duplicates inside training, 6 test images copied from training, all removed: 294 clean test images.'],
    ['How does dHash work?', 'Shrink to 9×8 grey pixels, compare each pixel with its right neighbour (brighter = 1), giving 64 bits. Near-duplicates differ in ≤ 4 bits (Hamming distance). It fails on very dark images: 2 of the 6 flagged pairs were false matches, which can only make my test harder.'],
    ['How did you split the data?', 'Official train → 85% train, 15% validation (stratified, duplicates kept together). Official test, cleaned, for the final result. For video: split by scene, because some videos are cuts of the same scene.'],
  ]],
  ['Preprocessing', [
    ['Why CLAHE and not plain histogram equalisation?', 'Global equalisation stretches bright sky and smoke too much. CLAHE equalises small tiles and clips the histogram (clip limit 2.0), so contrast gain is limited and noise is not amplified.'],
    ['Why apply CLAHE to the Y channel only?', 'Y is brightness; Cb and Cr are colour. The fire rule uses Cb and Cr, so changing only Y improves contrast without changing the colours the rule depends on.'],
    ['Why a median filter instead of an average filter?', 'Median rejects impulse noise instead of spreading it, and keeps edges. On 5% salt-and-pepper noise: median 35.8 dB PSNR, average 25.9 dB, Gaussian 26.9 dB.'],
    ['Did preprocessing actually help?', 'Yes for 5 of 6 classifiers. SVM: 76.2% → 80.6%. k-NN was the exception (−1.0 point), because it compares raw distances and some feature scales shifted.'],
    ['Why did you not keep sharpening?', 'Laplacian / unsharp / high-boost amplify JPEG noise inside smoke, where the useful cue is the absence of edges.'],
  ]],
  ['Segmentation and features', [
    ['Explain the fire colour rule.', 'Çelik & Demirel YCbCr rule: Y > Cb, Cr > Cb, Y > mean(Y), Cr > mean(Cr), Cb < mean(Cb), plus |Cr − Cb| > 40. YCbCr separates brightness from colour, so it is less sensitive to lighting than RGB thresholds.'],
    ['How do you find smoke?', 'Grey pixels (max − min of RGB < 28), not black or white (70 < V < 235), and smooth (local 7×7 standard deviation < 14), because smoke blurs what is behind it.'],
    ['What is the dark channel and why use it?', 'The minimum over R, G, B and a 15×15 patch (He et al.). Clear images have dark pixels somewhere; haze and smoke lift them, so its mean rises with smoke.'],
    ['When does Otsu fail?', 'Otsu maximises between-class variance and assumes a bimodal histogram. On a frame difference of a static scene the histogram has one noise peak, so I add a noise floor of 10 grey levels.'],
    ['What do opening and closing do?', 'Opening (erosion then dilation) removes specks smaller than the structuring element. Closing (dilation then erosion) fills small holes and joins broken parts. I use a 3×3 ellipse for fire.'],
    ['What features did you extract?', '55: colour statistics and hue histogram (20), fire and smoke region shape (14), texture GLCM + LBP (14), edges and frequency: Canny, Sobel, Haar energy, dark channel, bright and grey fractions (7).'],
    ['Which features mattered most?', 'Random forest: largest fire-blob area, an LBP texture bin, fire-mask fraction, fire brightness, and Cr statistics.'],
    ['How good is the fire mask?', 'Against hand-drawn flame boxes on 81 video frames: 86% of mask pixels are inside a flame box, and the mask hits the flame in 93% of frames. It covers only 20% of each box because boxes include smoke and dark gaps.'],
  ]],
  ['Recognition and results', [
    ['Which classifiers did you compare?', 'Minimum-distance and Gaussian Bayes (week 10), k-NN, SVM (RBF, C = 10), random forest (500 trees), MLP (128-64), and a CNN (MobileNetV3-Small).'],
    ['What were the results?', 'Clean test: CNN 96.9%, SVM on DIP features 80.6%, random forest 75.9%, Bayes 62.6%, minimum distance 60.5%. Official test: CNN 96.7% vs 85% for the authors’ ResNet50.'],
    ['Why is the CNN so much better?', 'It was pre-trained on ImageNet, so it already knows edges, textures and objects, and it learns colour, texture and context together. Hand-crafted features describe only what I designed them to.'],
    ['Then why bother with DIP features?', 'They are explainable, fast, need no GPU, and on the small video dataset they were more reliable than the CNN (random forest AUC 0.919 ± 0.037 across 5 folds).'],
    ['What mistakes does the system make?', 'Mostly fire ↔ smoke, because many photos contain both. A multi-label setup (fire yes/no, smoke yes/no) would fix the labelling problem.'],
    ['What is macro-F1?', 'The average of the per-class F1 scores, so each class counts equally regardless of size.'],
    ['What is Grad-CAM?', 'Weights the last convolutional feature maps by the average gradient of the class score and keeps the positive part: L = ReLU(Σ α_k A^k). It shows which pixels pushed the decision.'],
    ['Why no hue jitter in augmentation?', 'Hue is the main evidence for fire. Shifting hue could turn a flame blue and teach the network the wrong thing.'],
  ]],
  ['Video extension', [
    ['How do you tell a real fire from a photo of fire?', 'Over time. Frame difference |G_t − G_{t−k}| is a temporal high-pass filter: static content cancels, flicker survives. A motion gate ignores fire-coloured regions that have not moved for 3 seconds.'],
    ['Why SIFT?', 'Hand-held cameras move, which creates false differences everywhere. SIFT keypoints + Lowe ratio test + RANSAC fit the camera motion; warping the old frame first cut false motion from 20.1 to 7.6 grey levels.'],
    ['What was the surprising finding?', 'Giving the CNN motion channels was not enough: it still scored a printed fire like a real one (AUROC 0.42). Only after training with still-fire images labelled "no fire" did it use motion (0.69). The explicit DIP features (0.94) and the gate (0% alarms on prints) worked best.'],
    ['What does it still get wrong?', 'Fire playing on a screen, because it really moves. Hough lines (straight screen edges) and moiré patterns are possible future cues.'],
  ]],
];

const B = [];
B.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [r('Viva Preparation — Fire and Smoke Detection', { bold: true, size: 36 })] }));
B.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [r('CSE 4462 Open-Ended Lab · answers in my own words, with the numbers to quote', { italics: true })] }));
H1; QA.forEach(([sec, qs]) => { B.push(H1(sec)); qs.forEach(([q, a], i) => { B.push(P([r(`Q${i + 1}. `, { bold: true, color: '3A1446' }), r(q, { bold: true })])); B.push(P(a, { indent: { left: 360 } })); }); });
B.push(new Paragraph({ children: [new PageBreak()] }));
B.push(H1('Comparison tables'));
B.push(H2('Classifiers'));
B.push(...table(['Method', 'Idea', 'Test acc.', 'Strength', 'Weakness'], [
  ['Minimum distance', 'nearest class mean', '60.5%', 'simplest, fast', 'assumes round, separate classes'],
  ['Gaussian Bayes', 'max posterior, Gaussian features', '62.6%', 'probabilistic, fast', 'assumes independent Gaussian features'],
  ['k-NN (k = 5)', 'majority of 5 nearest', '67.7%', 'no training', 'sensitive to feature scale'],
  ['Random forest', '500 voting decision trees', '75.9%', 'feature importance, robust', 'less accurate than SVM here'],
  ['SVM (RBF)', 'max-margin boundary in kernel space', '80.6%', 'best hand-crafted result', 'slower, needs C/γ tuning'],
  ['CNN (MobileNetV3)', 'learned features, ImageNet start', '96.9%', 'best accuracy, Grad-CAM', 'black box, needs more data'],
], [1800, 2300, 1000, 1900, 2100]));
B.push(H2('Preprocessing choices'));
B.push(...table(['Option', 'Kept?', 'Why'], [
  ['Histogram equalisation', 'No', 'over-stretches sky and smoke'], ['CLAHE on Y', 'Yes', 'local contrast, colours unchanged'],
  ['Average / Gaussian filter', 'No', 'blurs flame edges; 25.9 / 26.9 dB'], ['Median 3×3', 'Yes', '35.8 dB, keeps edges'],
  ['Sharpening', 'No', 'amplifies noise inside smoke'], ['Gamma / log', 'Shown', 'helps dark night frames'],
], [3000, 1200, 4900]));
B.push(H1('Memory hooks'));
B.push(hook('“Fire is RED in Cr, smoke is GREY and SMOOTH.” — the two segmentation rules in seven words.'));
B.push(hook('“Smoke is a blur filter.” — it lowers texture, edges and Haar high-frequency energy, and raises the dark channel.'));
B.push(hook('“Otsu needs two hills.” — bimodal histogram; one hill (static scene) needs a noise floor.'));
B.push(hook('“Open to clean, close to fill.” — opening removes specks, closing fills holes.'));
B.push(hook('“Median for pepper.” — impulse noise: median beats average (35.8 vs 25.9 dB).'));
B.push(hook('“97 / 81 / 85.” — CNN, best DIP pipeline (SVM), dataset authors’ baseline.'));
B.push(hook('“A photo can’t flicker.” — the whole video extension in four words.'));
B.push(new Paragraph({ children: [new PageBreak()] }));
B.push(H1('Cram sheet'));
B.push(...list([
  'Data: 3,000 images, 3 classes; dHash removed 6 leaked test images → 294 clean test; train 2,232 / val 395.',
  'Preprocess: CLAHE (2.0, 8×8) on Y + median 3×3. Helped 5 of 6 classifiers (SVM +4.4 pts).',
  'Fire: Y>Cb, Cr>Cb, Y>Ȳ, Cr>C̄r, Cb<C̄b, |Cr−Cb|>40. Smoke: chroma<28, 70<V<235, local σ<14.',
  'Clean-up: opening + 2× closing (3×3 ellipse), 8-connected components, blobs ≥ 30 px.',
  'Features: 55 = colour 20 + shape 14 + texture 14 + edge/frequency 7.',
  'Results (clean test): CNN 96.9% · SVM 80.6% · RF 75.9% · k-NN 67.7% · Bayes 62.6% · min-dist 60.5%.',
  'Official test: CNN 96.7% vs ResNet50 85% (authors).',
  'Fire mask vs ground-truth boxes: 86% of mask pixels inside, 93% of frames hit.',
  'Video: 40 videos, 31 scenes, 10 fps, 256×144; SIFT + RANSAC cut false motion 20.1 → 7.6.',
  'Real vs printed fire (AUROC): colour CNN 0.49 · motion CNN 0.42 · + still-fire training 0.69 · RF 0.94. Gate: 83% → 0% alarms on prints.',
  'Limits: web photos, single label, skin/fog confusers, screen replay.',
]));

const doc = new Document({ styles: { default: { document: { run: { font: F, size: 22 } } }, paragraphStyles: [
  { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: F, size: 28, bold: true, color: '3A1446' }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
  { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: F, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: refs.map((ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 520, hanging: 360 } } } }] })) },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1200, bottom: 1200, left: 1200, right: 1200 } } }, children: B }] });
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, 'Viva_Prep_FireSmoke.docx'), b); console.log('viva sheet written'); });
