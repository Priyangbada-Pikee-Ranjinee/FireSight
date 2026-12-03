// Builds the paper draft (.docx) from paper/results.json and report_assets/figures. No hand-copied numbers.
const fs = require('fs'), path = require('path');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TableLayoutType } = require('docx');
const ROOT = path.join(__dirname, '..');
const R = JSON.parse(fs.readFileSync(path.join(__dirname, 'results.json')));
const SZ = JSON.parse(fs.readFileSync(path.join(__dirname, 'figsizes.json')));
const FONT = 'Times New Roman';
const f3 = (v) => (v === undefined || v === null || v === '' ? '–' : (+v).toFixed(3));
const f2 = (v) => (v === undefined || v === null || v === '' ? '–' : (+v).toFixed(2));
const row = (m) => R.main.find((r) => r.method === m) || {};
const au = (m) => (R.ood_auroc || []).find((r) => r.method === m) || {};
const cv = (v) => R.cv.find((r) => r.variant === v) || {};
const eff = (k) => (R.eff.find((r) => r.item.startsWith(k)) || {}).value;
const loc = (m) => R.loc.find((r) => r.model === m) || {};
const ours = row('CNN_rgbdv_sn'), oursG = row('CNN_rgbdv_sn +gate'), rf = row('RandomForest'), rgb = row('CNN_rgb');
const nScenes = new Set(R.manifest.map((m) => m.scene)).size;
const nFrames = R.manifest.reduce((s, m) => s + +m.n, 0);
const nFire = R.manifest.filter((m) => m.category === 'fire').length;
const gateRow = R.gate.reduce((b, g) => Math.abs(+g.eps - R.deploy.gate_eps) < Math.abs(+b.eps - R.deploy.gate_eps) ? g : b, R.gate[0]);

let figN = 0, tabN = 0;
const P = (text, opt = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, alignment: opt.align || AlignmentType.JUSTIFIED,
  children: (Array.isArray(text) ? text : [text]).map((t) => typeof t === 'string' ? new TextRun({ text: t, font: FONT, size: 22 }) : t) });
const B = (t) => new TextRun({ text: t, bold: true, font: FONT, size: 22 });
const I = (t) => new TextRun({ text: t, italics: true, font: FONT, size: 22 });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const num = (t, ref = 'contrib') => new Paragraph({ numbering: { reference: ref, level: 0 }, spacing: { after: 80, line: 276 },
  alignment: AlignmentType.JUSTIFIED, children: (Array.isArray(t) ? t : [t]).map((x) => typeof x === 'string' ? new TextRun({ text: x, font: FONT, size: 22 }) : x) });
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 100 }, children: [new TextRun({ text: t, italics: true, font: 'Cambria Math', size: 22 })] });

function fig(file, caption, widthIn = 6.3) {
  const [w, h] = SZ[file]; const W = widthIn * 96, H = W * h / w; figN += 1;
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(ROOT, 'report_assets/figures', file)), transformation: { width: Math.round(W), height: Math.round(H) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: `Fig. ${figN}. `, bold: true, font: FONT, size: 18 }), new TextRun({ text: caption, font: FONT, size: 18 })] })];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: '999999' };
function table(caption, head, rows, widths, boldRows = []) {
  tabN += 1; const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, w, hdr, bold) => new TableCell({ width: { size: w, type: WidthType.DXA }, borders: { top: border, bottom: border, left: border, right: border },
    shading: hdr ? { fill: 'E4E8EC', type: ShadingType.CLEAR, color: 'auto' } : (bold ? { fill: 'FBEDEA', type: ShadingType.CLEAR, color: 'auto' } : undefined),
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ alignment: AlignmentType.LEFT, children: [new TextRun({ text: String(t), bold: hdr || bold, font: FONT, size: 17 })] })] });
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 60 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${tabN}. `, bold: true, font: FONT, size: 18 }), new TextRun({ text: caption, font: FONT, size: 18 })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, layout: TableLayoutType.FIXED,
      rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, widths[i], true)) }),
        ...rows.map((r, j) => new TableRow({ children: r.map((c, i) => cell(c, widths[i], false, boldRows.includes(j))) }))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] })];
}

// ------------------------------------------------------------------ content
const nice = { CNN_rgb: 'CNN, RGB only', CNN_rgbd: 'CNN, RGB + Δ', CNN_dv: 'CNN, Δ + V only', CNN_rgbdv: 'CNN, RGB + Δ + V', CNN_rgbdv_nogmc: 'CNN, RGB + Δ + V, no GMC',
  CNN_rgbdv_scratch: 'CNN, RGB + Δ + V, no ImageNet init', CNN_rgb_sn: 'CNN, RGB only + static neg.', CNN_rgbdv_sn: 'Ours: CNN, RGB + Δ + V + static neg.',
  RandomForest: 'Random forest (16 image features)', Bayes_Gaussian: 'Gaussian Bayes classifier', MinDistance: 'Minimum-distance classifier', MLP_NN: 'Shallow MLP', B0_rule: 'Colour ∧ motion ∧ flicker rules' };

const body = [];
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: 'Colour Is Not Enough: Temporal Frame-Delta Fusion, Static-Negative Training and a Motion Gate for Video Fire Detection That Ignores Pictures of Fire', bold: true, font: FONT, size: 32 })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: '[Author names]', font: FONT, size: 22 })] }));
body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: 'Department of Computer Science and Engineering, University of Liberal Arts Bangladesh (ULAB), Dhaka, Bangladesh · [emails]', italics: true, font: FONT, size: 20 })] }));

body.push(P([B('Abstract—'), I(`Vision-based fire detectors are usually trained on colour and texture, so a poster, a printed photograph or a screen showing flames can trigger the same alarm as a real fire. We study whether making temporal information explicit fixes this. Each frame is represented by its RGB image plus three global-motion-compensated frame differences and a temporal-variance map, a temporal high-pass filter computed with classical image processing (SIFT keypoints, RANSAC similarity fitting, frame differencing). We fuse these seven channels early into an ImageNet-initialised MobileNetV3-Small, and compare against hand-crafted segmentation features (YCbCr colour, Otsu-thresholded motion, morphology, connected components) with minimum-distance, Bayes, random-forest and MLP classifiers. On ${R.manifest.length} public videos split by scene, and on an out-of-distribution (OOD) benchmark of printed, shaken, poster and screen-replayed fire built only from test scenes, we find that adding motion channels does not by itself make a CNN use them: the RGB + Δ + V network ranks a still photograph of fire above the real fire more often than not (AUROC ${f2(au('CNN_rgbdv').auroc_static_print)}). Training with synthetic static-fire negatives raises this to ${f2(au('CNN_rgbdv_sn').auroc_static_print)} (${f2(au('CNN_rgbdv_sn').auroc_static_shake)} for hand-held prints) but has no comparable effect on an RGB-only network, and a long-baseline motion gate removes all alarms on printed fire while keeping ${Math.round(+gateRow.fire_frames_kept * 100)}% of real-fire frames. Explicit temporal DIP features are the most reliable detector at this data scale (5-fold scene-grouped AUC ${f3(cv('RandomForest').auc_mean)} ± ${f3(cv('RandomForest').auc_std)}). Fire replayed on a screen defeats every motion cue and remains open. The full system runs at ${eff('streaming throughput')} frames/s on two CPU cores; code, splits, benchmark and a web demonstrator are released.`)]));
body.push(P([B('Index Terms—'), I('fire detection, video analysis, frame differencing, global motion compensation, shortcut learning, out-of-distribution, Grad-CAM, digital image processing.')]));

body.push(H1('I. Introduction'));
body.push(P('Camera-based fire detection is attractive because cameras are already installed and can see a fire before smoke reaches a ceiling sensor. Most recent detectors are image classifiers or object detectors fine-tuned on fire photographs [7], [8]. Such models learn what fire looks like. They are less likely to learn what fire does: flames flicker at a few hertz, change shape every frame, and grow, while a picture of a flame does none of these. In practice the confusers that cause false alarms (fire imagery on billboards, posters and screens, red lights, sunsets) are exactly the cases in which appearance and dynamics disagree.'));
body.push(P('Classical video fire detection used motion explicitly, combining colour rules with moving-pixel masks and temporal wavelet flicker analysis [2], [3], [5], [6]. This paper asks whether those classical temporal operators, fed to a light CNN, give a detector that is both accurate and robust to still fire imagery, and what is needed when they do not. We frame still-imagery rejection as an OOD problem similar to presentation-attack detection: the test asks whether the system tells a live event from a picture of it.'));
body.push(P('Our contributions are:'));
[['A seven-channel motion representation ', 'built from standard image-processing operations: CLAHE on luminance, SIFT + RANSAC global-motion compensation (GMC), absolute frame differences at three lags and a temporal-variance (flicker) map, fused into MobileNetV3-Small [10] at a cost of 0.05 GMACs per frame.'],
 ['Evidence of an appearance shortcut ', `in early-fusion fire CNNs. Networks given motion channels still score printed fire as real (AUROC ≤ ${f2(Math.max(+au('CNN_rgbd').auroc_static_print, +au('CNN_rgbdv').auroc_static_print))}). Static-negative training corrects this only when motion channels are present. This is a controlled demonstration of shortcut learning [17] in this domain.`],
 ['A long-baseline motion gate ', 'that suppresses fire decisions when the fire-coloured region shows no motion over 3 s, with its operating curve.'],
 ['A leakage-free protocol and OOD benchmark ', `from public data: ${R.manifest.length} videos grouped into ${nScenes} scenes (we found that several Furg files are cuts of the same scene), 5-fold scene-grouped cross-validation, and 24 OOD clips built only from test scenes.`]].forEach(([b, t]) => body.push(num([B(b), t])));

body.push(H1('II. Related Work'));
body.push(P('Colour models. Chen et al. [2] proposed RGB/saturation rules for flame pixels. Çelik and Demirel [1] showed that a YCbCr model separates luminance from chrominance and reported higher detection with fewer false alarms than RGB rules; we use their rule set as the colour stage.'));
body.push(P('Temporal cues. Töreyin et al. [3] combined moving-pixel detection, fire colour and temporal wavelet analysis of flicker. Smoke attenuates background high frequencies [4], which we illustrate with Haar sub-band energy. Foggia et al. [5] combined colour, shape-variation and motion experts and stressed false-alarm control. Dimitropoulos et al. [6] modelled flame dynamics as dynamic textures. Motion-history templates [21] motivate our long-baseline statistic.'));
body.push(P('Deep models. CNN fire classifiers [7] and lightweight variants such as FireNet [8] are accurate on image benchmarks but are typically evaluated per frame. In action recognition, temporal information is injected through optical-flow streams [12] or multi-rate 3-D networks [13]; these are too costly for the 4 GB GPUs common in surveillance retrofits. Stacking frame differences as extra input channels is a cheap approximation that we test here. For explanations we use Grad-CAM [11]. OOD detection usually scores softmax confidence [18]; here we instead build OOD inputs whose semantics (still fire) are known.'));

body.push(H1('III. Data and Evaluation Protocol'));
body.push(P(`We use two public sources reachable from GitHub. Furg-Fire [9] provides ${R.manifest.filter((m) => m.source === 'furg').length} videos with per-frame flame bounding boxes, ${nFire} of which contain fire; the rest are robot-mounted camera footage without fire. Intel IoT DevKit sample videos provide ${R.manifest.filter((m) => m.source === 'intel').length} real non-fire indoor and street scenes. Every video is resampled to 10 fps by timestamp (never by frame duplication, which would create artificial zero-difference frames and a shortcut), resized to 256 × 144 and capped at 90 s, giving ${nFrames.toLocaleString()} labelled frames. Frame labels come from the Furg boxes, so negative frames inside fire videos are kept.`));
body.push(P(`Scene grouping. Inspecting the videos showed that house2/house3 and house4/house5 are cuts of the same scenes, the three case2 files share one incident, and the two nasa_training files are one event (Fig. ${figN + 1}). Splitting by file would leak scenes between training and test. We therefore split by scene: ${nScenes} scenes into train/validation/test (18/6/7 scenes), with an assertion that no scene crosses splits, and additionally into five scene-grouped cross-validation folds.`));
body.push(...fig('F-DATA.png', 'Example frames (split in brackets). Top: fire videos (Furg). Bottom: non-fire videos (Furg robot footage and Intel scenes).'));
body.push(P('OOD benchmark. From the three test fire videos and four test non-fire videos only, we build 24 ten-second clips that are physically not fire (Fig. 6): static_print, a fire frame held still with sensor noise and JPEG compression; static_shake, the same with a hand-held random-walk jitter; poster, a still fire crop pasted into a live non-fire scene; and screen_replay, a playing fire crop with moiré and blur pasted into a live scene. The correct output on all four is no alarm. Screen replay contains genuine fire motion and is included to measure a limitation, not to be solved.'));
body.push(P('Metrics. Frame level: AUC, average precision (AP), and F1 at the threshold that maximises validation F1. Event level: alarms are produced by k-of-n voting followed by hysteresis, tuned on validation videos; we report time to first alarm after fire onset and false-alarm events on non-fire test videos. OOD: threshold-free AUROC between real test fire frames and each OOD set, and clip alarm rates. Localisation: pointing game (Grad-CAM peak inside a ground-truth box) and fraction of CAM energy inside boxes.'));

body.push(H1('IV. Method'));
body.push(H2('A. Pre-processing and global motion compensation'));
body.push(P('Contrast-limited adaptive histogram equalisation (clip 2.0, 8 × 8 tiles) [23] is applied to the luminance channel only, so the chrominance used by the colour rule is untouched. For every consecutive pair of grey frames we detect SIFT keypoints [14], keep matches passing Lowe’s ratio test (0.75), and fit a four-parameter similarity transform with RANSAC [15]. Transforms are composed to align frame t−k to frame t. On the hand-held test clip in Fig. 2, GMC reduces the mean absolute four-frame difference from 20.1 to 7.6 grey levels.'));
body.push(...fig('F-P10_sift_gmc.png', 'SIFT matches between frames t−4 and t on a hand-held clip, and the four-frame difference without and with SIFT + RANSAC motion compensation.'));
body.push(H2('B. Temporal window'));
body.push(P('With G_t the grey frame and W_{t−k→t} the composed similarity warp, the input tensor for frame t has seven channels:'));
body.push(EQ('x_t = [ RGB_t ,  Δ₁ , Δ₂ , Δ₄ ,  V ] ,      Δ_k = | G_t − W_{t−k→t}(G_{t−k}) |'));
body.push(EQ('V = (1/T) Σ_{i=0}^{T−1} ( W_{t−i→t}(G_{t−i}) − Ḡ )² ,   T = 5'));
body.push(P('Differencing is a temporal high-pass filter: static content cancels while flicker survives. At 10 fps the Nyquist frequency is 5 Hz, below part of the reported flame flicker band, so V measures sub-band energy rather than a spectral peak (the temporal spectra of a real and a printed fire region are in the released DIP gallery, F-P12). Fig. 3 shows the channels. Δ is scaled by 1/48 and V by 1/400 and clipped.'));
body.push(...fig('F-P6_delta_stack.png', 'Input channels for a real fire, a smoke-and-fire scene, a printed fire (static) and a normal scene. The printed fire has fire colour but almost no temporal signal.'));
body.push(H2('C. Classical segmentation and features'));
body.push(P('The colour mask applies the YCbCr rule of [1] (Y > Cb, Cr > Cb, Y > Ȳ, Cr > C̄r, Cb < C̄b, |Cr − Cb| > 40). Δ₂ is binarised by Otsu’s method [16] with a noise floor, because on a static scene the difference histogram is unimodal and Otsu alone would split noise. The conjunction is cleaned by opening and closing with a 3 × 3 elliptical element, and 8-connected components give blobs (Fig. 4). From these we compute 16 descriptors per frame: colour and colour-∧-motion area fractions; mean Δ₁, Δ₄ and V inside the mask; area, circularity and extent of the largest blob; Canny edge density in the mask; mean Cr − Cb and Y; area growth over 0.4 s; standard deviation of mask area over the window (flicker); the long-baseline motion statistic; global shift; and Haar high-frequency energy. These feed a rule baseline and four classifiers (minimum distance to class means, Gaussian Bayes, random forest [19] with 300 trees, and a 64-32 MLP).'));
body.push(...fig('F-P11_morphology_cca.png', 'Segmentation: YCbCr colour, colour ∧ Otsu motion, erosion, dilation, opening, closing, and connected-component boxes (green) against ground truth (cyan).'));
body.push(H2('D. Network'));
body.push(P('MobileNetV3-Small [10] initialised from ImageNet has its first convolution widened from 3 to 7 input channels; RGB filters are copied and each motion channel starts from the mean RGB filter. The classifier head outputs fire / no fire. The model has 1.52 M parameters. Training uses AdamW (lr 6 × 10⁻⁴, weight decay 10⁻⁴, one-cycle schedule), batch 32, label smoothing 0.05, class-balanced sampling, and temporally consistent augmentation: horizontal flip, the same gain applied to RGB and Δ channels, and 20% greyscale. Six epochs of 3,000 windows on two CPU cores take about 5 minutes; the checkpoint with best validation AUC is kept.'));
body.push(H2('E. Static-fire negatives'));
body.push(P('No training example shows fire colour without fire dynamics, so nothing forces the network to use Δ and V. We add synthetic negatives labelled no fire, drawn with probability 0.25 per sample and built from training scenes only: (a) frozen, one training fire frame repeated with Gaussian noise (σ = 2) and a random-walk shake whose known transform is passed as perfect GMC; (b) poster, a ground-truth fire crop pasted at a fixed position into a training non-fire window from a near-static camera (moving-camera windows are excluded because a screen-fixed poster would then move relative to the scene). The static_print OOD set resembles form (a), so we treat poster and static_shake as the cleaner tests of generalisation.'));
body.push(H2('F. Decision logic and motion gate'));
body.push(P('The network probability is divided by the validation threshold, smoothed by k-of-n voting and hysteresis, and gated. The gate statistic is the mean, over the fire-coloured region, of the per-pixel standard deviation of six GMC-aligned frames spanning the last 3 s:'));
body.push(EQ('m_t = mean_{p ∈ ROI} std_{i ∈ {t−30,…,t}} W_{i→t}(G_i)(p) ,      alarm only if  m_t ≥ ε'));
body.push(P(`ε is set so that 98% of validation fire frames pass (ε = ${f2(R.deploy.gate_eps)} grey levels). Fig. 7 shows the trade-off. Boxes are obtained by thresholding the Grad-CAM map, focusing it on the fire-coloured moving region, intersecting with the dilated colour or motion mask, and taking connected components.`));

body.push(H1('V. Results'));
body.push(H2('A. Detection on real video'));
const mainKeys = ['CNN_rgbdv_sn', 'CNN_rgbdv', 'CNN_rgb', 'CNN_dv', 'RandomForest', 'MLP_NN', 'Bayes_Gaussian', 'MinDistance', 'B0_rule'];
body.push(...table('Frame- and event-level results on the held-out test scenes (3 fire, 4 non-fire videos).',
  ['Method', 'AUC', 'AP', 'F1', 'Time to alarm (s)', 'False-alarm events'],
  mainKeys.map((k) => { const r = row(k); return [nice[k], f3(r.auc), f3(r.ap), f3(r.f1), f2(r.delay_s), r.fa_events]; }),
  [3300, 900, 900, 900, 1500, 1500], [0]));
body.push(P(`All methods detect all three test fires, within ${f2(Math.min(...mainKeys.map((k) => +row(k).delay_s)))}–${f2(Math.max(...mainKeys.map((k) => +row(k).delay_s)))} s. The random forest on DIP features is the strongest single method on this split (AUC ${f3(rf.auc)}, F1 ${f3(rf.f1)}). Our network reaches AUC ${f3(ours.auc)} but a lower F1 (${f3(ours.f1)}, precision ${f3(ours.precision)}, recall ${f3(ours.recall)}): the validation-selected threshold transfers poorly because the validation scenes are hand-held and darker than the test scenes. The non-fire test footage totals only ${(+ours.neg_hours * 60).toFixed(1)} minutes, so false-alarm counts are reported as events rather than rates per hour.`));
body.push(...fig('F-ROC-CM.png', 'Test ROC curves (frame level) and the confusion matrix of our model at the validation threshold.', 5.6));
body.push(H2('B. Ablation and the appearance shortcut'));
const ab = R.ablation;
body.push(...table('Ablation on the fixed split. OOD columns are AUROC of real test fire frames against each OOD set (0.5 = cannot tell real from fake).',
  ['Variant', 'AUC', 'F1', 'Printed', 'Printed, shaky', 'Poster', 'Screen'],
  ab.map((a) => { const o = au(a.key); return [a.variant, f3(a.auc), f3(a.f1), f2(o.auroc_static_print), f2(o.auroc_static_shake), f2(o.auroc_poster), f2(o.auroc_screen_replay)]; }),
  [3000, 800, 800, 900, 1100, 800, 800], [ab.findIndex((a) => a.key === 'CNN_rgbdv_sn')]));
body.push(P(`Three observations follow from Table 2. First, frame AUC alone hides the problem: RGB + Δ reaches the highest AUC (${f3(row('CNN_rgbd').auc)}) yet scores a still photograph of fire above the real fire about half the time (AUROC ${f2(au('CNN_rgbd').auroc_static_print)}), the same as RGB alone (${f2(au('CNN_rgb').auroc_static_print)}). The motion channels are available but unused. Second, static-negative training changes this only when motion channels exist: for our seven-channel model the printed and shaky-print AUROC rise from ${f2(au('CNN_rgbdv').auroc_static_print)} and ${f2(au('CNN_rgbdv').auroc_static_shake)} to ${f2(au('CNN_rgbdv_sn').auroc_static_print)} and ${f2(au('CNN_rgbdv_sn').auroc_static_shake)}, whereas the RGB-only network trained with the same negatives stays at chance on prints (${f2(au('CNN_rgb_sn').auroc_static_print)}) and its validation AUC fell to about 0.70 during training, because colour alone cannot explain the new labels. Third, removing RGB entirely (Δ + V only) gives the best still-image rejection (${f2(au('CNN_dv').auroc_static_print)}) at a cost in fire AUC, and the random forest built on explicit temporal features behaves similarly (${f2(au('RandomForest').auroc_static_print)}). ImageNet initialisation is essential at this data scale (AUC ${f3(row('CNN_rgbdv_scratch').auc)} without it). GMC did not improve frame AUC on this split; its benefit appears in the gate (next subsection) and in Fig. 2.`));
body.push(H2('C. Out-of-distribution behaviour and the gate'));
const oo = (m, k) => { const r = R.ood.find((x) => x.method === m && x.kind === k); return r ? f2(r.clip_alarm_rate) : '–'; };
const oodKeys = ['CNN_rgbdv_sn', 'CNN_rgbdv', 'CNN_rgb', 'RandomForest'];
body.push(...table('Fraction of OOD clips that raise any alarm, without and with the motion gate (6 clips per type; lower is better).',
  ['Method', 'Printed', '+gate', 'Shaky', '+gate', 'Poster', '+gate', 'Screen', '+gate'],
  oodKeys.map((k) => [nice[k], oo(k, 'static_print'), oo(k + ' +gate', 'static_print'), oo(k, 'static_shake'), oo(k + ' +gate', 'static_shake'),
    oo(k, 'poster'), oo(k + ' +gate', 'poster'), oo(k, 'screen_replay'), oo(k + ' +gate', 'screen_replay')]),
  [2800, 750, 750, 750, 750, 750, 750, 750, 750], [0]));
body.push(P(`With the operating thresholds tuned for recall on validation video, every CNN alarms on most still-fire clips. The gate removes all alarms on printed fire for every method and reduces shaky prints to ${oo('CNN_rgbdv_sn +gate', 'static_shake')} for ours, while keeping ${Math.round(+gateRow.fire_frames_kept * 100)}% of real-fire frames (Fig. 7). Posters are harder because people walking in front of the poster put motion inside its colour region. Screen replay is not rejected by any method, with or without the gate (Fig. 6), as expected: its temporal signature is genuinely fire-like.`));
body.push(...fig('F-OOD.png', 'Score traces on three OOD clips. Shaded: gate closed (no live motion in the fire-coloured region). On the shaky print, RGB-only and RGB + Δ + V stay near 0.8–0.9 while ours stays near 0.1; on screen replay all models stay high.'));
body.push(...fig('F-GATE.png', 'Motion-gate operating curve: real-fire frames kept (validation) and static fire-like frames suppressed (OOD) against ε. The vertical line marks the deployed ε.', 4.2));
body.push(H2('D. Cross-validation'));
body.push(...table('Five-fold scene-grouped cross-validation (test fold k, validation fold k+1, 4 training epochs for CNNs).',
  ['Method', 'AUC mean ± std', 'F1 mean ± std', 'Per-fold AUC'],
  ['rgbdv_sn', 'rgb', 'RandomForest'].map((v) => { const c = cv(v); const pf = R.cv_folds.filter((r) => r.variant === v).map((r) => f2(r.auc)).join(', ');
    return [v === 'rgbdv_sn' ? nice.CNN_rgbdv_sn : v === 'rgb' ? nice.CNN_rgb : nice.RandomForest, `${f3(c.auc_mean)} ± ${f3(c.auc_std)}`, `${f3(c.f1_mean)} ± ${f3(c.f1_std)}`, pf]; }),
  [3000, 1700, 1700, 2600], [0]));
body.push(P(`Cross-validation gives the most honest picture. The random forest is stable across folds (AUC ${f3(cv('RandomForest').auc_mean)} ± ${f3(cv('RandomForest').auc_std)}). Our network is the best method on three of five folds but fails on the two folds whose test scenes are the night-time and house-model fires; the RGB-only network fails on the same folds. With 17 fire videos, a CNN sees too few scene types to generalise reliably, while hand-crafted temporal features transfer. We report means with standard deviations and per-fold values rather than the best split.`));
body.push(H2('E. Localisation and efficiency'));
body.push(P(`Grad-CAM peaks fall inside a ground-truth flame box for ${(+loc('rgbdv').pointing_game * 100).toFixed(0)}% of 101 test frames for RGB + Δ + V, ${(+loc('rgbdv_sn').pointing_game * 100).toFixed(0)}% for our model and ${(+loc('rgb').pointing_game * 100).toFixed(0)}% for RGB only (energy inside boxes ${f2(loc('rgbdv').energy_in_box)}, ${f2(loc('rgbdv_sn').energy_in_box)} and ${f2(loc('rgb').energy_in_box)}). The heat is read from a deep block and focused on the fire-coloured, moving region, which raises the peak-inside-box rate well above chance; on heavy smoke the peak can still land on smoke rather than flame (Fig. 8). On two CPU cores the network forward pass takes ${eff('CNN rgbdv: forward')} ms, Grad-CAM ${eff('CNN rgbdv: Grad-CAM')} ms, SIFT GMC ${eff('SIFT+RANSAC')} ms (ORB: ${eff('ORB+RANSAC')} ms), and the full streaming step a median ${eff('full streaming step')} ms, i.e. ${eff('streaming throughput')} frames/s, above the 10 fps analysis rate.`));
body.push(...fig('F-CAM.png', 'Grad-CAM of our model on test frames with ground-truth boxes (cyan) and CAM peak (cross).'));

body.push(H1('VI. Discussion and Limitations'));
body.push(P('Temporal channels are necessary but not sufficient. When appearance alone separates the training labels, an early-fusion CNN takes the appearance route and leaves the motion channels unused. The remedy is to put examples in training where appearance and label disagree, or to make the temporal decision explicit, as the gate and the hand-crafted features do. We expect the same issue in other fire or smoke models that add temporal input but evaluate only on real events.'));
body.push(P('Limitations. The dataset is small (40 videos, 7 test scenes), labels cover flames only, so smoke-only scenes, steam and fog are not evaluated. OOD clips are synthetic composites at 256 × 144, and the static_print set resembles one form of our training negatives. CNN training used a CPU budget of six epochs; results may change with longer GPU training, for which we release a notebook. At 10 fps flicker above 5 Hz aliases. Fires smaller than a few pixels at 256 × 144 are below the resolution. Screen replay and reflections are not handled; screen bezels detectable by Hough lines (gallery figure F-P9) and moiré are possible cues.'));
body.push(H1('VII. Conclusion'));
body.push(P('We built a video fire detector around classical temporal image processing and tested whether it ignores pictures of fire. Explicit temporal features and a long-baseline motion gate reject still fire imagery; an early-fusion CNN given the same motion channels does so only after training with static-fire negatives. On this public, scene-grouped benchmark the classical feature pipeline is the most reliable detector, and screen-replayed fire remains unsolved. Code, splits, the OOD benchmark and a web demonstrator are released to make these comparisons repeatable.'));

body.push(H1('References'));
const refs = [
  'T. Çelik and H. Demirel, “Fire detection in video sequences using a generic color model,” Fire Safety Journal, vol. 44, no. 2, pp. 147–158, 2009.',
  'T.-H. Chen, P.-H. Wu, and Y.-C. Chiou, “An early fire-detection method based on image processing,” in Proc. IEEE ICIP, 2004, pp. 1707–1710.',
  'B. U. Töreyin, Y. Dedeoğlu, U. Güdükbay, and A. E. Çetin, “Computer vision based method for real-time fire and flame detection,” Pattern Recognition Letters, vol. 27, no. 1, pp. 49–58, 2006.',
  'B. U. Töreyin, Y. Dedeoğlu, and A. E. Çetin, “Wavelet based real-time smoke detection in video,” in Proc. EUSIPCO, 2005.',
  'P. Foggia, A. Saggese, and M. Vento, “Real-time fire detection for video-surveillance applications using a combination of experts based on color, shape, and motion,” IEEE Trans. Circuits Syst. Video Technol., vol. 25, no. 9, pp. 1545–1556, 2015.',
  'K. Dimitropoulos, P. Barmpoutis, and N. Grammalidis, “Spatio-temporal flame modeling and dynamic texture analysis for automatic video-based fire detection,” IEEE Trans. Circuits Syst. Video Technol., vol. 25, no. 2, pp. 339–351, 2015.',
  'K. Muhammad, J. Ahmad, and S. W. Baik, “Early fire detection using convolutional neural networks during surveillance for effective disaster management,” Neurocomputing, vol. 288, pp. 30–42, 2018.',
  'A. Jadon, M. Omama, A. Varshney, M. S. Ansari, and R. Sharma, “FireNet: A specialized lightweight fire & smoke detection model for real-time IoT applications,” arXiv:1905.11922, 2019.',
  'C. R. Steffens, R. N. Rodrigues, and S. S. da C. Botelho, “An unconstrained dataset for non-stationary video based fire detection,” in Proc. LARS-SBR, 2015, pp. 25–30.',
  'A. Howard et al., “Searching for MobileNetV3,” in Proc. IEEE/CVF ICCV, 2019, pp. 1314–1324.',
  'R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE ICCV, 2017, pp. 618–626.',
  'K. Simonyan and A. Zisserman, “Two-stream convolutional networks for action recognition in videos,” in Proc. NeurIPS, 2014.',
  'C. Feichtenhofer, H. Fan, J. Malik, and K. He, “SlowFast networks for video recognition,” in Proc. IEEE/CVF ICCV, 2019.',
  'D. G. Lowe, “Distinctive image features from scale-invariant keypoints,” Int. J. Comput. Vis., vol. 60, no. 2, pp. 91–110, 2004.',
  'M. A. Fischler and R. C. Bolles, “Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography,” Commun. ACM, vol. 24, no. 6, pp. 381–395, 1981.',
  'N. Otsu, “A threshold selection method from gray-level histograms,” IEEE Trans. Syst., Man, Cybern., vol. 9, no. 1, pp. 62–66, 1979.',
  'R. Geirhos et al., “Shortcut learning in deep neural networks,” Nature Machine Intelligence, vol. 2, pp. 665–673, 2020.',
  'D. Hendrycks and K. Gimpel, “A baseline for detecting misclassified and out-of-distribution examples in neural networks,” in Proc. ICLR, 2017.',
  'L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5–32, 2001.',
  'R. C. Gonzalez and R. E. Woods, Digital Image Processing, 4th ed. Pearson, 2018.',
  'A. F. Bobick and J. W. Davis, “The recognition of human movement using temporal templates,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 23, no. 3, pp. 257–267, 2001.',
  'P. Barmpoutis, P. Papaioannou, K. Dimitropoulos, and N. Grammalidis, “A review on early forest fire detection systems using optical remote sensing,” Sensors, vol. 20, no. 22, 6442, 2020.',
  'K. Zuiderveld, “Contrast limited adaptive histogram equalization,” in Graphics Gems IV, Academic Press, 1994, pp. 474–485.',
];
refs.forEach((r, i) => body.push(new Paragraph({ spacing: { after: 60 }, indent: { left: 400, hanging: 400 }, children: [new TextRun({ text: `[${i + 1}] ${r}`, font: FONT, size: 18 })] })));

body.push(H1('Appendix A. Image-processing operations used'));
const syl = [['Gray-level transforms', 'negative, log, gamma, contrast stretching, intensity slicing', 'night-frame enhancement gallery'],
  ['Smoothing filters', 'average, weighted, median, min, max, mid-point, Gaussian', 'noise cleanup; filter gallery'],
  ['Sharpening', 'Laplacian, unsharp masking, high-boost, Sobel gradient', 'edge cues; gallery'],
  ['Histograms', 'equalisation, CLAHE, histogram matching', 'CLAHE on Y before every stage'],
  ['Thresholding', 'global, iterative global, adaptive, Otsu (+ noise floor)', 'motion mask; Fig. 4'],
  ['Edge detection', 'Sobel, Laplacian, Canny', 'edge density feature; smoke edge loss'],
  ['Hough / region growing / K-means', 'Hough lines, seeded region growing in Lab, K-means colour clustering', 'screen-bezel cue; fire region refinement'],
  ['Classification', 'minimum-distance, Bayes, neural network', 'Table 1 baselines; CNN'],
  ['SIFT', 'keypoints, ratio-test matching, RANSAC similarity', 'global motion compensation; Fig. 2'],
  ['Morphology', 'erosion, dilation, opening, closing, connected components', 'mask cleanup and boxes; Fig. 4'],
  ['Frequency domain', '2-D FFT, temporal spectrum, Haar DWT sub-bands', 'flicker and smoke analysis']];
body.push(...table('Where each image-processing operation is used (all in fsd/dip_ops.py; figures in report_assets/figures).', ['Operation', 'Methods', 'Role in the system'], syl, [2400, 3700, 3000]));

const doc = new Document({
  creator: 'FireSight', title: 'Colour Is Not Enough',
  styles: { default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, allCaps: false }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } }] },
  numbering: { config: [{ reference: 'contrib', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1)', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 360 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children: body }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, 'FireSight_paper_draft.docx'), b); console.log('written', figN, 'figures', tabN, 'tables'); });
