// FireSight front end: job polling, heat-strip timeline, stage inspector, webcam mode.
const $ = (id) => document.getElementById(id);
const IRON = [[27, 12, 65], [122, 31, 108], [216, 74, 43], [251, 211, 107]];
const iron = (v) => { v = Math.max(0, Math.min(1, v)) * 3; const i = Math.min(2, Math.floor(v)), f = v - i;
  return IRON[i].map((c, k) => Math.round(c + (IRON[i + 1][k] - c) * f)); };
let job = null, recs = [], playhead = -1, follow = true, pollT = null, info = null, camLoop = null;

const PHOTO_CONF = 0.8;   // photo-mode confidence needed for a firm answer
const COL = { fire: '#ff5a36', smoke: '#9fb3c8', normal: '#3ecf9a', sup: '#9b8cff', iron: '#e0522b', gold: '#ffd36b' };
function setVerdict(state, label, sub, bars) {
  $('verdict').dataset.state = state; $('v-label').textContent = label; $('v-sub').textContent = sub;
  $('bars').innerHTML = (bars || []).map(([t, v, c, txt]) => `<div class="bar"><span class="t">${t}</span><span class="track"><span class="fill" style="width:${Math.round(Math.max(0, Math.min(1, v)) * 100)}%;background:${c}"></span></span><span class="v">${txt ?? Math.round(v * 100) + '%'}</span></div>`).join('');
}
function setState(r) {
  const el = $('state');
  if (!r) { el.dataset.state = 'idle'; $('state-text').textContent = 'Idle'; $('state-p').textContent = ''; return; }
  const s = r.state || '', fire = s.startsWith('FIRE'), smk = !!r.smoke_alarm;
  el.dataset.state = fire ? 'fire' : smk ? 'smoke' : s.startsWith('STATIC') ? 'sup' : s.startsWith('NORMAL') ? 'normal' : 'idle';
  $('state-text').textContent = fire && smk ? 'Fire and smoke detected' : fire ? 'Fire detected' : smk ? 'Smoke detected'
    : s.startsWith('STATIC') ? 'Fire-like image, no live motion — suppressed' : s.startsWith('NORMAL') ? 'No fire or smoke' : 'Collecting history…';
  $('state-p').textContent = r.t !== undefined ? `${r.t.toFixed(1)} s` : '';
  $('r-p').textContent = r.prob !== undefined ? r.prob.toFixed(2) : '–';
  $('r-lm').textContent = r.long_motion == null ? '–' : `${r.long_motion.toFixed(1)} gray levels`;
  $('r-ms').textContent = r.ms ? `${r.ms.toFixed(0)} ms / frame` : '–';
  $('r-smk').textContent = r.smoke !== undefined ? r.smoke.toFixed(2) : '–';
  const k = el.dataset.state, eps = info ? info.config.gate_eps : 2.8, lm = r.long_motion;
  const bars = r.prob === undefined ? [] : [['Fire probability', r.prob, COL.iron], ['Decision score', r.score ?? 0, COL.gold],
    ['Live motion', lm == null ? 0 : Math.min(1, lm / (3 * eps)), lm != null && lm < eps ? COL.sup : COL.normal, lm == null ? '–' : lm.toFixed(1)]];
  if (r.photo_fire !== undefined) bars.push(['Photo CNN: fire', r.photo_fire, COL.fire]);
  if (r.smoke !== undefined) bars.push(['Smoke probability', r.smoke, COL.smoke]);
  const V = { fire: ['Fire detected', 'Fire colours with live flicker. Alarm raised after k-of-n confirmation.'],
    sup: ['Picture of fire', 'Fire colours found, but nothing in that region has moved for 3 s, so the alarm is suppressed.'],
    smoke: ['Smoke detected', 'The photo CNN sees smoke in these frames (averaged over 1 s). Blue boxes: grey, low-texture regions from the smoke mask.'],
    normal: ['No fire or smoke', 'No fire-like region with live motion, and no smoke.'], idle: ['Collecting history…', 'The detector needs half a second of video before it can judge motion.'] }[k];
  if (k === 'normal' && s.includes('not confirmed')) V[1] = 'The video model reacted to motion, but the photo CNN sees no fire in these frames, so no alarm is raised.';
  if (k === 'fire' && smk) { V[0] = 'Fire and smoke detected'; V[1] = 'Live flickering flames, and smoke in the frame (photo CNN, averaged over 1 s).'; }
  setVerdict(k, V[0], V[1], bars);
  if (r.t !== undefined) { $('rec').hidden = false; $('rec-t').textContent = `${String(Math.floor(r.t / 60)).padStart(2, '0')}:${(r.t % 60).toFixed(1).padStart(4, '0')}`; }
}

function showError(msg) { const e = $('error'); e.textContent = msg || ''; e.hidden = !msg; }

// ---------------------------------------------------------------- timeline
function drawStrip() {
  const c = $('strip'), dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr; const g = c.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const band = 14, top = band + 6, ph = H - top - 18;
  g.fillStyle = '#8fa1b3'; g.font = '11px Archivo, sans-serif';
  if (!recs.length) { g.fillText('Score over time appears here as the clip is analysed.', 10, H / 2); return; }
  const n = Math.max(recs.length, 100), bw = W / n;
  recs.forEach((r, i) => {
    const x = i * bw, s = r.score || 0, [R, G, B] = iron(s);
    g.fillStyle = `rgb(${R},${G},${B})`; const h = Math.max(1, s * ph); g.fillRect(x, top + ph - h, Math.ceil(bw), h);
    if (r.alarm) { g.fillStyle = '#ff5a36'; g.fillRect(x, 2, Math.ceil(bw), band); }
    else if ((r.state || '').startsWith('STATIC')) { g.fillStyle = '#9b8cff'; g.fillRect(x, 2, Math.ceil(bw), band); }
    if (r.smoke_alarm) { g.fillStyle = '#9fb3c8'; g.fillRect(x, band + 2, Math.ceil(bw), 4); }
  });
  if (recs[0].smoke !== undefined) {   // smoke probability line
    g.strokeStyle = '#9fb3c8'; g.lineWidth = 1.5; g.beginPath();
    recs.forEach((r, i) => { const x = (i + 0.5) * bw, y = top + ph - (r.smoke || 0) * ph; i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke(); g.lineWidth = 1;
  }
  g.strokeStyle = 'rgba(231,237,243,.55)'; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(0, top + ph * 0.5); g.lineTo(W, top + ph * 0.5); g.stroke(); g.setLineDash([]);
  g.fillStyle = '#8fa1b3'; g.fillText('decision threshold', 4, top + ph * 0.5 - 3);
  for (let s = 0; s <= n / 10; s += 5) { const x = s * 10 * bw; g.fillText(`${s}s`, x + 2, H - 4); }
  if (playhead >= 0) { const x = (playhead + 0.5) * bw; g.strokeStyle = '#ffd36b'; g.lineWidth = 2; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); g.lineWidth = 1; }
}

function showFrame(i) {
  if (!job || i < 0 || i >= recs.length) return;
  playhead = i; $('frame').src = `/api/job/${job}/frame/${i}.jpg`; $('frame').hidden = false; $('empty').hidden = true;
  setState(recs[i]); $('strip-time').textContent = `${recs[i].t.toFixed(1)} s`; drawStrip();
}

let stageReq = 0;
async function loadStages(i) {
  if (!job) return; const my = ++stageReq; $('stage-t').textContent = `${(i / 10).toFixed(1)} s`;
  const r = await fetch(`/api/job/${job}/stages/${i}`).then((x) => x.json()).catch(() => null);
  if (my !== stageReq || !r) return;
  $('stage-grid').innerHTML = (r.stages || []).map((s) => `<li><img src="${s.img}" alt="${s.name}"><span>${s.name}</span></li>`).join('');
}

$('strip').addEventListener('click', (e) => {
  if (!recs.length) return; const rect = e.target.getBoundingClientRect();
  const n = Math.max(recs.length, 100); const i = Math.min(recs.length - 1, Math.floor((e.clientX - rect.left) / rect.width * n));
  follow = false; showFrame(i); loadStages(i);
});
window.addEventListener('resize', drawStrip);

// ---------------------------------------------------------------- jobs
async function startJob(body, isFile) {
  stopCam(); $('strip-wrap').hidden = false; setLabels('video'); if (info) $('r-eps').textContent = `${info.config.gate_eps.toFixed(1)} gray levels`; showError(''); clearTimeout(pollT); recs = []; playhead = -1; follow = true; $('downloads').hidden = true; $('stage-grid').innerHTML = '';
  setState({ state: 'WARMING UP' }); drawStrip();
  const r = await fetch('/api/run', isFile ? { method: 'POST', body } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then((x) => x.json()).catch(() => ({ error: 'The server did not respond. Is app/server.py running?' }));
  if (r.error) { showError(r.error); return; }
  job = r.job; poll();
}

async function poll() {
  const r = await fetch(`/api/job/${job}?since=${recs.length}`).then((x) => x.json()).catch(() => null);
  if (!r) { pollT = setTimeout(poll, 800); return; }
  recs.push(...r.records);
  if (follow && recs.length) showFrame(recs.length - 1); else drawStrip();
  if (r.status === 'running') { pollT = setTimeout(poll, 300); return; }
  if (r.status === 'error') { showError(`Processing stopped: ${r.error}`); return; }
  $('downloads').hidden = false; $('dl-video').href = `/api/job/${job}/download/video`; $('dl-csv').href = `/api/job/${job}/download/csv`;
  const firstAlarm = recs.findIndex((x) => x.alarm), sup = recs.findIndex((x) => (x.state || '').startsWith('STATIC')), smk = recs.findIndex((x) => x.smoke_alarm);
  const pick = firstAlarm >= 0 ? firstAlarm + 3 : smk >= 0 ? smk + 3 : sup >= 0 ? sup + 3 : Math.floor(recs.length / 2);
  follow = false; showFrame(Math.min(pick, recs.length - 1)); loadStages(Math.min(pick, recs.length - 1));
  if (r.truncated) showError('Only the first 10 minutes were analysed.');
}

// ---------------------------------------------------------------- tabs, samples, upload, stream
document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.tabs button').forEach((x) => x.setAttribute('aria-selected', x === b));
  document.querySelectorAll('.tabpanel').forEach((p) => { p.hidden = p.dataset.panel !== b.dataset.tab; });
}));

fetch('/api/samples').then((r) => r.json()).then((all) => {
  const list = all.filter((s) => s.kind !== 'photo'), photos = all.filter((s) => s.kind === 'photo');
  $('photos').innerHTML = photos.map((s) => `<li><button data-photo="${s.file}"><i class="dot" data-cls="${s.cls}"></i><strong>${s.title}</strong><small>${s.note}</small></button></li>`).join('');
  document.querySelectorAll('[data-photo]').forEach((b) => b.addEventListener('click', () => runPhoto({ sample: b.dataset.photo })));
  $('samples').innerHTML = list.map((s) => `<li><button data-file="${s.file}" aria-pressed="false"><i class="dot" data-kind="${s.kind}"></i><strong>${s.title}</strong><small>${s.note}</small></button></li>`).join('')
    || '<li><small>No sample clips found in app/samples. Run scripts/make_samples.py.</small></li>';
  document.querySelectorAll('#samples button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#samples button').forEach((x) => x.setAttribute('aria-pressed', x === b));
    startJob({ sample: b.dataset.file });
  }));
});

const drop = $('drop');
['dragover', 'dragenter'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('over')));
drop.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
$('file').addEventListener('change', (e) => e.target.files[0] && upload(e.target.files[0]));
function upload(f) { const fd = new FormData(); fd.append('file', f); startJob(fd, true); }
$('url-btn').addEventListener('click', () => startJob({ url: $('url').value }));

// ---------------------------------------------------------------- photo mode (3 classes)
async function runPhoto(src) {
  stopCam(); clearTimeout(pollT); job = null; recs = []; showError(''); $('strip-wrap').hidden = true; $('downloads').hidden = true;
  const opt = src instanceof FormData ? { method: 'POST', body: src } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(src) };
  const r = await fetch('/api/image', opt).then((x) => x.json()).catch(() => ({ error: 'The server did not respond. Is app/server.py running?' }));
  if (r.error) { showError(r.error); return; }
  $('frame').src = r.img; $('frame').hidden = false; $('empty').hidden = true;
  const P = r.cnn || r.fused, i = P.indexOf(Math.max(...P));
  // Below 80% the CNN is often wrong (threshold chosen on the validation set; 95% of test photos are above it).
  const sure = P[i] >= PHOTO_CONF;
  $('state').dataset.state = sure ? ['normal', 'fire', 'smoke'][i] : 'idle';
  $('state-text').textContent = sure ? ['No fire or smoke', 'Fire', 'Smoke'][i] : `Uncertain — maybe ${['normal', 'fire', 'smoke'][i]}`;
  $('state-p').textContent = `${Math.round(P[i] * 100)}% confident`;
  const fmtP = (p) => p ? `fire ${p[1].toFixed(2)} · smoke ${p[2].toFixed(2)} · normal ${p[0].toFixed(2)}` : 'not loaded';
  $('r-p').textContent = r.cnn ? fmtP(r.cnn) : 'not loaded'; $('r-lm').textContent = r.svm ? fmtP(r.svm) : 'not loaded';
  setLabels('photo'); $('r-eps').textContent = fmtP(r.fused); $('r-ms').textContent = `${r.ms.toFixed(0)} ms`;
  $('stage-t').textContent = 'this photo'; $('rec').hidden = true;
  const names = ['No fire or smoke', 'Fire', 'Smoke'], st = ['normal', 'fire', 'smoke'][i];
  const agree = r.svm ? (r.svm.indexOf(Math.max(...r.svm)) === i ? 'The feature-based SVM agrees.' : `The feature-based SVM says ${['normal', 'fire', 'smoke'][r.svm.indexOf(Math.max(...r.svm))]}.`) : '';
  const bars = [['Fire', P[1], COL.fire], ['Smoke', P[2], COL.smoke], ['Normal', P[0], COL.normal]];
  if (sure) setVerdict(st, names[i], `CNN is ${Math.round(P[i] * 100)}% sure. ${agree}`, bars);
  else setVerdict('idle', 'Uncertain', `Best guess: ${['normal', 'fire', 'smoke'][i]}, but the CNN is only ${Math.round(P[i] * 100)}% sure (below ${Math.round(PHOTO_CONF * 100)}%). `
    + `This photo is probably unlike our training images (aerial, close-up portrait, hazy background), so no alarm is raised. ${agree}`, bars);
  $('stage-grid').innerHTML = r.stages.map((s) => `<li><img src="${s.img}" alt="${s.name}"><span>${s.name}</span></li>`).join('');
}
const pdrop = $('pdrop');
['dragover', 'dragenter'].forEach((ev) => pdrop.addEventListener(ev, (e) => { e.preventDefault(); pdrop.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => pdrop.addEventListener(ev, () => pdrop.classList.remove('over')));
pdrop.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) { const fd = new FormData(); fd.append('file', e.dataTransfer.files[0]); runPhoto(fd); } });
$('pfile').addEventListener('change', (e) => { if (e.target.files[0]) { const fd = new FormData(); fd.append('file', e.target.files[0]); runPhoto(fd); } });

// ---------------------------------------------------------------- webcam (frames posted at 10 fps)
const sid = Math.random().toString(36).slice(2);
function stopCam() {
  if (camLoop) { clearInterval(camLoop); camLoop = null; }
  const v = $('cam'); if (v.srcObject) { v.srcObject.getTracks().forEach((t) => t.stop()); v.srcObject = null; }
  $('cam-btn').textContent = 'Start webcam';
}
$('cam-btn').addEventListener('click', async () => {
  if (camLoop) { stopCam(); return; }
  $('strip-wrap').hidden = false; setLabels('video'); if (info) $('r-eps').textContent = `${info.config.gate_eps.toFixed(1)} gray levels`;
  clearTimeout(pollT); job = null; recs = []; showError('');
  let stream; try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } }); }
  catch (e) { showError('Camera access was blocked. Allow it in the browser address bar, then try again.'); return; }
  const v = $('cam'); v.srcObject = stream; $('cam-btn').textContent = 'Stop webcam'; $('empty').hidden = true;
  const cv = document.createElement('canvas'); cv.width = 640; cv.height = 360; let busy = false, first = true;
  camLoop = setInterval(async () => {
    if (busy || v.readyState < 2) return; busy = true;
    cv.getContext('2d').drawImage(v, 0, 0, 640, 360);
    const blob = await new Promise((res) => cv.toBlob(res, 'image/jpeg', 0.8));
    const r = await fetch(`/api/live/${sid}${first ? '?reset=1' : ''}`, { method: 'POST', body: blob }).then((x) => x.json()).catch(() => null);
    first = false; busy = false; if (!r || r.error) return;
    $('frame').src = r.img; $('frame').hidden = false;
    recs.push({ ...r, t: recs.length / 10 }); if (recs.length > 300) recs.shift();
    playhead = recs.length - 1; setState(recs[playhead]); drawStrip();
  }, 100);
});

// ---------------------------------------------------------------- evidence tables
const LBL = { video: ['Fire probability', 'Live motion in fire region', 'Gate threshold', 'Processing'], photo: ['CNN', 'SVM on image features', 'Fused (mean)', 'Processing'] };
function setLabels(mode) { ['l-p', 'l-lm', 'l-eps', 'l-ms'].forEach((id, k) => { $(id).textContent = LBL[mode][k]; }); $('smk-row').hidden = mode === 'photo'; }
const nice = { 'CNN_rgbdv_sn': 'Ours: deltas + still-fire negatives', 'rgbdv_sn': 'Ours: deltas + still-fire negatives', 'rgb': 'RGB-only CNN', 'CNN_rgb_sn': 'RGB-only + still-fire negatives', 'CNN_rgbdv': 'RGB + deltas + variance (CNN)', 'CNN_rgb': 'RGB-only CNN', 'CNN_rgbd': 'RGB + deltas (CNN)', 'CNN_dv': 'Deltas only (CNN)',
  'CNN_rgbdv_nogmc': 'Ours without motion compensation', 'CNN_rgbdv_scratch': 'Ours without ImageNet pretraining', 'RandomForest': 'Random forest, hand-built features',
  'Bayes_Gaussian': 'Bayes classifier', 'MinDistance': 'Minimum-distance classifier', 'MLP_NN': 'Shallow neural net', 'B0_rule': 'Colour + motion rules' };
const label = (m) => { const g = m.endsWith(' +gate'); const b = g ? m.slice(0, -6) : m; return (nice[b] || b) + (g ? ', with motion gate' : ''); };
const fmt = (v) => (v === '' || v == null || isNaN(+v)) ? (v ?? '–') : (Number.isInteger(+v) ? v : (+v).toFixed(+v >= 10 ? 1 : 2));
function table(rows, cols, heads, isOurs) {
  return `<table><thead><tr>${heads.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r) =>
    `<tr class="${isOurs(r) ? 'ours' : ''}">${cols.map((c, j) => `<td>${j === 0 ? label(r[c]) : fmt(r[c])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
fetch('/api/info').then((r) => r.json()).then((d) => {
  info = d; $('mc-model').textContent = 'MobileNetV3-Small, 7-channel early fusion'; $('mc-dev').textContent = d.device.toUpperCase();
  $('r-eps').textContent = `${d.config.gate_eps.toFixed(1)} gray levels`;
  const main = (d.tables['T-MAIN'] || []).filter((r) => !r.method.endsWith('+gate') || r.method === 'CNN_rgbdv_sn +gate');
  const order = ['CNN_rgbdv_sn +gate', 'CNN_rgbdv_sn', 'CNN_rgbdv', 'CNN_rgb', 'CNN_dv', 'RandomForest', 'Bayes_Gaussian', 'MinDistance', 'B0_rule'];
  main.sort((a, b) => (order.indexOf(a.method) + 99) % 99 - (order.indexOf(b.method) + 99) % 99);
  $('t-main').innerHTML = main.length ? table(main.filter((r) => order.includes(r.method)), ['method', 'f1', 'auc', 'delay_s', 'fa_events'],
    ['Method', 'F1', 'AUC', 'Alarm after (s)', 'False alarms'], (r) => r.method.startsWith('CNN_rgbdv_sn')) : '<p>Run scripts/evaluate.py to fill this table.</p>';
  const au = d.tables['T-OOD-AUROC'] || []; const oms = ['CNN_rgbdv_sn', 'CNN_rgbdv', 'CNN_rgb', 'CNN_rgb_sn', 'CNN_dv', 'RandomForest'];
  const arows = oms.map((m) => au.find((r) => r.method === m)).filter(Boolean);
  $('t-ood').innerHTML = arows.length ? table(arows, ['method', 'auroc_static_print', 'auroc_static_shake', 'auroc_poster', 'auroc_screen_replay'],
    ['Method', 'Printed', 'Printed, shaky', 'Poster', 'Screen'], (r) => r.method === 'CNN_rgbdv_sn') : '<p>Run scripts/ood_auroc.py to fill this table.</p>';
  const pc = (d.tables['T-IMG-PERCLASS'] || []);
  $('t-img').innerHTML = pc.length ? `<table><thead><tr><th>Method</th><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>${pc.filter((r) => r.method !== 'Fusion CNN + SVM').map((r) =>
    `<tr class="${r.method.startsWith('CNN') ? 'ours' : ''}"><td>${r.method}</td><td>${r.cls}</td><td>${fmt(r.precision)}</td><td>${fmt(r.recall)}</td><td>${fmt(r.f1)}</td></tr>`).join('')}</tbody></table>` : '<p>Run scripts/image_report.py.</p>';
  const ic = (d.tables['T-IMG-CLASSICAL'] || []).filter((r) => r.preprocessing === 'CLAHE+median'), cn = (d.tables['T-IMG-CNN'] || []).filter((r) => r.set === 'test');
  const lab2 = { MinDistance: 'Minimum-distance', Bayes_Gaussian: 'Bayes classifier', kNN_k5: 'k-NN (k=5)', SVM_RBF: 'SVM (RBF)', RandomForest: 'Random forest', MLP_NN: 'Shallow neural net' };
  $('t-img2').innerHTML = (ic.length || cn.length) ? `<table><thead><tr><th>Method</th><th>Accuracy</th><th>Macro-F1</th></tr></thead><tbody>${
    cn.map((r) => `<tr class="${r.method.startsWith('CNN') ? 'ours' : ''}"><td>${r.method}</td><td>${fmt(r.acc)}</td><td>${fmt(r.macroF1)}</td></tr>`).join('')}${
    ic.map((r) => `<tr><td>${lab2[r.method] || r.method}, DIP features</td><td>${fmt(r.test_acc)}</td><td>${fmt(r.test_macroF1)}</td></tr>`).join('')}</tbody></table>` : '';
  const cv = d.tables['T-CV'] || [];
  $('t-cv').innerHTML = cv.length ? table(cv.map((r) => ({ ...r, auc: `${(+r.auc_mean).toFixed(3)} ± ${(+r.auc_std).toFixed(3)}`, f1: `${(+r.f1_mean).toFixed(3)} ± ${(+r.f1_std).toFixed(3)}` })),
    ['variant', 'auc', 'f1', 'folds'], ['Method', 'AUC', 'F1', 'Folds'], (r) => r.variant === 'rgbdv_sn') : '<p>Run scripts/cv_report.py to fill this table.</p>';
});
drawStrip();
