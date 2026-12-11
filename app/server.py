"""FireSight web app: upload a video / pick a sample / use the webcam, see the detector work frame by frame.
Run:  python app/server.py   ->  http://127.0.0.1:5000
Optional RTMP/RTSP: paste the stream URL (e.g. rtmp://127.0.0.1:1935/live/fire from OBS via MediaMTX)."""
import base64, csv, glob, io, json, os, sys, threading, time, uuid
import cv2, numpy as np, torch
from flask import Flask, jsonify, request, send_file, render_template, abort, Response
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from fsd.pipeline import Detector, FIRE_HEAT, SMOKE_HEAT, _CAM_ALPHA
from fsd import window as Wn
from fsd import img_features as IF
from fsd import dip_ops as D
from fsd.model import FireNetT

app = Flask(__name__, static_folder='static', template_folder='templates')
MAX_MB = int(os.environ.get('FIRESIGHT_MAX_MB', 2048))          # largest upload, in MB
app.config['MAX_CONTENT_LENGTH'] = MAX_MB * 1024 * 1024
UP = os.path.join(ROOT, 'app', 'uploads'); os.makedirs(UP, exist_ok=True)
SAMPLES = os.path.join(ROOT, 'app', 'samples')
JOBS, LIVE = {}, {}
MAX_S = float(os.environ.get('FIRESIGHT_MAX_SECONDS', 600))   # longest video analysed, in seconds
torch.set_num_threads(max(1, os.cpu_count() - 0))
_model_lock = threading.Lock()
BASE = Detector()   # loads weights once; jobs clone lightweight state
IMG_CNN, IMG_SVM = None, None
try:
    _ck = torch.load(os.path.join(ROOT, 'ckpts', 'img_cnn.pt'), map_location='cpu')
    IMG_CNN = FireNetT(_ck['channels'], n_classes=3, pretrained=False); IMG_CNN.load_state_dict(_ck['state']); IMG_CNN.eval()
except Exception as e: print('image CNN not loaded:', e)
try:
    import joblib; IMG_SVM = joblib.load(os.path.join(ROOT, 'ckpts', 'img_svm.joblib'))
except Exception as e:
    try:   # different scikit-learn version: refit the SVM from the saved training features (a few seconds)
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        _X = np.nan_to_num(np.load(os.path.join(ROOT, 'data', 'images', 'feat_train_clahe.npy'))); _y = np.load(os.path.join(ROOT, 'data', 'images', 'train_y.npy'))
        _sc = StandardScaler().fit(_X); IMG_SVM = dict(scaler=_sc, svm=SVC(C=10, gamma='scale', probability=True, random_state=42).fit(_sc.transform(_X), _y))
        print('image SVM refitted from saved features')
    except Exception as e2: print('image SVM not available:', e, e2)
IMG_MEAN = np.array([0.485, 0.456, 0.406], np.float32); IMG_STD = np.array([0.229, 0.224, 0.225], np.float32)


def new_detector():
    d = Detector.__new__(Detector); d.cfg, d.model, d.gmc, d.variant = BASE.cfg, BASE.model, BASE.gmc, BASE.variant; d.reset()
    d.smk = []   # recent photo-CNN probabilities [normal, fire, smoke] for this video (1 s window)
    return d


# ---------------------------------------------------------------- smoke in video
# The video CNN only knows fire vs no fire (Furg labels flames only), so smoke in video uses the
# 3-class photo CNN on every analysed frame, averaged over 1 s, plus the grey low-texture smoke mask
# (CLAHE + median -> smoke rule -> morphology -> connected components) to draw where the smoke is.
SMOKE_WIN = 10      # frames averaged (1 s at 10 fps)
SMOKE_ON = 0.6      # averaged smoke probability that raises the smoke flag
SMOKE_BOX = 0.4     # draw smoke regions above this probability
SMOKE_COL = (90, 170, 235)
# Fire confirmation: the video CNN's threshold is set low (high recall), so on unusual footage
# (aerial, moving camera, brown/orange scenes) it can fire on motion alone. An alarm is kept only if
# the photo CNN, averaged over 1 s, also sees fire (>= 0.2) or fire+smoke together (>= 0.8).
CONFIRM_FIRE = 0.2
CONFIRM_FIRE_SMOKE = 0.8


def frame_scene_probs(rgb):
    """Photo CNN on one frame: probabilities for [normal, fire, smoke]. Caller holds _model_lock."""
    x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    xt = torch.from_numpy(((x.astype(np.float32) / 255 - IMG_MEAN) / IMG_STD).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        return torch.softmax(IMG_CNN(xt), 1)[0].numpy()


def smoke_step(det, rgb, small):
    """Smoke result for one video frame: 1-s averaged probability, flag and smoke-region boxes (256x144 coords)."""
    if IMG_CNN is None: return dict(smoke=0.0, smoke_raw=0.0, smoke_alarm=False, sboxes=[], photo_fire=1.0, confirmed=True)
    pc = frame_scene_probs(rgb)
    det.smk.append(pc); del det.smk[:-SMOKE_WIN]
    m3 = np.mean(det.smk, 0); avg = float(m3[2]); boxes = []
    confirmed = bool(m3[1] >= CONFIRM_FIRE or m3[1] + m3[2] >= CONFIRM_FIRE_SMOKE)
    if avg >= SMOKE_BOX:
        m = D.morph_clean(IF.smoke_mask(IF.preprocess(small)), 5, 1, 2)
        boxes = [list(map(int, b['bbox'])) for b in D.connected_blobs(m, 150)][:6]
    return dict(smoke=round(avg, 3), smoke_raw=round(float(pc[2]), 3), smoke_alarm=avg >= SMOKE_ON, sboxes=boxes,
                photo_fire=round(float(m3[1]), 3), confirmed=confirmed)


def confirm_fire(r, sm):
    """Drop a fire alarm that the photo CNN does not support (see CONFIRM_FIRE)."""
    if r['alarm'] and not sm['confirmed']:
        r.update(alarm=False, state='NORMAL (not confirmed)', boxes=[], cam=None)
    return r


def draw_smoke(img, sm, banner_h=0):
    """Draw smoke regions and a smoke tag on a 640x360 overlay."""
    sx, sy = img.shape[1] / 256, img.shape[0] / 144
    for x, y, w, h in sm['sboxes']:
        cv2.rectangle(img, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), SMOKE_COL, 2)
    if sm['smoke_alarm']:
        txt = f"SMOKE {sm['smoke']:.2f}"; y0 = img.shape[0] - 10
        cv2.rectangle(img, (6, y0 - 20), (14 + 11 * len(txt), y0 + 6), SMOKE_COL, -1)
        cv2.putText(img, txt, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def resolve_youtube(url):
    """Turn a YouTube page link (video or live) into a direct stream address OpenCV can read, using yt-dlp.
    Audio is not needed, so video-only formats are fine; mp4/H.264 up to 720p is preferred because OpenCV reads it best."""
    import yt_dlp
    base = dict(quiet=True, no_warnings=True, noplaylist=True, no_color=True)
    with yt_dlp.YoutubeDL(base) as ydl:                      # no format filter: just list what YouTube offers
        info = ydl.extract_info(url, download=False, process=True)
    fmts = [f for f in (info.get('formats') or []) if f.get('url') and f.get('vcodec') not in (None, 'none')
            and (f.get('height') or 0) > 0 and f.get('protocol') not in ('mhtml',)]
    if not fmts:
        raise RuntimeError('YouTube offered no video formats. Install Deno (winget install DenoLand.Deno) and update yt-dlp')
    def rank(f):
        h = f.get('height') or 0
        return (h <= 720, 'avc' in (f.get('vcodec') or ''), f.get('ext') == 'mp4', h if h <= 720 else -h)
    best = max(fmts, key=rank)
    return best['url'], info.get('title') or url


def decode_image(buf):
    """Decode an uploaded photo to BGR. OpenCV handles JPG/PNG/BMP/WEBP; Pillow covers AVIF (and others) if OpenCV cannot."""
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if im is not None: return im
    try:
        from PIL import Image, ImageOps
        pim = ImageOps.exif_transpose(Image.open(io.BytesIO(buf.tobytes()))).convert('RGB')
        return cv2.cvtColor(np.asarray(pim), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def jpeg(rgb, q=85):
    return cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def run_job(job):
    try:
        cap = cv2.VideoCapture(job['source'])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1 or fps > 120: fps = 30.0
        step = fps / 10.0; nxt = 0.0; i = 0; det = new_detector(); t_start = time.time()
        writer = None
        while not job['cancel']:
            ok, fr = cap.read()
            if not ok: break
            if i + 1e-6 < nxt: i += 1; continue
            nxt += step; i += 1
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            with _model_lock:
                r = det.step(rgb)
                small = det.rgb[-1]; sm = smoke_step(det, rgb, small); confirm_fire(r, sm)
            job['raw'].append(small); job['gray'].append(det.gray[-1]); job['A'].append(det.A[-1])
            disp = Detector.render(rgb if rgb.shape[1] <= 1280 else cv2.resize(rgb, (1280, 720)), r, (640, 360), banner=False)
            job['frames'].append(jpeg(draw_smoke(disp, sm)))
            if writer is None:
                writer = cv2.VideoWriter(job['out_mp4'], cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 360))
            writer.write(cv2.cvtColor(draw_smoke(Detector.render(rgb, r, (640, 360), banner=True), sm), cv2.COLOR_RGB2BGR))
            job['records'].append(dict(i=len(job['records']), t=round(len(job['records']) / 10, 1), prob=round(r['prob'], 4),
                                       score=round(r['score'], 4), alarm=r['alarm'], gate_ok=r['gate_ok'],
                                       long_motion=None if r['long_motion'] is None else round(r['long_motion'], 2),
                                       state=r['state'], boxes=r['boxes'], ms=round(r['ms'], 1),
                                       smoke=sm['smoke'], smoke_raw=sm['smoke_raw'], smoke_alarm=sm['smoke_alarm'], sboxes=sm['sboxes'],
                                       photo_fire=sm['photo_fire'], confirmed=sm['confirmed']))
            if len(job['records']) >= MAX_S * 10: job['truncated'] = True; break
        job['proc_fps'] = len(job['records']) / max(time.time() - t_start, 1e-6)
        if writer: writer.release()
        job['status'] = 'done'
    except Exception as e:  # surface the reason in the UI
        job['status'] = 'error'; job['error'] = f'{type(e).__name__}: {e}'


def start_job(source, name):
    jid = uuid.uuid4().hex[:10]
    job = dict(id=jid, name=name, source=source, status='running', cancel=False, records=[], frames=[], raw=[], gray=[], A=[],
               out_mp4=os.path.join(UP, f'{jid}_annotated.mp4'), truncated=False)
    JOBS[jid] = job; threading.Thread(target=run_job, args=(job,), daemon=True).start(); return jid


@app.errorhandler(413)
def too_large(e):
    return jsonify(error=f'This file is larger than {MAX_MB} MB. Use a shorter clip or record in 720p.'), 413


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/info')
def info():
    tabs = {}
    for fn in ['T-MAIN.csv', 'T-OOD.csv', 'T-OOD-AUROC.csv', 'T-CV.csv', 'T-LOC.csv', 'T-ABLATION.csv', 'T-IMG-PERCLASS.csv', 'T-IMG-CLASSICAL.csv', 'T-IMG-CNN.csv']:
        p = os.path.join(ROOT, 'report_assets', 'tables', fn)
        if os.path.exists(p): tabs[fn[:-4]] = list(csv.DictReader(open(p)))
    return jsonify(model=BASE.variant, gmc=BASE.gmc, config=BASE.cfg, tables=tabs,
                   device='cuda' if torch.cuda.is_available() else 'cpu')


@app.route('/api/samples')
def samples():
    meta = json.load(open(os.path.join(SAMPLES, 'samples.json'))) if os.path.exists(os.path.join(SAMPLES, 'samples.json')) else []
    return jsonify(meta)


@app.route('/api/run', methods=['POST'])
def run():
    if 'file' in request.files:
        f = request.files['file']
        if not f.filename: return jsonify(error='Choose a video file first.'), 400
        path = os.path.join(UP, uuid.uuid4().hex[:8] + os.path.splitext(f.filename)[1].lower()); f.save(path)
        return jsonify(job=start_job(path, f.filename))
    data = request.get_json(silent=True) or {}
    if data.get('sample'):
        p = os.path.join(SAMPLES, os.path.basename(data['sample']))
        if not os.path.exists(p): return jsonify(error='That sample clip is missing from app/samples.'), 404
        return jsonify(job=start_job(p, data['sample']))
    if data.get('url'):
        u = data['url'].strip()
        if not u.split('://')[0] in ('rtmp', 'rtsp', 'http', 'https'): return jsonify(error='Stream URLs must start with rtmp://, rtsp:// or http(s)://'), 400
        name = u
        if any(h in u for h in ('youtube.com/', 'youtu.be/')):
            try:
                u, name = resolve_youtube(u)
            except ImportError:
                return jsonify(error='YouTube links need yt-dlp. Stop the app and run: .venv\\Scripts\\python.exe -m pip install yt-dlp'), 400
            except Exception as e:
                import re as _re
                msg = _re.sub(r'\x1b\[[0-9;]*m', '', str(e))
                if 'not a bot' in msg or 'Sign in' in msg:
                    return jsonify(error='YouTube blocked this server ("confirm you are not a bot"). This happens on cloud machines '
                                         'such as Google Colab. Run the app on your own laptop for YouTube links, or download the '
                                         'video and use the Video tab.'), 400
                return jsonify(error=f'Could not open that YouTube link: {msg[:200]}'), 400
        return jsonify(job=start_job(u, name))
    return jsonify(error='Send a file, a sample name or a stream URL.'), 400


@app.route('/api/job/<jid>')
def job_status(jid):
    j = JOBS.get(jid) or abort(404); since = int(request.args.get('since', 0))
    return jsonify(id=jid, name=j['name'], status=j['status'], error=j.get('error'), n=len(j['records']),
                   records=j['records'][since:], truncated=j['truncated'], proc_fps=j.get('proc_fps'))


@app.route('/api/job/<jid>/frame/<int:i>.jpg')
def job_frame(jid, i):
    j = JOBS.get(jid) or abort(404)
    if i >= len(j['frames']): abort(404)
    return Response(j['frames'][i], mimetype='image/jpeg', headers={'Cache-Control': 'max-age=3600'})


@app.route('/api/job/<jid>/stages/<int:i>')
def job_stages(jid, i):
    j = JOBS.get(jid) or abort(404)
    if i < Wn.NEED or i >= len(j['raw']): return jsonify(stages=[], note='Stages need 0.5 s of history; pick a later frame.')
    lo = max(0, i - Wn.LONG - 1)
    rgb, gray, A = j['raw'][lo:i + 1], j['gray'][lo:i + 1], j['A'][lo:i + 1]
    x = Wn.build_window(rgb, gray, A, len(rgb) - 1, BASE.gmc)
    with _model_lock:
        cam, p = BASE.model.gradcam(torch.from_numpy(x[None]))
    cam = Detector.guided_cam(cam[0].numpy(), x, Wn.fire_roi(rgb[-1]), pred_cls=1)
    st = Detector.stages(rgb[-1], x, cam)
    st['grey low-texture smoke mask'] = cv2.cvtColor(D.morph_clean(IF.smoke_mask(IF.preprocess(rgb[-1])), 5, 1, 2), cv2.COLOR_GRAY2RGB)
    return jsonify(stages=[dict(name=k, img='data:image/jpeg;base64,' + base64.b64encode(jpeg(cv2.resize(v, (256, 144)), 80)).decode())
                           for k, v in st.items()], prob=float(p[0]))


@app.route('/api/job/<jid>/download/<kind>')
def job_download(jid, kind):
    j = JOBS.get(jid) or abort(404)
    if kind == 'video' and os.path.exists(j['out_mp4']):
        return send_file(j['out_mp4'], as_attachment=True, download_name=f"firesight_{jid}.mp4")
    if kind == 'csv':
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(j['records'][0])); w.writeheader(); w.writerows(j['records'])
        return Response(buf.getvalue(), mimetype='text/csv', headers={'Content-Disposition': f'attachment; filename=firesight_{jid}.csv'})
    abort(404)


@app.route('/api/image', methods=['POST'])
def image():
    """Photo mode: 3-class fire / smoke / normal with DIP stages, CNN, SVM and fused probabilities."""
    if 'file' in request.files:
        buf = np.frombuffer(request.files['file'].read(), np.uint8)
    elif (request.get_json(silent=True) or {}).get('sample'):
        p = os.path.join(SAMPLES, 'images', os.path.basename(request.get_json()['sample']))
        if not os.path.exists(p): return jsonify(error='That sample photo is missing from app/samples/images.'), 404
        buf = np.fromfile(p, np.uint8)
    else:
        return jsonify(error='Choose a photo first.'), 400
    im = decode_image(buf)
    if im is None: return jsonify(error='That file could not be read as an image. Use JPG, PNG, WEBP or AVIF.'), 400
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); t0 = time.time()
    h, w = rgb.shape[:2]; sc = 256 / max(h, w); small = cv2.resize(rgb, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    out = dict(classes=IF.CLASS_NAMES)
    probs = []
    if IMG_SVM is not None:
        f = np.nan_to_num(IF.image_features(small))[None]
        ps = IMG_SVM['svm'].predict_proba(IMG_SVM['scaler'].transform(f))[0]; out['svm'] = [round(float(v), 3) for v in ps]; probs.append(ps)
    cam_img = None
    if IMG_CNN is not None:
        x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        xt = torch.from_numpy(((x.astype(np.float32) / 255 - IMG_MEAN) / IMG_STD).transpose(2, 0, 1)[None].copy())
        with _model_lock, torch.no_grad():
            pc = torch.softmax(IMG_CNN(xt), 1)[0].numpy()
        out['cnn'] = [round(float(v), 3) for v in pc]; probs.append(pc)
        cls = int(pc.argmax())
        if cls != 0:
            with _model_lock:
                cam, _ = IMG_CNN.gradcam(xt, cls=cls)
            cam = cv2.resize(cam[0].numpy(), (small.shape[1], small.shape[0]))
            pre = IF.preprocess(small)
            if cls == 1:
                region = D.fire_color_mask(pre) | D.fire_color_mask_hsv(pre) | D.fire_color_mask_rgb(pre, 150)
                heat = FIRE_HEAT[(cam * 255).astype(np.uint8)]
            else:
                region = IF.smoke_mask(pre)
                heat = SMOKE_HEAT[(cam * 255).astype(np.uint8)]
            region = D.morph_clean(region, 3, 1, 2)
            cam = cam * (region / (region.max() + 1e-6)); cam = cam / (cam.max() + 1e-8)
            a = (cam ** 1.1 * _CAM_ALPHA)[..., None]
            cam_img = (small * (1 - a) + heat * a).astype(np.uint8)
    P = np.mean(probs, 0) if probs else np.array([1, 0, 0])
    out['fused'] = [round(float(v), 3) for v in P]; out['label'] = IF.CLASS_NAMES[int((np.array(out['cnn']) if 'cnn' in out else P).argmax())]
    st = IF.stage_images(small)
    if cam_img is not None: st['Grad-CAM (CNN)'] = cam_img
    out['stages'] = [dict(name=k, img='data:image/jpeg;base64,' + base64.b64encode(jpeg(v if v.ndim == 3 else cv2.cvtColor(v, cv2.COLOR_GRAY2RGB), 82)).decode()) for k, v in st.items()]
    show = cam_img if cam_img is not None else st['connected components']
    out['img'] = 'data:image/jpeg;base64,' + base64.b64encode(jpeg(cv2.resize(show, (show.shape[1] * 2, show.shape[0] * 2)), 85)).decode()
    out['ms'] = round((time.time() - t0) * 1000, 1)
    return jsonify(out)


@app.route('/api/live/<sid>', methods=['POST'])
def live(sid):
    """Webcam mode: the browser posts ~10 JPEG frames/s; we return the overlay and state."""
    d = LIVE.get(sid)
    if d is None or request.args.get('reset'):
        d = LIVE[sid] = new_detector()
    buf = np.frombuffer(request.data, np.uint8); fr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if fr is None: return jsonify(error='Frame could not be decoded.'), 400
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    with _model_lock:
        r = d.step(rgb)
        sm = smoke_step(d, rgb, d.rgb[-1]); confirm_fire(r, sm)
    ov = draw_smoke(Detector.render(rgb, r, (640, 360), banner=False), sm)
    return jsonify(state=r['state'], prob=round(r['prob'], 3), score=round(r['score'], 3), alarm=r['alarm'], gate_ok=r['gate_ok'],
                   long_motion=r['long_motion'], ms=round(r['ms'], 1),
                   smoke=sm['smoke'], smoke_alarm=sm['smoke_alarm'], photo_fire=sm['photo_fire'],
                   img='data:image/jpeg;base64,' + base64.b64encode(jpeg(ov, 75)).decode())


if __name__ == '__main__':
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=int(os.environ.get('PORT', 5000)), threaded=True)
