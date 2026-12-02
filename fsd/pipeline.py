"""Streaming detector used by the web app (and CLI). Same preprocessing as training (fsd.window)."""
import json, os, time
from collections import deque
import cv2, numpy as np, torch
from . import dip_ops as D
from . import window as Wn
from .model import FireNetT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IRON = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO)[:, 0, ::-1]  # RGB LUT


class StreamSmoother:
    """Online k-of-n + hysteresis (identical logic to fsd.metrics.smooth_alarm)."""
    def __init__(self, tau_on=0.6, tau_off=0.4, k=3, n=5):
        self.tau_on, self.tau_off, self.k, self.n = tau_on, tau_off, k, n
        self.hits = deque(maxlen=n); self.on = False; self.low = 0

    def __call__(self, p):
        self.hits.append(p > self.tau_on)
        if not self.on and sum(self.hits) >= self.k: self.on, self.low = True, 0
        elif self.on:
            self.low = self.low + 1 if p < self.tau_off else 0
            if self.low >= self.n: self.on = False
        return self.on


class Detector:
    def __init__(self, ckpt=None, config=None):
        ckpt = ckpt or os.path.join(ROOT, 'ckpts', 'rgbdv_sn.pt')
        cfg_path = config or os.path.join(ROOT, 'ckpts', 'deploy_config.json')
        self.cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else dict(threshold=0.5, gate_eps=2.0, smoothing=dict(tau_on=0.6, tau_off=0.4, k=3, n=5))
        ck = torch.load(ckpt, map_location='cpu')
        self.model = FireNetT(ck['channels'], pretrained=False); self.model.load_state_dict(ck['state']); self.model.eval()
        self.gmc = ck.get('gmc', True); self.variant = ck.get('variant', 'rgbdv')
        self.reset()

    def reset(self):
        L = Wn.LONG + 2
        self.rgb, self.gray, self.A = deque(maxlen=L), deque(maxlen=L), deque(maxlen=L)
        self.smooth = StreamSmoother(**self.cfg['smoothing']); self.n = 0

    def push(self, frame_rgb):
        f = cv2.resize(frame_rgb, (256, 144), interpolation=cv2.INTER_AREA)
        g = D.to_gray(f)
        A = D.estimate_global_motion(self.gray[-1], g, 'sift')[0] if self.gray else np.float32([[1, 0, 0], [0, 1, 0]])
        self.rgb.append(f); self.gray.append(g); self.A.append(A); self.n += 1

    def step(self, frame_rgb, want_cam=True):
        """Feed one frame (any size, RGB, ~10 fps). Returns a result dict."""
        t0 = time.time(); self.push(frame_rgb)
        res = dict(idx=self.n - 1, prob=0.0, score=0.0, alarm=False, gate_ok=True, long_motion=None,
                   state='WARMING UP', boxes=[], color_frac=0.0, cam=None)
        if len(self.rgb) <= Wn.NEED:
            res['ms'] = (time.time() - t0) * 1000; return res
        rgb, gray, A = list(self.rgb), list(self.gray), list(self.A); t = len(rgb) - 1
        x = Wn.build_window(rgb, gray, A, t, self.gmc)
        xt = torch.from_numpy(x[None])
        roi = Wn.fire_roi(rgb[t]); cf = float((roi > 0).mean())
        lm = Wn.long_motion(gray, A, t, roi); gate_ok = lm >= self.cfg['gate_eps']
        with torch.no_grad():
            p = float(torch.softmax(self.model(xt), 1)[0, 1])
        s = float(np.clip(0.5 * p / max(self.cfg['threshold'], 1e-6), 0, 1))
        alarm = self.smooth(s if gate_ok else 0.0)
        cam = None
        if want_cam and (s > 0.5 or alarm):
            cam = self.model.gradcam(xt)[0][0].numpy()
        boxes = self.boxes_from(cam, roi, x) if cam is not None else []
        if alarm: state = 'FIRE'
        elif not gate_ok and cf > 0.001: state = 'STATIC FIRE-LIKE (suppressed)'
        else: state = 'NORMAL'
        res.update(prob=p, score=s, alarm=bool(alarm), gate_ok=bool(gate_ok), long_motion=lm, state=state,
                   boxes=boxes, color_frac=cf, cam=cam, window=x, ms=(time.time() - t0) * 1000)
        return res

    @staticmethod
    def boxes_from(cam, roi, x):
        motion = (x[4] * Wn.DSCALE > 8).astype(np.uint8)
        hot = (cam > 0.45).astype(np.uint8)
        m = hot & ((cv2.dilate(roi, np.ones((7, 7), np.uint8)) > 0) | (motion > 0)).astype(np.uint8)
        m = D.morph_clean(m * 255, 5, 1, 2)
        return [b['bbox'] for b in D.connected_blobs(m, 25)]

    # ------------------------------------------------------------ rendering
    @staticmethod
    def render(frame_rgb, res, size=(640, 360), banner=True):
        out = cv2.resize(frame_rgb, size, interpolation=cv2.INTER_LINEAR)
        sx, sy = size[0] / 256, size[1] / 144
        if res.get('cam') is not None and res['state'] == 'FIRE':
            cam = cv2.resize(res['cam'], size); heat = IRON[(cam * 255).astype(np.uint8)]
            a = (np.clip(cam, 0, 1) ** 1.5 * 0.65)[..., None]
            out = (out * (1 - a) + heat * a).astype(np.uint8)
        col = {'FIRE': (214, 51, 30), 'NORMAL': (63, 125, 110)}.get(res['state'], (107, 91, 168))
        for x, y, w, h in res.get('boxes', []):
            cv2.rectangle(out, (int(x * sx), int(y * sy)), (int((x + w) * sx), int((y + h) * sy)), col, 2)
        if banner:
            txt = f"{res['state']}   p={res['prob']:.2f}"
            cv2.rectangle(out, (0, 0), (size[0], 26), col, -1)
            cv2.putText(out, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    @staticmethod
    def stages(rgb, x, cam):
        """DIP intermediate outputs for one frame (for the web UI stage strip)."""
        def heat(a, vmax):  return IRON[np.clip(a / vmax * 255, 0, 255).astype(np.uint8)]
        roi = D.fire_color_mask(rgb)
        mot = D.otsu_with_floor(np.clip(x[4] * Wn.DSCALE, 0, 255).astype(np.uint8), 10)[1]
        both = D.morph_clean(cv2.bitwise_and(roi, mot), 3, 1, 2)
        cca = rgb.copy()
        for b in D.connected_blobs(both, 8):
            bx, by, bw, bh = b['bbox']; cv2.rectangle(cca, (bx, by), (bx + bw, by + bh), (0, 255, 120), 1)
        return {
            'enhanced (CLAHE on Y)': D.enhance_rgb(rgb),
            'delta k=1': heat(x[3], 1.5), 'delta k=4 (GMC)': heat(x[5], 1.5), 'temporal variance': heat(x[6], 1.5),
            'YCbCr fire colour': cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB),
            'colour AND Otsu motion, morphology': cv2.cvtColor(both, cv2.COLOR_GRAY2RGB),
            'connected components': cca,
            'Grad-CAM': heat(cam, 1.0) if cam is not None else np.full_like(rgb, 30),
        }
