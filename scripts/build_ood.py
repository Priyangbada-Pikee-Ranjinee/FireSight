"""Synthetic out-of-distribution (OOD) benchmark, built ONLY from test-split videos.

  static_print   : one real fire frame held still 10 s + sensor noise + JPEG  (tripod photo of a print)
  static_shake   : same + hand-held random-walk jitter (tests GMC + gate)
  poster         : static fire crop pasted as a poster into a live non-fire scene (people moving)
  screen_replay  : a PLAYING fire crop pasted into a live scene with moire + blur (fire on a TV)
All clips are physically non-fire -> the correct output is 'no alarm'.  screen_replay is
expected to fail for any motion-based method and is reported as a known limitation.
"""
import csv, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W, H, N = 256, 144, 100
rng = np.random.default_rng(7)


def jpeg(img, q=60):
    ok, b = cv2.imencode('.jpg', img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(b, 1)[..., ::-1]


def noisy(img, s=2.0):
    return np.clip(img.astype(np.float32) + rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)


def save(out, vid, frames, kind, meta):
    frames = np.stack(frames).astype(np.uint8)
    np.savez_compressed(f'{out}/{vid}.npz', rgb=frames, labels=np.zeros(len(frames), np.uint8),
                        boxes=np.array(json.dumps([[] for _ in frames])))
    meta.append(dict(id=vid, kind=kind, n=len(frames)))


def fire_crop(rgb, boxes, pad=0.3):
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    x0 = int(max(0, x - pad * w)); y0 = int(max(0, y - pad * h)); x1 = int(min(W, x + w * (1 + pad))); y1 = int(min(H, y + h * (1 + pad)))
    return (x0, y0, x1, y1)


def main(out='data/ood'):
    os.makedirs(out, exist_ok=True)
    ms = list(csv.DictReader(open('data/manifest.csv')))
    fire = [m['id'] for m in ms if m['split'] == 'test' and m['category'] == 'fire']
    negs = [m['id'] for m in ms if m['split'] == 'test' and m['category'] != 'fire']
    meta = []
    for fi, fid in enumerate(fire):
        d = np.load(f'data/videos/{fid}.npz'); rgb = d['rgb']; boxes = json.loads(str(d['boxes']))
        pos = [i for i, b in enumerate(boxes) if b]
        for j, i in enumerate([pos[len(pos) // 3], pos[2 * len(pos) // 3]]):
            base = rgb[i]
            save(out, f'ood_static_print_{fi}{j}', [jpeg(noisy(base)) for _ in range(N)], 'static_print', meta)
            fr, tx, ty, th = [], 0.0, 0.0, 0.0
            for _ in range(N):
                tx = np.clip(tx + rng.normal(0, 0.8), -4, 4); ty = np.clip(ty + rng.normal(0, 0.8), -4, 4); th = np.clip(th + rng.normal(0, 0.15), -1, 1)
                M = cv2.getRotationMatrix2D((W / 2, H / 2), th, 1.02); M[:, 2] += (tx, ty)
                fr.append(jpeg(noisy(cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REFLECT))))
            save(out, f'ood_static_shake_{fi}{j}', fr, 'static_shake', meta)
            # poster / screen inside a live scene
            nid = negs[(2 * fi + j) % len(negs)]; bg = np.load(f'data/videos/{nid}.npz')['rgb']
            x0, y0, x1, y1 = fire_crop(base, boxes[i])
            pw = 70; ph = int(pw * (y1 - y0) / max(1, x1 - x0)); ph = int(np.clip(ph, 40, 90))
            px, py = (20 if j == 0 else W - pw - 20), 15
            poster = cv2.resize(base[y0:y1, x0:x1], (pw, ph))
            fr = []
            for k in range(N):
                f = bg[min(k, len(bg) - 1)].copy()
                cv2.rectangle(f, (px - 3, py - 3), (px + pw + 2, py + ph + 2), (235, 235, 230), -1)
                f[py:py + ph, px:px + pw] = poster
                fr.append(jpeg(noisy(f)))
            save(out, f'ood_poster_{fi}{j}', fr, 'poster', meta)
            # screen replay: crop follows the playing fire video
            yy, xx = np.mgrid[0:ph, 0:pw]; moire = (6 * np.sin(2 * np.pi * (xx * 0.37 + yy * 0.11))).astype(np.float32)[..., None]
            fr = []
            for k in range(N):
                src_i = pos[(pos.index(i) + k) % len(pos)]
                c = fire_crop(rgb[src_i], boxes[src_i]) if boxes[src_i] else (x0, y0, x1, y1)
                scr = cv2.resize(rgb[src_i][c[1]:c[3], c[0]:c[2]], (pw, ph)).astype(np.float32)
                scr = cv2.GaussianBlur(np.clip(scr * 0.9 + moire + 10, 0, 255), (3, 3), 0).astype(np.uint8)
                f = bg[min(k, len(bg) - 1)].copy()
                cv2.rectangle(f, (px - 4, py - 4), (px + pw + 3, py + ph + 3), (20, 20, 20), -1)
                f[py:py + ph, px:px + pw] = scr
                fr.append(jpeg(noisy(f)))
            save(out, f'ood_screen_replay_{fi}{j}', fr, 'screen_replay', meta)
    with open(f'{out}/ood_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'kind', 'n']); w.writeheader(); w.writerows(meta)
    print(len(meta), 'OOD clips from test videos', fire, '+', negs)


if __name__ == '__main__':
    main()
