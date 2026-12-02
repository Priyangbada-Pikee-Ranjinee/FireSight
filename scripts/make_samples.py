"""Write demo clips for the web app (test-split + OOD only, so the demo never shows training footage)."""
import json, os, sys
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, 'app', 'samples')
RAW = os.environ.get('RAW', 'data_raw')
os.makedirs(OUT, exist_ok=True)


def cut(src, dst, seconds=20, start=0, width=854):
    cap = cv2.VideoCapture(src); fps = cap.get(5) or 30; cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps)); w = None
    for _ in range(int(seconds * fps)):
        ok, f = cap.read()
        if not ok: break
        h = int(f.shape[0] * width / f.shape[1]) // 2 * 2; f = cv2.resize(f, (width, h))
        w = w or cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, h)); w.write(f)
    w.release()


def from_npz(npz, dst, size=(512, 288)):
    rgb = np.load(npz)['rgb']; w = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    for f in rgb: w.write(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR))
    w.release()


S = [
    ('fire', 'Real fire, hand-held', 'Motorhome fire filmed while walking', lambda d: cut(f'{RAW}/furg/hand_held_winnebago.mp4', d, 25), 'real_fire_handheld.mp4'),
    ('fire', 'Car fire with heavy smoke', 'Fixed camera, people moving nearby', lambda d: cut(f'{RAW}/furg/car2.mp4', d, 25), 'car_fire_smoke.mp4'),
    ('fire', 'Distant fire, hand-held', 'Small flame region, shaky camera', lambda d: cut(f'{RAW}/furg/hand_held_camera_wildfire.mp4', d, 25), 'distant_fire.mp4'),
    ('ood', 'Printed fire, hand-held', 'A still fire photo filmed with camera shake', lambda d: from_npz('data/ood/ood_static_shake_20.npz', d), 'printed_fire_shaky.mp4'),
    ('ood', 'Fire poster in a busy scene', 'Static fire picture, live traffic around it', lambda d: from_npz('data/ood/ood_poster_11.npz', d), 'poster_in_scene.mp4'),
    ('ood', 'Fire video on a screen', 'Known limitation: replayed fire really moves', lambda d: from_npz('data/ood/ood_screen_replay_00.npz', d), 'screen_replay.mp4'),
    ('normal', 'Street with cyclists and cars', 'No fire, lots of motion', lambda d: cut(f'{RAW}/intel/person-bicycle-car-detection.mp4', d, 25), 'street_no_fire.mp4'),
    ('normal', 'Robot camera, outdoors', 'No fire, moving camera', lambda d: cut(f'{RAW}/furg/coolerbot.mp4', d, 25, 20), 'robot_no_fire.mp4'),
]
meta = []
for kind, title, note, fn, fname in S:
    fn(os.path.join(OUT, fname)); meta.append(dict(kind=kind, title=title, note=note, file=fname)); print('wrote', fname)
json.dump(meta, open(os.path.join(OUT, 'samples.json'), 'w'), indent=1)
