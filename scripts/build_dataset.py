"""Build the standardized video dataset.

Sources (all public, fetched from GitHub):
  * Furg-Fire-Dataset (Steffens et al., LARS 2015): 23 videos, per-frame fire boxes
  * Intel IoT DevKit sample-videos: 17 real non-fire surveillance/indoor videos

Every video is resampled to 10 fps by timestamp (no frame duplication, which would
create artificial zero-delta frames and a shortcut), resized to 256x144, capped at
90 s, and stored as data/videos/<id>.npz with per-frame labels and boxes.
The split is grouped by source video, so no frames of one video land in two splits.
"""
import argparse, glob, json, os, re, random
import cv2, numpy as np

W, H, FPS, CAP_S = 256, 144, 10.0, 90.0


def parse_furg_xml(path):
    t = open(path).read()
    fw = int(re.search(r'<frameWidth>(\d+)', t).group(1))
    fh = int(re.search(r'<frameHeight>(\d+)', t).group(1))
    out = {}
    for fn, body in re.findall(r'<frameNumber>(\d+)</frameNumber>\s*<annotations>(.*?)</annotations>', t, re.S):
        nums = [int(v) for v in re.findall(r'-?\d+', body)]
        out[int(fn)] = [nums[i:i + 4] for i in range(0, len(nums) - 3, 4)]
    return out, fw, fh


def read_resampled(path, fps_out=FPS, cap_s=CAP_S):
    cap = cv2.VideoCapture(path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_in = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = min(n_in / fps_in, cap_s)
    want = [int(round(k / fps_out * fps_in)) for k in range(int(dur * fps_out))]
    want_set = {}
    for k, s in enumerate(want):
        want_set.setdefault(s, []).append(k)
    frames, src_idx, i = [None] * len(want), list(want), 0
    while True:
        ok, fr = cap.read()
        if not ok or i > want[-1]:
            break
        if i in want_set:
            small = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            for k in want_set[i]:
                frames[k] = small
        i += 1
    keep = [k for k, f in enumerate(frames) if f is not None]
    return np.stack([frames[k] for k in keep]), [src_idx[k] for k in keep], fps_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='data_raw')
    ap.add_argument('--out', default='data')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/videos', exist_ok=True)
    manifest = []
    vids = [(p, 'furg') for p in sorted(glob.glob(f'{a.raw}/furg/*.mp4'))] + \
           [(p, 'intel') for p in sorted(glob.glob(f'{a.raw}/intel/*.mp4'))]
    xmls = {os.path.basename(x).lower(): x for x in glob.glob(f'{a.raw}/furg/*.xml')}
    for p, src in vids:
        vid = f'{src}_{os.path.splitext(os.path.basename(p))[0].lower()}'
        frames, sidx, fps_in = read_resampled(p)
        labels = np.zeros(len(frames), np.uint8)
        boxes = [[] for _ in frames]
        if src == 'furg':
            ann, fw, fh = parse_furg_xml(xmls[os.path.basename(p).replace('.mp4', '.xml').lower()])
            sx, sy = W / fw, H / fh
            for k, s in enumerate(sidx):
                bb = ann.get(s, [])
                boxes[k] = [[x * sx, y * sy, w * sx, h * sy] for x, y, w, h in bb if w > 0 and h > 0]
                labels[k] = 1 if boxes[k] else 0
        np.savez_compressed(f'{a.out}/videos/{vid}.npz', rgb=frames[..., ::-1].copy(), labels=labels,
                            boxes=np.array(json.dumps(boxes)))
        cat = 'fire' if labels.mean() > 0.3 else ('furg_neg' if src == 'furg' else 'intel_neg')
        manifest.append(dict(id=vid, source=src, path=p, fps_in=round(fps_in, 2), n=len(frames),
                             pos_frac=round(float(labels.mean()), 3), category=cat,
                             license='Furg: see repo LICENSE' if src == 'furg' else 'Apache-2.0 (Intel sample-videos)'))
        print(f'{vid:50s} n={len(frames):4d} pos={labels.mean():.2f} {cat}')
    # grouped, stratified split by source video
    rng = random.Random(a.seed)
    for cat, (nv, nt) in {'fire': (3, 4), 'furg_neg': (1, 1), 'intel_neg': (3, 4)}.items():
        ids = [m for m in manifest if m['category'] == cat]
        rng.shuffle(ids)
        for j, m in enumerate(ids):
            m['split'] = 'test' if j < nt else ('val' if j < nt + nv else 'train')
    # 5-fold grouped CV assignment (stratified round-robin)
    for cat in ['fire', 'furg_neg', 'intel_neg']:
        ids = sorted([m for m in manifest if m['category'] == cat], key=lambda m: m['id'])
        rng.shuffle(ids)
        for j, m in enumerate(ids):
            m['fold'] = j % 5
    import csv
    with open(f'{a.out}/manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader(); w.writerows(manifest)
    for s in ['train', 'val', 'test']:
        ms = [m for m in manifest if m['split'] == s]
        print(s, len(ms), 'videos', sum(m['n'] for m in ms), 'frames',
              'fire-frac=%.2f' % (sum(m['pos_frac'] * m['n'] for m in ms) / sum(m['n'] for m in ms)))
    tr = {m['id'] for m in manifest if m['split'] == 'train'}
    te = {m['id'] for m in manifest if m['split'] == 'test'}
    assert not tr & te


if __name__ == '__main__':
    main()
