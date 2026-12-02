"""Prepare the 3-class image dataset (DeepQuestAI Fire-Smoke-Dataset: Fire / Smoke / Neutral).
- decodes every image, drops unreadable/tiny files, resizes to 256 px long side (kept) and 224x224 (CNN)
- finds near-duplicates with a 64-bit difference hash (dHash); removes test images that duplicate a
  training image (leakage) and collapses duplicates inside training
- splits official Train into train/val (85/15, stratified, duplicate groups kept together)
Writes data/images/{train,val,test}.npz and report_assets/tables/T-IMG-DATA.csv"""
import argparse, csv, glob, os, random
import cv2, numpy as np
CLASSES = ['Neutral', 'Fire', 'Smoke']   # label 0 = normal, 1 = fire, 2 = smoke


def dhash(img, n=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (n + 1, n), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel(); return int(''.join('1' if b else '0' for b in bits), 2)


def ham(a, b): return bin(a ^ b).count('1')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', default='data_raw/fsimg/FIRE-SMOKE-DATASET')
    ap.add_argument('--dup', type=int, default=4, help='max Hamming distance for near-duplicate'); a = ap.parse_args()
    items = []
    for split in ['Train', 'Test']:
        for ci, c in enumerate(CLASSES):
            for p in sorted(glob.glob(f'{a.raw}/{split}/{c}/*')):
                im = cv2.imread(p, cv2.IMREAD_COLOR)
                if im is None or min(im.shape[:2]) < 32: continue
                items.append(dict(path=p, split=split, y=ci, h=dhash(im), shape=im.shape[:2]))
    print('readable images', len(items))
    tr = [i for i in items if i['split'] == 'Train']; te = [i for i in items if i['split'] == 'Test']
    # leakage: test images near-identical to any training image
    leak = [t for t in te if any(ham(t['h'], r['h']) <= a.dup for r in tr)]
    leak_ids = {id(t) for t in leak}
    te_clean = [t for t in te if id(t) not in leak_ids]
    # duplicate groups inside training (union by near-duplicate)
    parent = list(range(len(tr)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i in range(len(tr)):
        for j in range(i + 1, len(tr)):
            if ham(tr[i]['h'], tr[j]['h']) <= a.dup: parent[find(i)] = find(j)
    groups = {}
    for i, it in enumerate(tr): groups.setdefault(find(i), []).append(it)
    reps = [g[0] for g in groups.values()]   # one image per duplicate group
    rng = random.Random(42); val, train = [], []
    for c in range(3):
        cs = [r for r in reps if r['y'] == c]; rng.shuffle(cs); k = int(round(0.15 * len(cs)))
        val += cs[:k]; train += cs[k:]
    os.makedirs('data/images', exist_ok=True)
    def pack(lst, name):
        X256, X224 = [], []
        for it in lst:
            im = cv2.cvtColor(cv2.imread(it['path']), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]; s = 256 / max(h, w)
            small = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((256, 256, 3), np.uint8); canvas[:small.shape[0], :small.shape[1]] = small
            X256.append(canvas); X224.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA))
        np.savez_compressed(f'data/images/{name}.npz', x224=np.stack(X224), x256=np.stack(X256),
                            hw=np.array([[min(256, int(round(it['shape'][0] * 256 / max(it['shape'])))),
                                          min(256, int(round(it['shape'][1] * 256 / max(it['shape']))))] for it in lst]),
                            y=np.array([it['y'] for it in lst]), paths=np.array([os.path.relpath(it['path'], a.raw) for it in lst]))
    pack(train, 'train'); pack(val, 'val'); pack(te_clean, 'test'); pack(te, 'test_official')
    rows = []
    for name, lst in [('official Train', tr), ('after removing within-train duplicates', reps), ('train', train), ('val', val),
                      ('official Test', te), ('test leaked from train (removed)', leak), ('test (clean)', te_clean)]:
        rows.append(dict(set=name, total=len(lst), **{c: sum(1 for i in lst if i['y'] == k) for k, c in enumerate(CLASSES)}))
    with open('report_assets/tables/T-IMG-DATA.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == '__main__':
    main()
