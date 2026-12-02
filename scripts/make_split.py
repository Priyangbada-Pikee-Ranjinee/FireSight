"""Scene-grouped split (run after build_dataset.py).

Some Furg files are cuts of the same scene (house2/house3, house4/house5,
case2_*, hand_held_nasa_training*). Splitting by file would leak a scene across
splits, so we split by *scene group*. Also assigns 5 grouped CV folds.
"""
import csv, random, re

SCENE_RULES = [
    (r'furg_house[23]$', 'furg_house23'),
    (r'furg_house[45]$', 'furg_house45'),
    (r'furg_case2_', 'furg_case2'),
    (r'furg_hand_held_nasa_training', 'furg_nasa'),
    (r'intel_head-pose-face-detection', 'intel_headpose'),   # same studio, 3 cuts
    (r'intel_face-demographics-walking', 'intel_facedemo'),  # same corridor, 2 cuts
    (r'intel_bolt', 'intel_bolt'),
]


def scene_of(vid):
    for pat, g in SCENE_RULES:
        if re.search(pat, vid):
            return g
    return vid


def main(path='data/manifest.csv', seed=42):
    ms = list(csv.DictReader(open(path)))
    for m in ms:
        m['scene'] = scene_of(m['id'])
    groups = {}
    for m in ms:
        groups.setdefault(m['scene'], []).append(m)
    # a group's category = fire if any member is a fire video
    def gcat(g):
        cats = {m['category'] for m in groups[g]}
        return 'fire' if 'fire' in cats else cats.pop()
    rng = random.Random(seed)
    plan = {'fire': (3, 3), 'furg_neg': (1, 1), 'intel_neg': (2, 3)}  # (val, test) groups
    for cat, (nv, nt) in plan.items():
        gs = sorted([g for g in groups if gcat(g) == cat]); rng.shuffle(gs)
        for j, g in enumerate(gs):
            s = 'test' if j < nt else ('val' if j < nt + nv else 'train')
            for m in groups[g]:
                m['split'] = s
        for j, g in enumerate(gs):
            for m in groups[g]:
                m['fold'] = j % 5
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ms[0].keys())); w.writeheader(); w.writerows(ms)
    for s in ['train', 'val', 'test']:
        sub = [m for m in ms if m['split'] == s]
        nf = sum(int(m['n']) for m in sub)
        print(f"{s:5s} videos={len(sub):2d} scenes={len({m['scene'] for m in sub}):2d} frames={nf} "
              f"fire-frac={sum(float(m['pos_frac'])*int(m['n']) for m in sub)/nf:.2f}  "
              + ', '.join(m['id'] for m in sub if m['category'] == 'fire'))
    for s1 in ['train', 'val', 'test']:
        for s2 in ['train', 'val', 'test']:
            if s1 < s2:
                a = {m['scene'] for m in ms if m['split'] == s1}; b = {m['scene'] for m in ms if m['split'] == s2}
                assert not a & b, (s1, s2, a & b)
    print('OK: zero scene overlap between splits')


if __name__ == '__main__':
    main()
