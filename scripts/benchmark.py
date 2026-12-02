"""Efficiency: params, MACs, per-stage latency of the streaming pipeline -> T-EFF.csv"""
import csv, os, sys, time
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd.model import FireNetT, count_params
from fsd.pipeline import Detector
from fsd import window as Wn, dip_ops as D


def macs(model, x):
    tot = [0]
    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.Linear): tot[0] += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad(): model(x)
    for h in hs: h.remove()
    return tot[0]


def timeit(fn, n=30):
    for _ in range(3): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1000


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; rows = []
    for v in ['rgb', 'rgbdv']:
        m = FireNetT(Wn.CHANNELS[v], pretrained=False).eval(); x = torch.randn(1, 7, 144, 256)
        rows.append(dict(item=f'CNN {v}: params (M)', value=round(count_params(m) / 1e6, 3)))
        rows.append(dict(item=f'CNN {v}: GMACs / frame', value=round(macs(m, x) / 1e9, 4)))
        md = m.to(dev); xd = x.to(dev)
        with torch.no_grad(): rows.append(dict(item=f'CNN {v}: forward ms ({dev}, batch 1)', value=round(timeit(lambda: md(xd)), 2)))
        rows.append(dict(item=f'CNN {v}: Grad-CAM ms ({dev})', value=round(timeit(lambda: md.gradcam(xd), 15), 2)))
    z = np.load('data/videos/furg_hand_held_winnebago.npz')['rgb']
    g = [D.to_gray(f) for f in z[:40]]
    rows.append(dict(item='SIFT+RANSAC GMC ms / frame pair (CPU)', value=round(timeit(lambda: D.estimate_global_motion(g[0], g[1], 'sift'), 20), 2)))
    rows.append(dict(item='ORB+RANSAC GMC ms / frame pair (CPU)', value=round(timeit(lambda: D.estimate_global_motion(g[0], g[1], 'orb'), 20), 2)))
    det = Detector(); ts = []
    for f in z[:120]:
        r = det.step(f); ts.append(r['ms'])
    rows.append(dict(item='full streaming step ms (median, incl. GMC, gate, CAM when alarmed)', value=round(float(np.median(ts[Wn.NEED + 1:])), 1)))
    rows.append(dict(item='streaming throughput fps (1/median step)', value=round(1000 / np.median(ts[Wn.NEED + 1:]), 1)))
    rows.append(dict(item='device', value=dev + (' ' + torch.cuda.get_device_name(0) if dev == 'cuda' else f' ({os.cpu_count()} cores)')))
    with open('report_assets/tables/T-EFF.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['item', 'value']); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)


if __name__ == '__main__':
    main()
