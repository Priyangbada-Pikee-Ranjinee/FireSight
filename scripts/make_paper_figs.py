"""Paper figures: Grad-CAM vs GT boxes, OOD score traces, dataset collage."""
import csv, json, os, sys
import cv2, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.evaluate import load_ckpt
from scripts.train import VideoStore
from fsd.pipeline import Detector, IRON
from fsd import window as Wn
FIG = 'report_assets/figures'
plt.rcParams.update({'font.size': 8, 'figure.dpi': 160})


def main(ckpt='ckpts/rgbdv_sn.pt'):
    torch.set_num_threads(os.cpu_count())
    m, meta = load_ckpt(ckpt); name = os.path.basename(ckpt)[:-3]
    picks = [('furg_hand_held_winnebago', 120), ('furg_car2', 150), ('furg_hand_held_camera_wildfire', 150)]
    store = VideoStore([v for v, _ in picks])
    fig, ax = plt.subplots(2, 3, figsize=(9, 3.4))
    for j, (v, t) in enumerate(picks):
        z = np.load(f'data/videos/{v}.npz'); boxes = json.loads(str(z['boxes']))
        x, _ = store.window(v, t, meta['gmc']); cam, p = m.gradcam(torch.from_numpy(x[None])); cam = cam[0].numpy()
        rgb = z['rgb'][t].copy(); cam = Detector.guided_cam(cam, x, Wn.fire_roi(rgb), pred_cls=1)
        heat = IRON[(cam * 255).astype(np.uint8)]; a = (cam ** 1.5 * 0.6)[..., None]
        ov = (rgb * (1 - a) + heat * a).astype(np.uint8)
        for bx, by, bw, bh in boxes[t]:
            cv2.rectangle(ov, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (0, 255, 255), 1)
        yy, xx = np.unravel_index(cam.argmax(), cam.shape); cv2.drawMarker(ov, (int(xx), int(yy)), (255, 255, 255), cv2.MARKER_CROSS, 8, 1)
        ax[0, j].imshow(rgb); ax[0, j].set_title(v.replace('furg_', '')); ax[1, j].imshow(ov); ax[1, j].set_title(f'Grad-CAM, p(fire)={float(p[0]):.2f}')
        for a_ in ax[:, j]: a_.axis('off')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-CAM.png', bbox_inches='tight'); plt.close(fig)
    # OOD score traces: ours vs rgb-only, with gate
    kinds = {r['id']: r['kind'] for r in csv.DictReader(open('data/ood/ood_manifest.csv'))}
    feats = np.load('data/features.npz'); eps = json.load(open('report_assets/tables/gate_eps.json'))['gate_eps']
    clips = ['ood_static_shake_20', 'ood_poster_11', 'ood_screen_replay_00']
    preds = {k: np.load(f'data/preds/{k}.npz') for k in ['CNN_rgbdv_sn', 'CNN_rgb', 'CNN_rgbdv'] if os.path.exists(f'data/preds/{k}.npz')}
    fig, ax = plt.subplots(2, 3, figsize=(9, 3.6), gridspec_kw=dict(height_ratios=[1.2, 1]))
    for j, c in enumerate(clips):
        ax[0, j].imshow(np.load(f'data/ood/{c}.npz')['rgb'][60]); ax[0, j].set_title(kinds[c].replace('_', ' ')); ax[0, j].axis('off')
        t = feats[f'{c}__t'] / 10.0
        for k, col in [('CNN_rgb', 'C0'), ('CNN_rgbdv', 'C1'), ('CNN_rgbdv_sn', 'C3')]:
            if k in preds: ax[1, j].plot(t, preds[k][c], col, lw=1, label=k.replace('CNN_', ''))
        g = feats[f'{c}__X'][:, 13] >= eps
        ax[1, j].fill_between(t, 0, 1, where=~g, color='#6b5ba8', alpha=0.15, lw=0, label='gate closed')
        ax[1, j].set_ylim(0, 1); ax[1, j].set_xlabel('s'); ax[1, j].set_ylabel('p(fire)' if j == 0 else '')
    ax[1, 0].legend(fontsize=6, loc='center right')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-OOD.png', bbox_inches='tight'); plt.close(fig)
    # dataset collage
    ms = list(csv.DictReader(open('data/manifest.csv')))
    sel = [m for m in ms if m['category'] == 'fire'][:6] + [m for m in ms if m['category'] != 'fire'][::4][:6]
    fig, ax = plt.subplots(2, 6, figsize=(10, 2.1))
    for a_, m_ in zip(ax.ravel(), sel):
        z = np.load(f"data/videos/{m_['id']}.npz")['rgb']; a_.imshow(z[len(z) // 2]); a_.set_title(f"{m_['id'][:20]} ({m_['split']})", fontsize=5.5); a_.axis('off')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-DATA.png', bbox_inches='tight'); plt.close(fig)
    print('figures written')


if __name__ == '__main__':
    main(*sys.argv[1:])
