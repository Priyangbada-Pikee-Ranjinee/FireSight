"""Figures and tables for the 3-class image pipeline."""
import csv, json, os, sys
import cv2, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fsd import img_features as F, dip_ops as D
from fsd.model import FireNetT
from fsd.pipeline import Detector, FIRE_HEAT, SMOKE_HEAT, _CAM_ALPHA
from scripts.image_cnn import to_tensor
FIG, TAB = 'report_assets/figures', 'report_assets/tables'
plt.rcParams.update({'font.size': 8, 'figure.dpi': 160}); CN = ['normal', 'fire', 'smoke']


def main():
    te = np.load('data/images/test.npz'); y = te['y']
    # ---- per-class table + confusion matrices
    rows = []; fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
    for j, (name, key) in enumerate([('SVM on DIP features', 'SVM_RBF'), ('CNN (MobileNetV3-Small)', 'CNN'), ('Fusion CNN + SVM', 'Fusion')]):
        P = np.load(f'data/preds_img/{key}_test.npy'); pred = P.argmax(1)
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
        for c in range(3): rows.append(dict(method=name, cls=CN[c], precision=round(p[c], 3), recall=round(r[c], 3), f1=round(f[c], 3), support=int(s[c])))
        rows.append(dict(method=name, cls='macro avg', precision=round(p.mean(), 3), recall=round(r.mean(), 3), f1=round(f.mean(), 3), support=int(s.sum())))
        cm = confusion_matrix(y, pred, labels=[0, 1, 2]); ax[j].imshow(cm, cmap='Blues')
        for a in range(3):
            for b in range(3): ax[j].text(b, a, cm[a, b], ha='center', va='center', color='white' if cm[a, b] > cm.max() / 2 else 'black')
        ax[j].set_xticks(range(3), CN); ax[j].set_yticks(range(3), CN); ax[j].set_xlabel('predicted'); ax[j].set_ylabel('true' if j == 0 else '')
        ax[j].set_title(f'{name}\nacc {accuracy_score(y, pred):.3f}, macro-F1 {f1_score(y, pred, average="macro"):.3f}')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-IMG-CM.png', bbox_inches='tight'); plt.close(fig)
    with open(f'{TAB}/T-IMG-PERCLASS.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # ---- stage gallery: one image per class
    picks = [int(np.where(y == c)[0][k]) for c, k in [(0, 3), (1, 5), (2, 7)]]
    fig, ax = plt.subplots(3, 7, figsize=(12, 4.6))
    for r_, i in enumerate(picks):
        st = F.stage_images(te['x256'][i][:te['hw'][i][0], :te['hw'][i][1]])
        for c_, (k, im) in enumerate(st.items()):
            ax[r_, c_].imshow(im, cmap='gray' if im.ndim == 2 else None); ax[r_, c_].axis('off')
            if r_ == 0: ax[r_, c_].set_title(k, fontsize=7)
        ax[r_, 0].text(-10, im.shape[0] / 2, CN[y[i]], rotation=90, va='center', ha='right', fontsize=9, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-IMG-STAGES.png', bbox_inches='tight'); plt.close(fig)
    # ---- Grad-CAM per class
    ck = torch.load('ckpts/img_cnn.pt'); m = FireNetT(ck['channels'], n_classes=3, pretrained=False); m.load_state_dict(ck['state'])
    picks2 = [int(np.where(y == c)[0][k]) for c in [1, 2] for k in (1, 11, 21)]
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.2))
    for j, i in enumerate(picks2):
        x = te['x224'][i]; c = int(y[i]); cam, p = m.gradcam(to_tensor(x[None]), cls=c); cam = cam[0].numpy()
        if c == 1:
            region = D.morph_clean(D.fire_color_mask(x) | D.fire_color_mask_hsv(x) | D.fire_color_mask_rgb(x, 150), 3, 1, 2)
            heat = FIRE_HEAT[(cam * 255).astype(np.uint8)]
        else:
            region = D.morph_clean(F.smoke_mask(x), 3, 1, 2)
            heat = SMOKE_HEAT[(cam * 255).astype(np.uint8)]
        cam = cam * (region / (region.max() + 1e-6)); cam = cam / (cam.max() + 1e-8)
        a = (cam ** 1.1 * _CAM_ALPHA)[..., None]
        ov = (x * (1 - a) + heat * a).astype(np.uint8)
        ax[0, j].imshow(x); ax[0, j].set_title(f'true: {CN[c]}', fontsize=7); ax[1, j].imshow(ov); ax[1, j].set_title(f'Grad-CAM for {CN[c]}, p={float(p[0]):.2f}', fontsize=7)
        ax[0, j].axis('off'); ax[1, j].axis('off')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-IMG-CAM.png', bbox_inches='tight'); plt.close(fig)
    # ---- error analysis: fusion mistakes
    Pf = np.load('data/preds_img/Fusion_test.npy'); wrong = np.where(Pf.argmax(1) != y)[0][:8]
    if len(wrong):
        fig, ax = plt.subplots(1, len(wrong), figsize=(1.6 * len(wrong), 1.9))
        for a_, i in zip(np.atleast_1d(ax), wrong):
            a_.imshow(te['x224'][i]); a_.axis('off'); a_.set_title(f'true {CN[y[i]]}\npred {CN[Pf[i].argmax()]}', fontsize=6.5)
        fig.tight_layout(); fig.savefig(f'{FIG}/F-IMG-ERRORS.png', bbox_inches='tight'); plt.close(fig)
    # ---- feature importance + preprocessing ablation
    imp = list(csv.DictReader(open(f'{TAB}/T-IMG-FEATURE-IMPORTANCE.csv')))[:15]
    cl = list(csv.DictReader(open(f'{TAB}/T-IMG-CLASSICAL.csv')))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].barh([r['feature'] for r in imp][::-1], [float(r['importance']) for r in imp][::-1], color='#7a1f6c'); ax[0].set_title('Random-forest importance, top 15 DIP features')
    ms = ['MinDistance', 'Bayes_Gaussian', 'kNN_k5', 'SVM_RBF', 'RandomForest', 'MLP_NN']; xx = np.arange(len(ms))
    for k, (pp, col) in enumerate([('none', '#9aa5b1'), ('CLAHE+median', '#d84a2b')]):
        ax[1].bar(xx + (k - 0.5) * 0.38, [float(next(r for r in cl if r['method'] == mm and r['preprocessing'] == pp)['test_acc']) for mm in ms], 0.38, color=col, label=f'preprocessing: {pp}')
    ax[1].set_xticks(xx, ['Min-dist', 'Bayes', 'k-NN', 'SVM', 'RF', 'MLP']); ax[1].set_ylim(0.5, 0.9); ax[1].set_ylabel('test accuracy'); ax[1].legend(fontsize=6); ax[1].set_title('Effect of CLAHE + median preprocessing')
    fig.tight_layout(); fig.savefig(f'{FIG}/F-IMG-FEAT-ABL.png', bbox_inches='tight'); plt.close(fig)
    # ---- segmentation quality vs Furg ground-truth boxes (test fire videos)
    ms_ = list(csv.DictReader(open('data/manifest.csv'))); res = []
    for v in [r['id'] for r in ms_ if r['split'] == 'test' and r['category'] == 'fire']:
        z = np.load(f'data/videos/{v}.npz'); boxes = json.loads(str(z['boxes']))
        for t in range(0, len(boxes), 10):
            if not boxes[t]: continue
            pre = F.preprocess(z['rgb'][t]); fire, _ = F.masks(pre)
            gt = np.zeros(fire.shape, bool)
            for bx, by, bw, bh in boxes[t]: gt[int(by):int(by + bh) + 1, int(bx):int(bx + bw) + 1] = True
            pm = fire > 0
            res.append(dict(precision=(pm & gt).sum() / max(pm.sum(), 1), hit=float((pm & gt).any()), box_cover=(pm & gt).sum() / gt.sum()))
    seg = dict(frames=len(res), mask_pixels_inside_gt_box=round(float(np.mean([r['precision'] for r in res])), 3),
               frames_with_mask_hit=round(float(np.mean([r['hit'] for r in res])), 3), gt_box_fraction_covered=round(float(np.mean([r['box_cover'] for r in res])), 3))
    json.dump(seg, open(f'{TAB}/T-SEG.json', 'w'), indent=1); print('segmentation vs GT boxes', seg)
    print('done')


if __name__ == '__main__':
    main()
