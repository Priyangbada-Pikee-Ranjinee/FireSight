"""Collect all tables into paper/results.json and build T-ABLATION.csv (no hand-copied numbers)."""
import csv, json, os


def rd(fn):
    p = f'report_assets/tables/{fn}'
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def main():
    main_t, ood = rd('T-MAIN.csv'), rd('T-OOD.csv')
    oodd = {}
    for r in ood: oodd.setdefault(r['method'], {})[r['kind']] = float(r['clip_alarm_rate'])
    variants = [('CNN_rgb', 'RGB only'), ('CNN_rgbd', 'RGB + Δ1,Δ2,Δ4'), ('CNN_dv', 'Δ + V only (no RGB)'),
                ('CNN_rgbdv', 'RGB + Δ + V'), ('CNN_rgbdv_nogmc', 'RGB + Δ + V, no GMC'), ('CNN_rgbdv_scratch', 'RGB + Δ + V, no ImageNet'),
                ('CNN_rgb_sn', 'RGB only + static negatives'), ('CNN_rgbdv_sn', 'RGB + Δ + V + static negatives (ours)')]
    abl = []
    for key, lab in variants:
        r = next((x for x in main_t if x['method'] == key), None)
        if not r: continue
        o = oodd.get(key, {}); og = oodd.get(key + ' +gate', {})
        abl.append(dict(variant=lab, key=key, auc=r['auc'], ap=r['ap'], f1=r['f1'], delay_s=r['delay_s'], fa_events=r['fa_events'],
                        static_print=o.get('static_print'), static_shake=o.get('static_shake'), poster=o.get('poster'),
                        screen_replay=o.get('screen_replay'),
                        poster_gated=og.get('poster'), shake_gated=og.get('static_shake')))
    if abl:
        with open('report_assets/tables/T-ABLATION.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(abl[0])); w.writeheader(); w.writerows(abl)
    res = dict(main=main_t, ood=ood, ood_auroc=rd('T-OOD-AUROC.csv'), ablation=abl, loc=rd('T-LOC.csv'), cv=rd('T-CV.csv'), cv_folds=rd('T-CV-folds.csv'),
               eff=rd('T-EFF.csv'), gate=rd('T-GATE.csv'), classical=rd('T-CLASSICAL.csv'), importance=rd('T-FEATURE-IMPORTANCE.csv'),
               deploy=json.load(open('ckpts/deploy_config.json')) if os.path.exists('ckpts/deploy_config.json') else {},
               manifest=list(csv.DictReader(open('data/manifest.csv'))))
    os.makedirs('paper', exist_ok=True); json.dump(res, open('paper/results.json', 'w'), indent=1)
    for a in abl: print(a)


if __name__ == '__main__':
    main()
