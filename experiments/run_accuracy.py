"""Reproduce the accuracy comparison (Table: SeqKF vs GGM) and significance tests.

Usage: python run_accuracy.py [--seeds 10 20 30 40 50] [--regions mariana philippine scs]
"""
import os
import sys
import json
import argparse
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_region, REGIONS, L_VALS, R_VALS, ROOT  # noqa: E402
from seqkf import SeqKFPlus, build_ggm_prior, utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[10, 20, 30, 40, 50])
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    args = ap.parse_args()
    out = {}
    for name in args.regions:
        d = load_region(name)
        ga, ship, te = d['faa'], d['ship'], d['test']
        lrkm, lckm = d['lrkm'], d['lckm']
        acc = {m: [] for m in ['GGM', 'SeqKF_gaussian', 'SeqKF_laplace']}
        el, eg = [], []
        for seed in args.seeds:
            fit, val = utils.split_ship_by_blocks(ship, block_size=30, validation_size=0.2, random_state=seed)
            b_ggm, _ = build_ggm_prior(ga, fit, val)
            acc['GGM'].append(utils.metrics(b_ggm, te))
            preds = {}
            for mode, key in [('base', 'SeqKF_gaussian'), ('laplace', 'SeqKF_laplace')]:
                sk = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode=mode)
                sk.fit(ga, b_ggm, fit, val, lrkm, lckm)
                p = sk.predict_matrix()
                acc[key].append(utils.metrics(p, te)); preds[key] = p
            m = te != 0
            el.append(preds['SeqKF_laplace'][m] - te[m]); eg.append(b_ggm[m] - te[m])
            print(f"[{name}] seed {seed}: GGM={acc['GGM'][-1]['rmse']:.1f} "
                  f"laplace={acc['SeqKF_laplace'][-1]['rmse']:.1f}", flush=True)
        summ = {m: {k: {'mean': float(np.mean([a[k] for a in acc[m]])),
                        'std': float(np.std([a[k] for a in acc[m]]))}
                    for k in ['rmse', 'mae', 'bias', 'r2']} for m in acc}
        el = np.concatenate(el); eg = np.concatenate(eg)
        wil = stats.wilcoxon(el ** 2, eg ** 2)
        rl = np.array([a['rmse'] for a in acc['SeqKF_laplace']]); rg = np.array([a['rmse'] for a in acc['GGM']])
        tt = stats.ttest_rel(rl, rg)
        summ['significance'] = {'wilcoxon_p': float(wil.pvalue), 'paired_t_p': float(tt.pvalue),
                                'laplace_better_frac': float(np.mean(np.abs(el) < np.abs(eg)))}
        out[name] = summ
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'accuracy.json'), 'w'), indent=2)
    print("\n=== RMSE (mean +/- std) ===")
    for name, s in out.items():
        print(f"{name}: GGM {s['GGM']['rmse']['mean']:.1f} | "
              f"SeqKF-laplace {s['SeqKF_laplace']['rmse']['mean']:.1f} "
              f"(paired t p={s['significance']['paired_t_p']:.4f})")


if __name__ == '__main__':
    main()