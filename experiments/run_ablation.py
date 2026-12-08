"""Reproduce the mechanism ablations: gravity-covariate gain and Laplace-vs-Gaussian error model.

Usage: python run_ablation.py [--regions mariana philippine scs]
"""
import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_region, REGIONS, L_VALS, R_VALS, ROOT  # noqa: E402
from seqkf import SeqKFPlus, SeqKFModel, build_ggm_prior, utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    args = ap.parse_args()
    out = {}
    for name in args.regions:
        d = load_region(name)
        ga, ship, te = d['faa'], d['ship'], d['test']
        lrkm, lckm = d['lrkm'], d['lckm']
        fit, val = utils.split_ship_by_blocks(ship, block_size=30, validation_size=0.2, random_state=10)
        m = te != 0
        # 重力协变量消融：无重力船测长波背景
        ship_long = utils.sandwell_longwave_sparse(ship, lrkm, lckm, constant_long=30)
        sw = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode='base')
        esw = sw.fit(ga, ship_long, fit, val, lrkm, lckm)
        with_g = utils.metrics(sw.predict_matrix(), te)['rmse']
        ng = SeqKFModel(esw['best_correlation_length'], esw['best_obs_noise'], beta_scale=0.0)
        ng.fit(ga, ship_long, ship, lrkm, lckm)
        no_g = utils.metrics(ng.predict_matrix(), te)['rmse']
        # 误差模型消融：GGM 先验上 Laplace vs Gaussian
        b_ggm, _ = build_ggm_prior(ga, fit, val)
        err = {}
        for mode in ['base', 'laplace']:
            sk = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode=mode)
            sk.fit(ga, b_ggm, fit, val, lrkm, lckm)
            err[mode] = utils.metrics(sk.predict_matrix(), te)['rmse']
        out[name] = {'gravity_no': no_g, 'gravity_with': with_g,
                     'gravity_gain_pct': (no_g - with_g) / no_g * 100,
                     'gaussian_rmse': err['base'], 'laplace_rmse': err['laplace']}
        print(f"[{name}] gravity gain={out[name]['gravity_gain_pct']:.1f}% "
              f"({no_g:.1f}->{with_g:.1f}); Laplace {err['laplace']:.1f} vs Gaussian {err['base']:.1f}", flush=True)
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, 'results', 'ablation.json'), 'w'), indent=2)


if __name__ == '__main__':
    main()