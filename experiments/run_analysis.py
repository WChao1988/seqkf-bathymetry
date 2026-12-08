"""Reproduce analysis figures: uncertainty calibration, PSD, roughness, terrain, progressive assimilation.

Usage: python run_analysis.py [--regions mariana philippine scs]
Outputs figures into figures/ and results/analysis.json.
"""
import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_region, REGIONS, L_VALS, R_VALS, ROOT  # noqa: E402
from seqkf import SeqKFPlus, build_ggm_prior, utils  # noqa: E402

FIG = os.path.join(ROOT, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams['font.family'] = 'DejaVu Sans'


def calibrate_2d(model, ggm, val, gebco):
    tri = utils.tri(gebco, kernel_size=3)
    rough = np.digitize(tri, [10, 50])
    bins = np.arange(1000, 7001, 750)
    mv = val != 0
    res = ggm[mv] - val[mv]
    iv = np.digitize(-val[mv], bins); rv = rough[mv]
    g2 = np.mean(res ** 2)
    d2 = {b: (np.mean(res[iv == b] ** 2) if (iv == b).sum() >= 20 else g2) for b in range(1, len(bins))}
    c2 = {}
    for b in range(1, len(bins)):
        for rc in range(3):
            sel = (iv == b) & (rv == rc)
            c2[(b, rc)] = np.mean(res[sel] ** 2) if sel.sum() >= 20 else d2[b]
    idx = np.digitize(-model.prediction, bins)
    p2 = np.full(model.prediction.shape, g2)
    for b in range(1, len(bins)):
        for rc in range(3):
            p2[(idx == b) & (rough == rc)] = c2[(b, rc)]
    return np.sqrt(model.variance + p2), bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regions', nargs='+', default=list(REGIONS))
    args = ap.parse_args()
    analysis = {}
    preds = {}
    for name in args.regions:
        d = load_region(name)
        ga, ship, te, gebco = d['faa'], d['ship'], d['test'], d['gebco']
        lrkm, lckm = d['lrkm'], d['lckm']
        lu, ld, ll, lr = d['bounds']
        fit, val = utils.split_ship_by_blocks(ship, block_size=30, validation_size=0.2, random_state=10)
        b_ggm, _ = build_ggm_prior(ga, fit, val)
        sk = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode='laplace')
        sk.fit(ga, b_ggm, fit, val, lrkm, lckm)
        model = sk.seqkf_model
        pred = model.predict_matrix()
        preds[name] = dict(pred=pred, ggm=b_ggm, gebco=gebco, te=te, d=d)
        # 粗糙度分层
        tri = utils.tri(gebco, kernel_size=3)
        m = te != 0
        rough = {}
        for cn, cm in {'Flat': tri < 10, 'Moderate': (tri >= 10) & (tri < 50), 'Very rough': tri >= 50}.items():
            mm = m & cm
            rough[cn] = {'SeqKF': float(np.sqrt(np.mean((pred[mm] - te[mm]) ** 2))),
                         'GGM': float(np.sqrt(np.mean((b_ggm[mm] - te[mm]) ** 2)))}
        analysis[name] = {'roughness': rough}
        print(f"[{name}] roughness done", flush=True)

    # PSD 图
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.5))
    if len(preds) == 1:
        axes = [axes]
    for ax, (name, p) in zip(axes, preds.items()):
        d = p['d']; dx, dy = d['lrkm'] / 720, d['lckm'] / 720
        for grid, lab, c in [(p['gebco'], 'GEBCO (ref)', 'k'), (p['ggm'], 'GGM', '#1f77b4'),
                             (p['pred'], 'SeqKF', '#d62728')]:
            wl, psd = utils.radial_psd(grid, dx, dy)
            ax.loglog(wl, psd, label=lab, color=c)
        ax.set_xlabel('Wavelength (km)'); ax.set_ylabel('PSD (dB)')
        ax.set_title(name); ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_psd.pdf'), bbox_inches='tight'); plt.close(fig)

    # Mariana 地形 + 不确定性 + 实时
    if 'mariana' in preds:
        p = preds['mariana']; d = p['d']
        lu, ld, ll, lr = d['bounds']; ship, te, gebco = d['ship'], p['te'], p['gebco']
        pred = p['pred']
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(pred, cmap=plt.get_cmap('terrain'), vert_exag=0.02, blend_mode='soft')
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(rgb, extent=[ll, lr, ld, lu], origin='upper')
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); ax.set_title('SeqKF bathymetry (Mariana)')
        fig.savefig(os.path.join(FIG, 'fig_terrain.pdf'), bbox_inches='tight'); plt.close(fig)

        fit, val = utils.split_ship_by_blocks(ship, block_size=30, validation_size=0.2, random_state=10)
        sk = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode='laplace')
        sk.fit(d['faa'], p['ggm'], fit, val, d['lrkm'], d['lckm'])
        model = sk.seqkf_model
        model.predict_matrix()
        unc_cal, bins = calibrate_2d(model, p['ggm'], val, gebco)
        m = te != 0
        cov = utils.coverage(pred, unc_cal, te)
        analysis['mariana']['coverage'] = cov
        print(f"[mariana] calibration coverage = {cov*100:.1f}%", flush=True)

        lon = np.linspace(ll, lr, 720)
        relief = pred.max(axis=1) - pred.min(axis=1)
        covrow = (ship != 0).mean(axis=1)
        cand = np.where((covrow > 0.1) & (covrow < 0.7))[0]
        row = cand[np.argmax(relief[cand])]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        ax = axes[0]; band = 1.96 * unc_cal[row]
        ax.fill_between(lon, pred[row] - band, pred[row] + band, color='#d62728', alpha=0.22, label='95% band')
        ax.plot(lon, pred[row], color='#d62728', lw=1.6, label='SeqKF')
        sm = ship[row] != 0
        ax.scatter(lon[sm], ship[row][sm], s=14, color='#1f77b4', zorder=5, label='control')
        tm = te[row] != 0
        ax.scatter(lon[tm], te[row][tm], s=14, facecolors='none', edgecolors='#2ca02c', zorder=5, label='test')
        ax.set_xlabel('Longitude'); ax.set_ylabel('Depth (m)'); ax.set_title('(a) Transect')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = axes[1]
        depth = -te[m]; u = unc_cal[m]; err = pred[m] - te[m]; idx = np.digitize(depth, bins)
        cs, mu, me, su = [], [], [], []
        for b in range(1, len(bins)):
            sel = idx == b
            if sel.sum() < 20:
                continue
            cs.append((bins[b-1]+bins[b])/2); mu.append(u[sel].mean())
            su.append(u[sel].std()/np.sqrt(sel.sum())); me.append(np.sqrt(np.mean(err[sel]**2)))
        ax.errorbar(cs, mu, yerr=su, fmt='o-', color='#2ca02c', capsize=3, label='calibrated 1-sigma')
        ax.plot(cs, me, 's--', color='#d62728', label='RMSE')
        ax.set_xlabel('Water depth (m)'); ax.set_ylabel('m'); ax.set_title('(b) Uncertainty vs depth')
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_uncertainty.pdf'), bbox_inches='tight'); plt.close(fig)

        # 实时同化
        fracs = [0.1, 0.3, 0.5, 0.75, 1.0]
        curve = {'frac': [], 'seqkf': [], 'ggm': [], 'sigma': []}
        for frac in fracs:
            sub = ship if frac >= 1.0 else utils.uneven_sample(ship, frac=frac, block_size=25, seed=10)
            f2, v2 = utils.split_ship_by_blocks(sub, block_size=30, validation_size=0.2, random_state=10)
            bg, _ = build_ggm_prior(d['faa'], f2, v2)
            s2 = SeqKFPlus(correlation_length_values=L_VALS, obs_noise_values=R_VALS, mode='laplace')
            s2.fit(d['faa'], bg, f2, v2, d['lrkm'], d['lckm'])
            md = s2.seqkf_model; pr = md.predict_matrix()
            uc, _ = calibrate_2d(md, bg, v2, gebco)
            curve['frac'].append(frac)
            curve['seqkf'].append(utils.metrics(pr, te)['rmse'])
            curve['ggm'].append(utils.metrics(bg, te)['rmse'])
            curve['sigma'].append(float(uc[m].mean()))
            print(f"[mariana] realtime frac={frac}: {curve['seqkf'][-1]:.1f}", flush=True)
        analysis['mariana']['realtime'] = curve
        x = np.array(curve['frac']) * 100
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].plot(x, curve['seqkf'], 'o-', color='#d62728', label='SeqKF')
        axes[0].plot(x, curve['ggm'], 's--', color='#1f77b4', label='GGM')
        axes[0].set_xlabel('Soundings assimilated (%)'); axes[0].set_ylabel('RMSE (m)')
        axes[0].set_title('(a) Error vs coverage'); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(x, curve['sigma'], 'o-', color='#2ca02c')
        axes[1].set_xlabel('Soundings assimilated (%)'); axes[1].set_ylabel('Mean 1-sigma (m)')
        axes[1].set_title('(b) Uncertainty shrinks'); axes[1].grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_realtime.pdf'), bbox_inches='tight'); plt.close(fig)

    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    json.dump(analysis, open(os.path.join(ROOT, 'results', 'analysis.json'), 'w'), indent=2)
    print("analysis figures + results saved", flush=True)


if __name__ == '__main__':
    main()