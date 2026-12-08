# SeqKF: Sequential Kalman Assimilation for Seafloor Topography

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
<!-- Replace zenodo.XXXXXXX with your concept DOI after archiving (see below). -->

Reproducibility package for the manuscript *"Sequential Kalman Assimilation of
Shipborne Soundings with a Gravity-Based Physical Prior for Seafloor Topography
Construction and Flow-Dependent Uncertainty"*.

This is a **self-contained** project: the method and all experiments run without
the (large) `Ocean2` package. The small per-region data extracts needed to
reproduce the paper are bundled in `data/`.

## Method in one paragraph

SeqKF treats the lateral variation of seafloor topography as a pseudo-time
series and embeds it in a Kalman filter. A Gravity-Geologic Method (GGM)
solution built from SWOT free-air gravity supplies a physically consistent,
spatially uniform prior; the gravity anomaly additionally enters the state
equation as a residual covariate; shipborne soundings trigger a **zero-mean
Laplace** robust measurement update (a soft-clipped MAP correction) wherever
available. Bidirectional filtering with inverse-variance fusion yields the
bathymetry and a flow-dependent, terrain-aware uncertainty.

## Repository layout

```
seqkf_bathymetry/
├── seqkf/                 # standalone method (numpy / numba / scipy only)
│   ├── model.py           # SeqKFModel, SeqKFPlus (base / trend / adaptive / laplace)
│   ├── ggm.py             # GGM physical prior (extracted from Ocean2)
│   └── utils.py           # distance, blocking, cleaning, TRI, PSD, metrics, ...
├── data/                  # bundled per-region extracts (mariana / philippine / scs .npz)
├── experiments/
│   ├── common.py          # data loader
│   ├── run_accuracy.py    # accuracy table + significance (SeqKF vs GGM)
│   ├── run_ablation.py    # gravity-covariate gain + Laplace-vs-Gaussian ablation
│   └── run_analysis.py    # uncertainty calibration, PSD, roughness, terrain, assimilation
├── prepare_data.py        # provenance: re-extract data from Ocean2 (optional)
├── run_all.py             # run everything (use --quick for a smoke test)
├── requirements.txt
└── LICENSE
```

## Installation

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9+ recommended. No GPU / PyTorch required for the core results.

## Reproduce the paper

```bash
python run_all.py            # full reproduction (3 regions x 5 seeds; ~20-40 min)
python run_all.py --quick    # smoke test (Mariana, 1 seed; a few minutes)
```

Outputs are written to `results/*.json` and `figures/*.pdf`. Individual steps:

```bash
python experiments/run_accuracy.py     # RMSE/MAE/Bias/R^2 + Wilcoxon / paired t-test
python experiments/run_ablation.py     # gravity gain by terrain; Laplace vs Gaussian
python experiments/run_analysis.py     # coverage, PSD, roughness, transect, assimilation
```

### Expected headline results (independent shared-cruise test, 5 seeds)

| Region | SeqKF (Laplace) RMSE | GGM RMSE |
| --- | --- | --- |
| Mariana (rugged) | ~133 m | ~145 m |
| Philippine (seamount) | ~149 m | ~161 m |
| SCS (sediment) | ~81 m | ~91 m |

SeqKF is lowest in every region (paired t-test p < 0.01). The gravity-covariate
gain is ~33% (Mariana) and ~39% (Philippine) but ~0% in the sediment-covered SCS
margin; the Laplace error model improves on a hard-gated Gaussian by ~6.8 / 4.8 /
0.6 m respectively.

## Data

`data/{mariana,philippine,scs}.npz` contain, per 3°×3° region on a 720×720 grid:
SWOT gravity components (`faa`, `vgg`, `east`, `north`), cleaned shipborne control
(`ship`), held-out independent shared-cruise test soundings (`test`), GEBCO
(`gebco`), and source masks. The test soundings are **not** used in fitting and
are **not** present in the control set or any compiled product.

To regenerate the extracts from the original sources (requires the full `Ocean2`
package and its raw data: SWOT gravity from SIO, NOAA NCEI multibeam, GEBCO, and
the shared-cruise archive):

```bash
python prepare_data.py --ocean2 /path/to/OceanSimple
```

## Notes for reviewers

- The core method (`seqkf/`) has **no Ocean2 dependency**; GGM and the spatial
  utilities were extracted into standalone modules.
- Neural-network baselines (PDNN, Sandwell DNN) reported in the paper require
  PyTorch and the four gravity components (bundled); they are omitted from this
  lightweight package to keep verification fast and dependency-free.
- Random seeds control the spatial-block fitting/validation split; the held-out
  test set is fixed.

## Archiving on Zenodo (get a citable DOI)

1. Sign in at https://zenodo.org with your GitHub account.
2. Go to https://zenodo.org/account/settings/github/ and enable the
   `WChao1988/seqkf-bathymetry` repository.
3. Create a GitHub **Release** (e.g. `v1.0.0`) on the repository's Releases page.
   Zenodo automatically archives the release and mints a DOI.
4. Copy the **concept DOI** (the one that always resolves to the latest version)
   and replace `zenodo.XXXXXXX` in the badge above and in `CITATION.cff`.

## Citation

If you use this code, please cite the manuscript and the underlying Laplace
uncertainty framework:

> Wang, C., Zhan, J., Hua, L., Deng, Z., Liu, X. (2026). Heteroscedastic
> uncertainty quantification for GGM-inverted bathymetry: A zero-mean Laplace
> distribution framework. *Computational Geosciences*, 30(5), 98.
> https://doi.org/10.1007/s10596-026-10498-3

## License

MIT (see `LICENSE`).