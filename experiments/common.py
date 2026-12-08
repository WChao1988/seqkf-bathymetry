"""Shared data loading for the reproduction experiments (no Ocean2 needed)."""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from seqkf import utils  # noqa: E402

DATA = os.path.join(ROOT, 'data')
REGIONS = {'mariana': (12, 9, 141, 144),
           'philippine': (19, 16, 129, 132),
           'scs': (22, 19, 118, 121)}
L_VALS = (2, 5, 10, 20, 40)
R_VALS = (100, 400, 900)


def load_region(name):
    d = np.load(os.path.join(DATA, f'{name}.npz'))
    arr = {k: d[k] for k in d.files}
    lu, ld, ll, lr = arr['bounds']
    lrkm = utils.points_distance((lu, ll), (ld, ll))
    lckm = utils.points_distance(((lu + ld) / 2, ll), ((lu + ld) / 2, lr))
    arr['lrkm'], arr['lckm'] = lrkm, lckm
    arr['dxkm'] = lckm / arr['faa'].shape[1]
    return arr