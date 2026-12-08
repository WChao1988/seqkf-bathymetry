"""Extract compact per-region data from Ocean2 into data/*.npz (provenance script).

Reviewers do NOT need to run this: the extracted .npz files are bundled in data/.
This script documents how the data were obtained and requires the full Ocean2
package plus its raw data sources (SWOT gravity, NOAA multibeam, GEBCO, ShipShare).

Usage:  python prepare_data.py --ocean2 /path/to/OceanSimple
"""
import os
import sys
import argparse
import numpy as np

REGIONS = {'mariana': (12, 9, 141, 144),
           'philippine': (19, 16, 129, 132),
           'scs': (22, 19, 118, 121)}
TS = (720, 720)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ocean2', default='D:/OceanSimple', help='path containing the Ocean2 package')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'data'))
    args = ap.parse_args()
    sys.path.insert(0, args.ocean2)
    from Ocean2.dataserver import Gravity, Products, NoaaMulti, ShipGebco, ShipShare
    from Ocean2.utils import es
    os.makedirs(args.out, exist_ok=True)

    for name, (lu, ld, ll, lr) in REGIONS.items():
        faa = Gravity(lu, ld, ll, lr).format_gravity(TS, gravity='faa')
        vgg = Gravity(lu, ld, ll, lr).format_gravity(TS, gravity='vgg')
        east = Gravity(lu, ld, ll, lr).format_gravity(TS, gravity='east')
        north = Gravity(lu, ld, ll, lr).format_gravity(TS, gravity='north')
        multi = NoaaMulti(lu, ld, ll, lr, step=1 / 240).fetch()
        if multi.shape != TS:
            multi = es.grid2grid(multi, TS)
        direct = ShipGebco(lu, ld, ll, lr).ship_grid(TS, dtype='direct')
        gebco = Products(product='gebco').format_bathymetry(lu, ld, ll, lr, TS)
        ship0 = np.where(multi != 0, multi, direct)
        ship = es.ship_clean_by_gebco(ship0, gebco, confidence=5)
        share = -ShipShare(lu, ld, ll, lr).ship_grid(TS).astype(np.float64)
        test = np.where((multi != 0) | (direct != 0), 0.0, share)
        np.savez_compressed(
            os.path.join(args.out, f'{name}.npz'),
            faa=faa.astype(np.float32), vgg=vgg.astype(np.float32),
            east=east.astype(np.float32), north=north.astype(np.float32),
            ship=ship.astype(np.float32), test=test.astype(np.float32),
            gebco=gebco.astype(np.float32),
            multi_mask=(multi != 0), direct_mask=(direct != 0),
            bounds=np.array([lu, ld, ll, lr]))
        print(f'{name}: ship={(ship != 0).sum()}, test={(test != 0).sum()} -> {name}.npz')


if __name__ == '__main__':
    main()