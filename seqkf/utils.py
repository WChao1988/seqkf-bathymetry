"""Standalone utilities extracted from Ocean2.utils.earthspace (no Ocean2/torch dependency)."""
import math
import numpy as np
from scipy import fft
from scipy.ndimage import convolve
from sklearn.model_selection import train_test_split


def geocentric_radius(lat_deg):
    a = 6378137.0
    f = 1.0 / 298.257223563
    b = a * (1 - f)
    phi = math.radians(lat_deg)
    c, s = math.cos(phi), math.sin(phi)
    num = math.sqrt((a * a * c) ** 2 + (b * b * s) ** 2)
    den = math.sqrt((a * c) ** 2 + (b * s) ** 2)
    return num / den * 1e-3


def points_distance(p1, p2):
    lat1, lon1 = p1
    lat2, lon2 = p2
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return c * geocentric_radius((lat1 + lat2) / 2)


def split_ship_by_blocks(ship_grid, block_size=12, validation_size=0.2, random_state=42):
    nrow_b, ncol_b = ship_grid.shape[0] // block_size, ship_grid.shape[1] // block_size
    train_idx, test_idx = train_test_split(np.arange(nrow_b * ncol_b),
                                           test_size=validation_size, random_state=random_state)
    mask_test = np.zeros_like(ship_grid, dtype=bool)
    for t in test_idx:
        ri, ci = t // ncol_b, t % ncol_b
        mask_test[ri * block_size:ri * block_size + block_size,
                  ci * block_size:ci * block_size + block_size] = True
    mask_ship = ship_grid != 0
    mask_test = mask_ship & mask_test
    mask_train = mask_ship & ~mask_test
    ship_train, ship_test = ship_grid.copy(), ship_grid.copy()
    ship_train[~mask_train] = 0.0
    ship_test[~mask_test] = 0.0
    return ship_train, ship_test


def ship_clean_by_gebco(ship_grid, gebco, confidence=5):
    mask = ship_grid != 0
    residual = ship_grid[mask] - gebco[mask]
    dev = confidence * np.sqrt(np.mean(residual ** 2))
    outlier = np.abs(residual) > dev
    well = mask.copy()
    well[well] = ~outlier
    out = ship_grid.copy()
    out[~well] = 0
    return out


def tri(topography, kernel_size=3):
    """Terrain Ruggedness Index (Riley et al. 1999), numpy/scipy version."""
    g = np.asarray(topography, dtype=float)
    k = np.ones((kernel_size, kernel_size))
    s1 = convolve(g, k, mode='reflect')
    s2 = convolve(g * g, k, mode='reflect')
    val = s2 - 2 * g * s1 + kernel_size ** 2 * g * g
    return np.sqrt(np.clip(val, 0, None))


def radial_psd(data, dx, dy):
    nx, ny = data.shape
    f = fft.fftshift(fft.fft2(data))
    psd = np.abs(f) ** 2 / (nx * ny)
    kx = fft.fftshift(fft.fftfreq(nx, dx))
    ky = fft.fftshift(fft.fftfreq(ny, dy))
    kxx, kyy = np.meshgrid(kx, ky, indexing='ij')
    k_mag = np.sqrt(kxx ** 2 + kyy ** 2)
    k_max = np.max(k_mag)
    k_min = 1 / (max(nx * dx, ny * dy))
    bins = np.logspace(np.log10(k_min), np.log10(k_max), 200)
    centers = (bins[:-1] + bins[1:]) / 2
    rp = np.zeros(len(centers)); cnt = np.zeros(len(centers))
    for i in range(len(bins) - 1):
        m = (k_mag >= bins[i]) & (k_mag < bins[i + 1])
        cnt[i] = m.sum()
        rp[i] = psd[m].mean() if cnt[i] > 0 else np.nan
    wl = 1 / centers
    valid = (cnt > 0) & (rp > 0)
    return wl[valid], 10 * np.log10(rp[valid])


def _allocate_counts(weights, avail, n_target, rng):
    counts = np.zeros_like(avail)
    remaining = int(n_target)
    active = (avail > 0) & (weights > 0)
    while remaining > 0 and active.any():
        w = np.where(active, weights, 0.0)
        draw = rng.multinomial(remaining, w / w.sum())
        add = np.minimum(draw, avail - counts)
        counts += add
        remaining -= int(add.sum())
        active = active & (avail - counts > 0)
    return counts


def uneven_sample(ship_grid, alpha=1, frac=0.5, block_size=60, seed=42):
    rng = np.random.default_rng(seed)
    shape = ship_grid.shape
    grid = shape[0] // block_size
    rows_id = np.arange(shape[0]) // (shape[0] // grid)
    cols_id = np.arange(shape[1]) // (shape[1] // grid)
    bid = rows_id[:, None] * grid + cols_id[None, :]
    rows, cols = np.nonzero(ship_grid)
    bin_flat = bid[rows, cols]
    n_target = int(bin_flat.shape[0] * frac)
    n_b = np.bincount(bin_flat, minlength=grid * grid)
    weights = np.where(n_b > 0, n_b ** alpha, 0.0)
    counts = _allocate_counts(weights, n_b, n_target, rng)
    r_all, c_all, take = [], [], []
    for b in np.nonzero(counts)[0]:
        ib = bin_flat == b
        r_all.append(rows[ib]); c_all.append(cols[ib]); take.append(int(counts[b]))
    parts = [rng.choice(len(r), size=k, replace=False) for r, k in zip(r_all, take)]
    r = np.concatenate([a[s] for a, s in zip(r_all, parts)])
    c = np.concatenate([a[s] for a, s in zip(c_all, parts)])
    out = np.zeros_like(ship_grid)
    out[r, c] = ship_grid[r, c]
    return out


def metrics(pred, te):
    m = te != 0
    e = pred[m] - te[m]; t = te[m]
    return {'rmse': float(np.sqrt(np.mean(e ** 2))), 'mae': float(np.mean(np.abs(e))),
            'bias': float(np.mean(e)), 'r2': float(1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2))}


def coverage(pred, unc, te, z=1.96):
    m = te != 0
    return float(np.mean(np.abs(pred[m] - te[m]) <= z * unc[m]))


def sandwell_longwave_sparse(grid, longrkm, longckm, constant_long=30):
    """Ship-only longwave background (Sandwell-style spectral lowpass), standalone."""
    from scipy.ndimage import gaussian_filter
    valid = grid != 0
    weights = valid.astype(float)
    values = np.where(valid, grid, 0.0)
    sigma = 3
    sv = gaussian_filter(values, sigma=sigma, mode='constant', truncate=4, cval=0.0)
    sw = gaussian_filter(weights, sigma=sigma, mode='constant', truncate=4, cval=0.0)
    filled = np.zeros_like(grid)
    ok = sw != 0
    filled[ok] = sv[ok] / sw[ok]
    while np.any(~ok):
        sigma *= 2
        sv = gaussian_filter(values, sigma=sigma, mode='constant', truncate=4, cval=0.0)
        sw = gaussian_filter(weights, sigma=sigma, mode='constant', truncate=4, cval=0.0)
        ok2 = sw != 0
        fill = ok2 & ~ok
        filled[fill] = sv[fill] / sw[fill]
        ok = filled != 0
    nrow, ncol = grid.shape
    spec = fft.fft2(filled)
    freq = np.zeros_like(grid)
    for i in range(nrow):
        for j in range(ncol):
            ii = i if i <= nrow / 2 else i - nrow
            jj = j if j <= ncol / 2 else j - ncol
            freq[i, j] = np.sqrt((ii / longrkm) ** 2 + (jj / longckm) ** 2)
    lowpass = np.exp(-2 * (np.pi * freq * constant_long) ** 2)
    return fft.ifft2(lowpass * spec).real