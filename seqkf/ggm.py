"""Gravity-Geologic Method (GGM) prior, standalone (no Ocean2 dependency).

Extracted from Ocean2.methods.ggm.GGMModel and CloughLongwave so the reviewer
project runs without the full Ocean2 package.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata


class CloughLongwave:
    def __init__(self, sigma):
        self.sigma = sigma
        self.filtered_matrix = None

    def fit(self, origin_matrix):
        self.filtered_matrix = gaussian_filter(origin_matrix, sigma=self.sigma,
                                               mode='constant', truncate=10, cval=0.0)

    def fit_sparse_safety(self, origin_matrix, sparse_value=0.0):
        valid_mask = origin_matrix != sparse_value
        nrow, ncol = origin_matrix.shape
        x = np.arange(nrow); y = np.arange(ncol)
        lon_grid, lat_grid = np.meshgrid(x, y)
        pts = np.column_stack((lon_grid[valid_mask], lat_grid[valid_mask]))
        vals = origin_matrix[valid_mask]
        grid_z = griddata(pts, vals, (lon_grid, lat_grid), method='linear', fill_value=sparse_value)
        weights = (grid_z != 0).astype(float)
        sv = gaussian_filter(grid_z, sigma=self.sigma, mode='constant', truncate=10, cval=0.0)
        sw = gaussian_filter(weights, sigma=self.sigma, mode='constant', truncate=10, cval=0.0)
        valid = sw != 0
        self.filtered_matrix = np.zeros_like(grid_z)
        self.filtered_matrix[valid] = sv[valid] / sw[valid]
        sigma = self.sigma
        invalid = ~valid
        while np.any(invalid):
            sigma = 2 * sigma
            w = (~invalid).astype(float)
            sv = gaussian_filter(self.filtered_matrix, sigma=sigma, mode='constant', truncate=10, cval=0.0)
            sw = gaussian_filter(w, sigma=sigma, mode='constant', truncate=10, cval=0.0)
            valid = sw != 0
            fill = valid & invalid
            self.filtered_matrix[fill] = sv[fill] / sw[fill]
            invalid = ~valid

    def predict(self, target_mask):
        return self.filtered_matrix[target_mask]

    def predict_matrix(self):
        return self.filtered_matrix


class GGMModel:
    def __init__(self, delta_rho, sigma):
        self.delta_rho = delta_rho
        self.sigma = sigma
        self.G = 6.67e-3
        self.ga_long_model = CloughLongwave(sigma)
        self.ga_grid = None
        self.reference_depth = None

    def fit(self, ga_grid, ship_fit, prior_topography=None):
        self.ga_grid = ga_grid
        self.reference_depth = ship_fit.min()
        mask_ship = ship_fit != 0
        if prior_topography is None:
            ga_short = np.zeros_like(ga_grid)
            ga_short[mask_ship] = 2 * np.pi * self.G * self.delta_rho * (ship_fit[mask_ship] - self.reference_depth)
            ga_long = np.zeros_like(ga_grid)
            ga_long[mask_ship] = ga_grid[mask_ship] - ga_short[mask_ship]
            self.ga_long_model.fit_sparse_safety(ga_long)
        else:
            ga_short = 2 * np.pi * self.G * self.delta_rho * (prior_topography - self.reference_depth)
            ga_long = ga_grid - ga_short
            self.ga_long_model.fit(ga_long)

    def predict(self, mask_target):
        ga_long = self.ga_long_model.predict(mask_target)
        ga_short = self.ga_grid[mask_target] - ga_long
        return ga_short / 2 / np.pi / self.delta_rho / self.G + self.reference_depth

    def predict_matrix(self):
        ga_long = self.ga_long_model.predict_matrix()
        ga_short = self.ga_grid - ga_long
        return ga_short / 2 / np.pi / self.delta_rho / self.G + self.reference_depth


def build_ggm_prior(ga_grid, ship_fit, ship_validate,
                    delta_rho_values=np.linspace(0.5, 2.1, 9), sigma=20):
    """Grid-search the Bouguer density contrast (the only searched GGM parameter)."""
    mv = ship_validate != 0
    best = None
    for dr in delta_rho_values:
        m = GGMModel(dr, sigma)
        m.fit(ga_grid, ship_fit)
        r = np.sqrt(np.mean((m.predict_matrix()[mv] - ship_validate[mv]) ** 2))
        if best is None or r < best[0]:
            best = (r, dr)
    model = GGMModel(best[1], sigma)
    model.fit(ga_grid, ship_fit + ship_validate)
    return model.predict_matrix(), {'best_delta_rho': best[1], 'sigma': sigma, 'validate_rmse': best[0]}