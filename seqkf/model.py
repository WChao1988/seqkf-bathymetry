import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def _seqkf_pass(z, g, mask, phi, phi_s, dx, beta, q_d, q_s, obs_noise, p_init,
                gate, mode, rls_lambda, p_beta_init, b_min, b_max):
    """
    沿行方向的序贯卡尔曼滤波（列索引视为伪时间）。
    mode: 0=base(ARX1), 1=trend(值+坡度双状态), 2=adaptive(base+RLS在线导纳)
    gate > 0 时启用新息门限稳健更新。
    """
    nrow, ncol = z.shape
    est = np.zeros((nrow, ncol))
    var = np.zeros((nrow, ncol))
    for i in prange(nrow):
        x, s = 0.0, 0.0
        p00, p01, p11 = p_init, 0.0, p_init / (dx * dx)
        b, pb = beta, p_beta_init
        x_prev = 0.0
        for k in range(ncol):
            x_prev = x
            # 预测
            if mode == 1:
                x_new = phi * x + dx * s + b * g[i, k]
                s_new = phi_s * s
                p00n = phi * phi * p00 + 2.0 * phi * dx * p01 + dx * dx * p11 + q_d
                p01n = phi * phi_s * p01 + phi * dx * p11
                p11n = phi_s * phi_s * p11 + q_s
                x, s, p00, p01, p11 = x_new, s_new, p00n, p01n, p11n
            else:
                x = phi * x + b * g[i, k]
                p00 = phi * phi * p00 + q_d
            # 量测更新（仅有船测处）
            if mask[i, k]:
                innov = z[i, k] - x
                if mode == 3:
                    # Laplace 误差先验的 MAP 软截断更新（重尾鲁棒，无需硬门限）
                    b_lap = (obs_noise * 0.5) ** 0.5
                    cap = p00 / b_lap
                    ainnov = abs(innov)
                    if ainnov <= cap:
                        x = z[i, k]
                        p00 = 1.0 / (1.0 / p00 + 1.0 / (b_lap * b_lap))
                    else:
                        x = x + (cap if innov > 0.0 else -cap)
                        frac = cap / ainnov
                        p00 = 1.0 / (1.0 / p00 + frac / (b_lap * b_lap))
                else:
                    S = p00 + obs_noise
                    accept = True
                    if gate > 0.0 and innov * innov > gate * gate * S:
                        accept = False
                    if accept:
                        K = p00 / S
                        x += K * innov
                        p00 -= K * p00
                        if mode == 1:
                            K1 = p01 / S
                            s += K1 * innov
                            p11 -= K1 * p01
                            p01 -= K * p01
                        if mode == 2:
                            # RLS 在线更新导纳 beta，目标为 d_k - phi*d_{k-1}
                            e = z[i, k] - phi * x_prev - b * g[i, k]
                            kg = pb * g[i, k] / (rls_lambda + pb * g[i, k] * g[i, k])
                            b += kg * e
                            if b < b_min:
                                b = b_min
                            if b > b_max:
                                b = b_max
                            pb = (pb - kg * g[i, k] * pb) / rls_lambda
                            if pb > p_beta_init:
                                pb = p_beta_init
            est[i, k] = x
            var[i, k] = p00
    return est, var


class SeqKFModel:
    def __init__(self, correlation_length, obs_noise, mode='base',
                 robust=True, gate=3.0, rls_lambda=0.995, rls_beta_scale=0.01,
                 beta_scale=1.0):
        """
        :param correlation_length: 地形相关长度 L (km)，phi = exp(-dx/L)
        :param obs_noise: 船测噪声方差 R (m^2)
        :param mode: 'base' | 'trend'(拓展一) | 'adaptive'(拓展二)
        :param robust: 是否启用新息门限稳健更新
        :param gate: 新息门限倍数
        :param rls_lambda: 拓展二 RLS 遗忘因子
        :param rls_beta_scale: 拓展二 RLS 初始协方差幅度（相对拟合导纳）
        :param beta_scale: 导纳缩放，0 用于无重力协变量消融
        """
        self.correlation_length = correlation_length
        self.obs_noise = obs_noise
        self.mode = mode
        self.robust = robust
        self.gate = gate
        self.rls_lambda = rls_lambda
        self.rls_beta_scale = rls_beta_scale
        self.beta_scale = beta_scale
        self.prediction = None
        self.variance = None

    def fit(self, ga_grid, b_long, ship_fit, longrkm, longckm):
        """
        :param ga_grid: SWOT 自由空气重力异常 (mGal)
        :param b_long: 长波背景地形 (m)
        :param ship_fit: 船测水深栅格 (m)，0 表示无观测
        :param longrkm: 区域南北向物理长度 (km)
        :param longckm: 区域东西向物理长度 (km)
        """
        self.b_long = b_long
        mask = ship_fit != 0
        residual = ship_fit[mask] - b_long[mask]
        self.mu_d = residual.mean()
        self.mu_g = ga_grid[mask].mean()
        self.g_center = ga_grid - self.mu_g
        self.z = np.zeros_like(ship_fit, dtype=np.float64)
        self.z[mask] = residual - self.mu_d
        self.mask = mask

        nrow, ncol = ship_fit.shape
        self.dx_c, self.dx_r = longckm / ncol, longrkm / nrow
        self.phi_c = np.exp(-self.dx_c / self.correlation_length)
        self.phi_r = np.exp(-self.dx_r / self.correlation_length)
        # 坡度相关长度取 L/4，避免长相关长度下坡度状态漂移发散
        self.length_s = max(self.correlation_length / 4.0, 2.0 * max(self.dx_c, self.dx_r))
        self.phi_s_c = np.exp(-self.dx_c / self.length_s)
        self.phi_s_r = np.exp(-self.dx_r / self.length_s)

        # 用行向相邻船测对回归状态方程 d_k = phi*d_{k-1} + beta*g_k
        pair = mask[:, 1:] & mask[:, :-1]
        y = self.z[:, 1:][pair] - self.phi_c * self.z[:, :-1][pair]
        x = self.g_center[:, 1:][pair]
        denom = np.sum(x * x)
        self.beta = np.sum(x * y) / denom if denom > 0 else 0.0
        self.beta *= self.beta_scale
        self.q_d_c = max(np.mean(np.square(y - self.beta * x)), 1.0)
        self.sigma_d2 = max(np.var(self.z[mask]), 1.0)
        self.q_s_c = self.sigma_d2 / self.correlation_length ** 2 * (1 - self.phi_s_c ** 2)
        self.q_d_r = self.q_d_c * (1 - self.phi_r ** 2) / (1 - self.phi_c ** 2)
        self.q_s_r = self.sigma_d2 / self.correlation_length ** 2 * (1 - self.phi_s_r ** 2)
        self.p_init = self.sigma_d2
        self.p_beta_init = max((self.rls_beta_scale * self.beta) ** 2, 1e-10)
        # 在线导纳限制在拟合值的合理倍数内，防止被粗差拖走
        bounds = sorted((0.25 * self.beta, 4.0 * self.beta))
        self.b_min, self.b_max = bounds

    def _pass(self, z, g, mask, phi, phi_s, dx, q_d, q_s):
        mode = {'base': 0, 'trend': 1, 'adaptive': 2, 'laplace': 3}[self.mode]
        gate = self.gate if self.robust else -1.0
        return _seqkf_pass(np.ascontiguousarray(z), np.ascontiguousarray(g),
                           np.ascontiguousarray(mask), phi, phi_s, dx, self.beta,
                           q_d, q_s, self.obs_noise, self.p_init, gate, mode,
                           self.rls_lambda, self.p_beta_init, self.b_min, self.b_max)

    def predict_matrix(self):
        # 行向（东西）滤波
        est_r, var_r = self._pass(self.z, self.g_center, self.mask,
                                  self.phi_c, self.phi_s_c, self.dx_c, self.q_d_c, self.q_s_c)
        # 列向（南北）滤波
        est_c, var_c = self._pass(self.z.T, self.g_center.T, self.mask.T,
                                  self.phi_r, self.phi_s_r, self.dx_r, self.q_d_r, self.q_s_r)
        est_c, var_c = est_c.T, var_c.T
        var_r = np.maximum(var_r, 1e-6)
        var_c = np.maximum(var_c, 1e-6)
        # 逆方差加权融合，抑制单向条带
        w_r, w_c = 1.0 / var_r, 1.0 / var_c
        d_short = (est_r * w_r + est_c * w_c) / (w_r + w_c)
        self.variance = 1.0 / (w_r + w_c)
        self.prediction = self.b_long + d_short + self.mu_d
        return self.prediction

    def predict(self, mask_target):
        return self.prediction[mask_target]

    def uncertainty_matrix(self):
        return np.sqrt(self.variance)

    def calibrate(self, ship_validate, prior_rmse=None):
        """
        估计先验误差方差并入总协方差：滤波协方差只刻画短波残差不确定性，
        未含 GGM 先验自身误差，导致不确定性欠覆盖。
        若给定 prior_rmse（GGM 先验的验证 RMSE），以其平方作为先验误差方差，
        更代表空白区外推误差；否则用验证集残差方差减去滤波方差估计。
        """
        if prior_rmse is not None:
            self.sigma_prior2 = float(prior_rmse) ** 2
            return self.sigma_prior2
        mask = ship_validate != 0
        residual = self.prediction[mask] - ship_validate[mask]
        self.sigma_prior2 = max(np.var(residual) - np.mean(self.variance[mask]), 0.0)
        return self.sigma_prior2

    def calibrate_depth(self, ship_validate, bins=np.arange(1000, 7001, 750)):
        """
        随水深分档的先验误差标定：以 GGM 先验在各水深档的验证 MSE 作为该档
        先验方差，叠加滤波方差，使不确定性随水深变化、与实际误差量级匹配。
        """
        mask = ship_validate != 0
        dep_val = -ship_validate[mask]
        res_val = self.b_long[mask] - ship_validate[mask]
        idx_val = np.digitize(dep_val, bins)
        global2 = float(np.mean(res_val ** 2))
        prior2_bin = {}
        for b in range(1, len(bins)):
            sel = idx_val == b
            prior2_bin[b] = float(np.mean(res_val[sel] ** 2)) if sel.sum() >= 20 else global2
        idx = np.digitize(-self.prediction, bins)
        p2 = np.full(self.prediction.shape, global2)
        for b in range(1, len(bins)):
            p2[idx == b] = prior2_bin[b]
        self.variance_cal = self.variance + p2
        return self.variance_cal

    def calibrated_uncertainty_matrix(self):
        if hasattr(self, 'variance_cal'):
            return np.sqrt(self.variance_cal)
        return np.sqrt(self.variance + getattr(self, 'sigma_prior2', 0.0))

    def calibrate_2d(self, ship_validate, tri_grid, bins=np.arange(1000, 7001, 750),
                     rough_thresholds=(10, 50)):
        """
        水深 × 粗糙度二维感知标定：先验误差方差随水深档与 TRI 粗糙度类别共同变化，
        粗糙区赋予更高方差。层级回退 cell -> 水深档 -> 全局，保证稀疏 cell 稳健。
        tri_grid 为参考地形的地形粗糙度指数（TRI）。
        """
        rough = np.digitize(tri_grid, rough_thresholds)
        n_rc = len(rough_thresholds) + 1
        mask = ship_validate != 0
        dep_val = -ship_validate[mask]
        res_val = self.b_long[mask] - ship_validate[mask]
        idx_val = np.digitize(dep_val, bins)
        rc_val = rough[mask]
        global2 = float(np.mean(res_val ** 2))
        depth2 = {}
        for b in range(1, len(bins)):
            sel = idx_val == b
            depth2[b] = float(np.mean(res_val[sel] ** 2)) if sel.sum() >= 20 else global2
        cell2 = {}
        for b in range(1, len(bins)):
            for rc in range(n_rc):
                sel = (idx_val == b) & (rc_val == rc)
                cell2[(b, rc)] = float(np.mean(res_val[sel] ** 2)) if sel.sum() >= 20 else depth2[b]
        idx = np.digitize(-self.prediction, bins)
        p2 = np.full(self.prediction.shape, global2)
        for b in range(1, len(bins)):
            for rc in range(n_rc):
                p2[(idx == b) & (rough == rc)] = cell2[(b, rc)]
        self.variance_cal = self.variance + p2
        return self.variance_cal


class SeqKFPlus:
    def __init__(self, correlation_length_values=(5, 10, 20, 40),
                 obs_noise_values=(100, 400, 900), mode='base',
                 robust=True, gate=3.0):
        self.correlation_length_values = correlation_length_values
        self.obs_noise_values = obs_noise_values
        self.mode = mode
        self.robust = robust
        self.gate = gate
        self.seqkf_model = None

    def fit(self, ga_grid, b_long, ship_fit, ship_validate, longrkm, longckm):
        mask_validate = ship_validate != 0
        n_L, n_R = len(self.correlation_length_values), len(self.obs_noise_values)
        rmse_matrix = np.zeros((n_L, n_R))
        for i, L in enumerate(self.correlation_length_values):
            for j, R in enumerate(self.obs_noise_values):
                model = SeqKFModel(L, R, self.mode, self.robust, self.gate)
                model.fit(ga_grid, b_long, ship_fit, longrkm, longckm)
                prediction = model.predict_matrix()
                rmse_matrix[i, j] = np.sqrt(np.mean(np.square(
                    prediction[mask_validate] - ship_validate[mask_validate])))
        L_index, R_index = np.unravel_index(np.argmin(rmse_matrix), rmse_matrix.shape)
        parameter_exploration = {"correlation_lengths": self.correlation_length_values,
                                 "obs_noises": self.obs_noise_values,
                                 "rmse_matrix": rmse_matrix,
                                 "best_correlation_length": self.correlation_length_values[L_index],
                                 "best_obs_noise": self.obs_noise_values[R_index],
                                 }
        self.seqkf_model = SeqKFModel(self.correlation_length_values[L_index],
                                      self.obs_noise_values[R_index],
                                      self.mode, self.robust, self.gate)
        self.seqkf_model.fit(ga_grid, b_long, ship_fit + ship_validate, longrkm, longckm)
        return parameter_exploration

    def predict_matrix(self):
        return self.seqkf_model.predict_matrix()

    def predict(self, mask_target):
        return self.seqkf_model.predict(mask_target)

    def uncertainty_matrix(self):
        return self.seqkf_model.uncertainty_matrix()