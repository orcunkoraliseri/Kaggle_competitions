"""Family C: Joint multi-variable Spatial-EOF + composite Linear/RBF Kernel Ridge emulator."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from climx_emu.models.family_a_qdm import (
    CONT_LS_VARS,
    CONT_QDM_VARS,
    FamilyAQDMEmulator,
    compute_qdm_monthly_stats,
    compute_smooth_doy_climatology,
)
from climx_emu.models.family_b_unet import unpack_target_tensor


def _pack_month_tensor(stats: Mapping[str, np.ndarray], m_idx: int) -> np.ndarray:
    """Pack a single month `m_idx` of `qdm_stats` into `(Y, 23, H, W)` float32 matching pack_target_tensor."""
    parts = [np.asarray(stats[f"{v}_q5"][:, m_idx], dtype=np.float32) for v in CONT_QDM_VARS]
    ls_parts = []
    for v in CONT_LS_VARS:
        ls_parts.append(np.asarray(stats[f"{v}_mean"][:, m_idx, None, :, :], dtype=np.float32))
        ls_parts.append(np.asarray(stats[f"{v}_logstd"][:, m_idx, None, :, :], dtype=np.float32))
    pr_parts = [
        np.asarray(stats["pr_logmean"][:, m_idx, None, :, :], dtype=np.float32),
        np.asarray(stats["pr_logp95"][:, m_idx, None, :, :], dtype=np.float32),
    ]
    return np.concatenate(parts + ls_parts + pr_parts, axis=1).astype(np.float32)


class FamilyCSpatialEOFEmulator:
    """
    Orthogonal spatial-spectral climate emulator:
      1. Packs the 23 daily distributional channels month-by-month in float32 (OOM-safe on 192x288).
      2. Subtracts the fold-local historical (>= pool_min_year) monthly baseline.
      3. Computes cos(lat)-weighted joint multi-variable Spatial EOFs strictly on the training fold.
      4. Fits a closed-form composite Linear + RBF KernelRidge regressor from GHG forcings
         to the EOF principal components per month.
      5. Reconstructs full-grid distributional parameters compatible with daily QDM synthesis and legal daily-field blending.
    """

    def __init__(
        self,
        lats: np.ndarray,
        n_eofs: int = 24,
        ridge_alpha: float = 20.0,
        rbf_weight: float = 0.5,
        rbf_gamma: float | None = None,
        forcing_mode: str = "ghg2",
        precip_mode: str = "P2",
        pool_mode: str = "temp_weighted",
        pool_min_year: int = 1950,
        temp_kernel_sigma: float = 0.8,
        sampling_mode: str = "stratified",
    ) -> None:
        if forcing_mode not in {"ghg2", "ghg5"}:
            raise ValueError(f"Unsupported forcing_mode: {forcing_mode}")
        self.lats = np.asarray(lats, dtype=np.float64)
        self.n_eofs = int(n_eofs)
        self.ridge_alpha = float(ridge_alpha)
        self.rbf_weight = float(rbf_weight)
        self.rbf_gamma = rbf_gamma
        self.forcing_mode = forcing_mode
        self.precip_mode = precip_mode
        self.pool_mode = pool_mode
        self.pool_min_year = int(pool_min_year)
        self.temp_kernel_sigma = float(temp_kernel_sigma)
        self.sampling_mode = sampling_mode

        self.doy_clim: dict[str, np.ndarray] = {}
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None
        self.X_train_std: np.ndarray | None = None
        self.gamma_eff: float = 0.1

        self.hist_monthly_base: np.ndarray | None = None  # (12, 23, H, W) float32
        self.ch_scale: np.ndarray | None = None  # (23,) float32
        self.eof_mean_w: list[np.ndarray] = []  # 12 x (23*H*W,) float32
        self.eof_basis: list[np.ndarray] = []  # 12 x (K_m, 23*H*W) float32
        self.dual_coef: list[np.ndarray] = []  # 12 x (N, K_m) float64

        # Lightweight helper for fold-local weather-pool tracking & QDM daily realization synthesis
        self._synth: FamilyAQDMEmulator | None = None

    def _build_forcing_features(self, rf: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.forcing_mode == "ghg2":
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"]]
        else:
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"], rf["f_co2"], rf["f_ch4"], rf["f_n2o"]]
        return np.column_stack(cols).astype(np.float64)

    def _compute_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        d = X1.shape[1]
        k_lin = (X1 @ X2.T) / float(d) + 1.0  # linear + bias term
        if self.rbf_weight <= 0.0:
            return k_lin
        sq1 = np.sum(X1 * X1, axis=1, keepdims=True)
        sq2 = np.sum(X2 * X2, axis=1, keepdims=True).T
        dist2 = np.maximum(sq1 + sq2 - 2.0 * (X1 @ X2.T), 0.0)
        k_rbf = np.exp(-self.gamma_eff * dist2)
        return (1.0 - self.rbf_weight) * k_lin + self.rbf_weight * k_rbf

    def fit(
        self,
        train_scenarios: list[dict],
        doy_clim: dict[str, np.ndarray] | None = None,
    ) -> "FamilyCSpatialEOFEmulator":
        hist_sc = [s for s in train_scenarios if s["name"] == "hist"][0]
        if doy_clim is None:
            self.doy_clim = compute_smooth_doy_climatology(
                hist_sc["daily"], hist_sc["years"], hist_sc["doys"], base_min_year=self.pool_min_year
            )
        else:
            self.doy_clim = {k: np.asarray(v, dtype=np.float32) for k, v in doy_clim.items()}

        raw_feats = [self._build_forcing_features(sc["rf"]) for sc in train_scenarios]
        F_all = np.vstack(raw_feats)
        self.feat_mean = F_all.mean(axis=0)
        self.feat_std = np.maximum(F_all.std(axis=0), 1e-8)
        self.X_train_std = (F_all - self.feat_mean) / self.feat_std
        self.gamma_eff = float(self.rbf_gamma) if self.rbf_gamma is not None else 0.5 / float(F_all.shape[1])

        stats_list = []
        hist_idx_in_list = -1
        h_mask = None
        for idx_sc, sc in enumerate(train_scenarios):
            st = (
                sc["qdm_stats"]
                if "qdm_stats" in sc
                else compute_qdm_monthly_stats(
                    sc["daily"], sc["years"], sc["months"], sc["doys"], sc["rf_years"], self.doy_clim
                )
            )
            stats_list.append(st)
            if sc["name"] == "hist":
                hist_idx_in_list = idx_sc
                h_mask = np.asarray(sc["rf_years"]) >= self.pool_min_year

        assert hist_idx_in_list >= 0 and h_mask is not None
        hist_st = stats_list[hist_idx_in_list]
        N = F_all.shape[0]
        _, nlat_s, nlon_s = self.doy_clim["tas"].shape
        C, H, W = 23, nlat_s, nlon_s

        # 1. Historical monthly baseline (12, 23, H, W) computed month-by-month in float32
        self.hist_monthly_base = np.empty((12, C, H, W), dtype=np.float32)
        for m_idx in range(12):
            hm = _pack_month_tensor(hist_st, m_idx)[h_mask]
            self.hist_monthly_base[m_idx] = hm.mean(axis=0, dtype=np.float64).astype(np.float32)

        # 2. Streaming pass across months for per-channel scale (23,) without full 5D float64 tensor
        sum_ch = np.zeros(C, dtype=np.float64)
        sum_sq_ch = np.zeros(C, dtype=np.float64)
        count_total = 0
        for m_idx in range(12):
            dm = np.concatenate(
                [_pack_month_tensor(st, m_idx) - self.hist_monthly_base[m_idx][None, ...] for st in stats_list],
                axis=0,
            )  # (N, 23, H, W) float32
            sum_ch += dm.sum(axis=(0, 2, 3), dtype=np.float64)
            sum_sq_ch += np.square(dm, dtype=np.float32).sum(axis=(0, 2, 3), dtype=np.float64)
            count_total += dm.shape[0] * H * W
            del dm
        mean_ch = sum_ch / float(count_total)
        var_ch = np.maximum(sum_sq_ch / float(count_total) - mean_ch * mean_ch, 0.0)
        self.ch_scale = np.maximum(np.sqrt(var_ch), 1e-4).astype(np.float32)

        cos_w = np.maximum(np.cos(np.deg2rad(self.lats)), 1e-4)
        cos_w = cos_w / np.mean(cos_w)
        w_sqrt = np.sqrt(cos_w).astype(np.float32)[None, None, :, None]  # (1, 1, H, 1)

        K_train = self._compute_kernel(self.X_train_std, self.X_train_std)
        reg_mat = K_train + self.ridge_alpha * np.eye(N, dtype=np.float64)

        self.eof_mean_w = []
        self.eof_basis = []
        self.dual_coef = []

        scale_broadcast = self.ch_scale[None, :, None, None]  # (1, 23, 1, 1) float32
        weight_full = (w_sqrt / scale_broadcast).astype(np.float32)  # (1, 23, H, 1) float32

        # 3. Month-by-month float32 weighted EOF + float64 N x N dual Gram eigendecomposition
        for m_idx in range(12):
            dm = np.concatenate(
                [_pack_month_tensor(st, m_idx) - self.hist_monthly_base[m_idx][None, ...] for st in stats_list],
                axis=0,
            )  # (N, 23, H, W) float32
            Xw = (dm * weight_full).reshape(N, C * H * W)
            del dm
            mu_m = Xw.mean(axis=0, dtype=np.float64).astype(np.float32)
            Xc = Xw - mu_m[None, :]
            del Xw

            G = (Xc @ Xc.T).astype(np.float64)
            G = 0.5 * (G + G.T)
            evals, evecs = np.linalg.eigh(G)
            order = np.argsort(evals)[::-1]
            evals = evals[order]
            evecs = evecs[:, order]

            max_ev = max(float(evals[0]), 1e-12)
            keep = int(np.sum(evals > 1e-10 * max_ev))
            k_eff = max(1, min(self.n_eofs, keep, N - 1))

            evals_k = np.maximum(evals[:k_eff], 1e-12)
            U_k = evecs[:, :k_eff]  # (N, k_eff) float64
            svals = np.sqrt(evals_k)
            V_k = ((U_k.T.astype(np.float32) @ Xc) / svals.astype(np.float32)[:, None]).astype(np.float32)
            del Xc
            scores = U_k * svals[None, :]
            dual_m = np.linalg.solve(reg_mat, scores)  # (N, k_eff) float64

            self.eof_mean_w.append(mu_m)
            self.eof_basis.append(V_k)
            self.dual_coef.append(dual_m)

        # Build fold-local weather pool helper matching FamilyA's pooling and daily synthesis
        synth = FamilyAQDMEmulator(
            precip_mode=self.precip_mode,
            pool_mode=self.pool_mode,
            pool_min_year=self.pool_min_year,
            temp_kernel_sigma=self.temp_kernel_sigma,
            sampling_mode=self.sampling_mode,
        )
        synth.doy_clim = self.doy_clim
        synth.pool_refs = []
        pool_ff_list = []
        pool_q5_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_QDM_VARS}
        pool_mu_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_sd_list: dict[str, list[np.ndarray]] = {v: [] for v in CONT_LS_VARS}
        pool_pm_list = []
        pool_pp_list = []

        for sc in train_scenarios:
            if self.pool_mode == "hist_only" and sc["name"] != "hist":
                continue
            rf_years = np.asarray(sc["rf_years"])
            keep_mask = rf_years >= self.pool_min_year
            if not np.any(keep_mask):
                continue
            rf_sub = {
                k: np.asarray(sc["rf"][k])[keep_mask]
                for k in ("f_fast_4yr", "f_slow_60yr", "f_co2", "f_ch4", "f_n2o")
                if k in sc["rf"]
            }
            dist_sc = self.predict_for_forcing(rf_sub)
            kept_years = rf_years[keep_mask]
            years_d = sc["years"]
            months_d = sc["months"]
            doys_d = sc["doys"]
            for sub_i, yr in enumerate(kept_years):
                idxs = np.where(years_d == yr)[0]
                if len(idxs) < 364:
                    continue
                t0 = int(idxs[0])
                t1 = int(idxs[-1]) + 1
                synth.pool_refs.append(
                    {
                        "sc": sc["name"],
                        "t0": t0,
                        "t1": t1,
                        "months": months_d[t0:t1],
                        "doys": doys_d[t0:t1],
                    }
                )
                pool_ff_list.append(float(rf_sub["f_fast_4yr"][sub_i]))
                for v in CONT_QDM_VARS:
                    pool_q5_list[v].append(dist_sc[f"{v}_q5"][sub_i])
                for v in CONT_LS_VARS:
                    pool_mu_list[v].append(dist_sc[f"{v}_mean"][sub_i])
                    pool_sd_list[v].append(dist_sc[f"{v}_sd"][sub_i])
                pool_pm_list.append(dist_sc["pr_mean"][sub_i])
                pool_pp_list.append(dist_sc["pr_p95"][sub_i])

        synth.pool_f_fast = np.asarray(pool_ff_list, dtype=np.float64)
        for v in CONT_QDM_VARS:
            synth.pool_q5[v] = np.stack(pool_q5_list[v], axis=0)
        for v in CONT_LS_VARS:
            synth.pool_mu[v] = np.stack(pool_mu_list[v], axis=0)
            synth.pool_sd[v] = np.stack(pool_sd_list[v], axis=0)
        synth.pool_pr_mean = np.stack(pool_pm_list, axis=0)
        synth.pool_pr_p95 = np.stack(pool_pp_list, axis=0)
        self._synth = synth
        return self

    def predict_packed_for_forcing(self, rf: Mapping[str, np.ndarray]) -> np.ndarray:
        """Predict forced 23-channel distributional parameters `(Y, 12, 23, H, W)` before unpacking."""
        assert self.feat_mean is not None and self.feat_std is not None and self.X_train_std is not None
        assert self.hist_monthly_base is not None and self.ch_scale is not None

        X_q = (self._build_forcing_features(rf) - self.feat_mean) / self.feat_std
        K_q = self._compute_kernel(X_q, self.X_train_std)  # (Y, N) float64

        _, C, H, W = self.hist_monthly_base.shape
        cos_w = np.maximum(np.cos(np.deg2rad(self.lats)), 1e-4)
        cos_w = cos_w / np.mean(cos_w)
        inv_w = (self.ch_scale[None, :, None, None] / np.sqrt(cos_w).astype(np.float32)[None, None, :, None])

        out_packed = np.empty((X_q.shape[0], 12, C, H, W), dtype=np.float32)
        for m_idx in range(12):
            pred_scores = (K_q @ self.dual_coef[m_idx]).astype(np.float32)  # (Y, k_eff)
            recon_w = (pred_scores @ self.eof_basis[m_idx] + self.eof_mean_w[m_idx][None, :]).reshape(
                X_q.shape[0], C, H, W
            )
            out_packed[:, m_idx] = self.hist_monthly_base[m_idx][None, ...] + recon_w * inv_w
        return out_packed

    def predict_for_forcing(self, rf: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return unpack_target_tensor(self.predict_packed_for_forcing(rf))

    def sample_pool_matrix(self, rf_tgt: Mapping[str, np.ndarray], n_years: int, M: int, seed: int) -> np.ndarray:
        assert self._synth is not None
        return self._synth.sample_pool_matrix(rf_tgt, n_years, M, seed)

    def synthesize_daily_realization(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        seed: int,
        chosen_pool: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        assert self._synth is not None
        return self._synth.synthesize_daily_realization(
            dist_tgt, rf_tgt, rf_years, years_d, months_d, doys_d, daily_sources, seed, chosen_pool=chosen_pool
        )

    def synthesize_and_compute_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        rf_tgt: Mapping[str, np.ndarray],
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, np.ndarray]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        seed: int,
        chosen_pool: np.ndarray | None = None,
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        assert self._synth is not None
        return self._synth.synthesize_and_compute_indices(
            dist_tgt,
            rf_tgt,
            rf_years,
            years_d,
            months_d,
            doys_d,
            daily_sources,
            time_meta,
            thresholds,
            seed,
            chosen_pool=chosen_pool,
            inv_audit=inv_audit,
        )

    def synthesize_batch_indices(
        self,
        dist_tgt: Mapping[str, np.ndarray],
        pool_mat: np.ndarray,
        rf_years: np.ndarray,
        years_d: np.ndarray,
        months_d: np.ndarray,
        doys_d: np.ndarray,
        daily_sources: Mapping[str, Mapping[str, object]],
        time_meta: Mapping[str, np.ndarray],
        thresholds: Mapping[str, np.ndarray],
        inv_audit: dict[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        assert self._synth is not None
        return self._synth.synthesize_batch_indices(
            dist_tgt,
            pool_mat,
            rf_years,
            years_d,
            months_d,
            doys_d,
            daily_sources,
            time_meta,
            thresholds,
            inv_audit=inv_audit,
        )


def blend_distributional_params(
    dist_a: Mapping[str, np.ndarray],
    dist_b: Mapping[str, np.ndarray],
    weight_a: float,
) -> dict[str, np.ndarray]:
    """
    Legal daily-distributional-space blend of two emulators' predicted parameters:
    linear in additive location/quantile space, geometric in positive scale/precip space.
    """
    wa = float(weight_a)
    wb = 1.0 - wa
    out: dict[str, np.ndarray] = {}
    for v in CONT_QDM_VARS:
        q = wa * np.asarray(dist_a[f"{v}_q5"], dtype=np.float32) + wb * np.asarray(dist_b[f"{v}_q5"], dtype=np.float32)
        for qi in range(1, 5):
            q[:, :, qi] = np.maximum(q[:, :, qi], q[:, :, qi - 1] + np.float32(1e-4))
        out[f"{v}_q5"] = q
    for v in CONT_LS_VARS:
        out[f"{v}_mean"] = (
            wa * np.asarray(dist_a[f"{v}_mean"], dtype=np.float32)
            + wb * np.asarray(dist_b[f"{v}_mean"], dtype=np.float32)
        )
        sd_a = np.maximum(np.asarray(dist_a[f"{v}_sd"], dtype=np.float32), np.float32(1e-4))
        sd_b = np.maximum(np.asarray(dist_b[f"{v}_sd"], dtype=np.float32), np.float32(1e-4))
        out[f"{v}_sd"] = np.exp(wa * np.log(sd_a) + wb * np.log(sd_b)).astype(np.float32)
    for k in ("pr_mean", "pr_p95"):
        pa = np.maximum(np.asarray(dist_a[k], dtype=np.float32), np.float32(1e-4))
        pb = np.maximum(np.asarray(dist_b[k], dtype=np.float32), np.float32(1e-4))
        out[k] = np.exp(wa * np.log(pa) + wb * np.log(pb)).astype(np.float32)
    return out


def blend_3way_dist_params(
    dist_a: Mapping[str, np.ndarray] | None,
    dist_b: Mapping[str, np.ndarray] | None,
    dist_c: Mapping[str, np.ndarray] | None,
    w_a: float,
    w_b: float,
    w_c: float,
) -> dict[str, np.ndarray]:
    """
    Legal 3-way daily-distributional-space blend of up to 3 emulators:
    linear in additive location/quantile space, geometric in positive scale/precip space,
    with strict q5 monotonicity enforced. Missing (None) components are skipped and active weights renormalized.
    """
    active = [
        (d, float(w))
        for d, w in ((dist_a, w_a), (dist_b, w_b), (dist_c, w_c))
        if d is not None and w > 0.0
    ]
    if not active:
        raise ValueError("At least one non-None distributional prediction with positive weight is required.")
    w_sum = sum(w for _, w in active)
    pairs = [(d, w / w_sum) for d, w in active]

    out: dict[str, np.ndarray] = {}
    for v in CONT_QDM_VARS:
        q = sum(np.float32(w) * np.asarray(d[f"{v}_q5"], dtype=np.float32) for d, w in pairs)
        for qi in range(1, 5):
            q[:, :, qi] = np.maximum(q[:, :, qi], q[:, :, qi - 1] + np.float32(1e-4))
        out[f"{v}_q5"] = q
    for v in CONT_LS_VARS:
        out[f"{v}_mean"] = sum(
            np.float32(w) * np.asarray(d[f"{v}_mean"], dtype=np.float32) for d, w in pairs
        )
        log_sd = sum(
            np.float32(w) * np.log(np.maximum(np.asarray(d[f"{v}_sd"], dtype=np.float32), np.float32(1e-4)))
            for d, w in pairs
        )
        out[f"{v}_sd"] = np.exp(log_sd).astype(np.float32)
    for k in ("pr_mean", "pr_p95"):
        log_p = sum(
            np.float32(w) * np.log(np.maximum(np.asarray(d[k], dtype=np.float32), np.float32(1e-4)))
            for d, w in pairs
        )
        out[k] = np.exp(log_p).astype(np.float32)
    return out


def make_blended_synthesizer(
    synth_a: FamilyAQDMEmulator,
    synth_b: FamilyAQDMEmulator,
    weight_a: float,
) -> FamilyAQDMEmulator:
    """Create a shallow FamilyAQDMEmulator whose pool distributional stats match weight_a * A + (1-weight_a) * B."""
    wa = float(weight_a)
    wb = 1.0 - wa
    blended = FamilyAQDMEmulator(
        precip_mode=synth_a.precip_mode,
        pool_mode=synth_a.pool_mode,
        pool_min_year=synth_a.pool_min_year,
        temp_kernel_sigma=synth_a.temp_kernel_sigma,
        sampling_mode=synth_a.sampling_mode,
    )
    blended.doy_clim = synth_a.doy_clim
    blended.pool_refs = synth_a.pool_refs
    blended.pool_f_fast = synth_a.pool_f_fast
    for v in CONT_QDM_VARS:
        q = wa * synth_a.pool_q5[v] + wb * synth_b.pool_q5[v]
        for qi in range(1, 5):
            q[:, :, qi] = np.maximum(q[:, :, qi], q[:, :, qi - 1] + np.float32(1e-4))
        blended.pool_q5[v] = q
    for v in CONT_LS_VARS:
        blended.pool_mu[v] = wa * synth_a.pool_mu[v] + wb * synth_b.pool_mu[v]
        sa = np.maximum(synth_a.pool_sd[v], np.float32(1e-4))
        sb = np.maximum(synth_b.pool_sd[v], np.float32(1e-4))
        blended.pool_sd[v] = np.exp(wa * np.log(sa) + wb * np.log(sb)).astype(np.float32)
    assert synth_a.pool_pr_mean is not None and synth_b.pool_pr_mean is not None
    assert synth_a.pool_pr_p95 is not None and synth_b.pool_pr_p95 is not None
    blended.pool_pr_mean = np.exp(
        wa * np.log(np.maximum(synth_a.pool_pr_mean, np.float32(1e-4)))
        + wb * np.log(np.maximum(synth_b.pool_pr_mean, np.float32(1e-4)))
    ).astype(np.float32)
    blended.pool_pr_p95 = np.exp(
        wa * np.log(np.maximum(synth_a.pool_pr_p95, np.float32(1e-4)))
        + wb * np.log(np.maximum(synth_b.pool_pr_p95, np.float32(1e-4)))
    ).astype(np.float32)
    return blended
