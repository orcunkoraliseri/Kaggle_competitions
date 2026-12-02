"""Family B: Spherical periodic-lon 2D ResUNet with FiLM GHG conditioning predicting forced distributional anomalies."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from climx_emu.models.family_a_qdm import CONT_LS_VARS, CONT_QDM_VARS


def _pack_month_tensor_b(stats: Mapping[str, np.ndarray], m_idx: int) -> np.ndarray:
    """Pack a single month `m_idx` of `qdm_stats` into `(Y, 23, H, W)` float32."""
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


class PeriodicLonConv2d(nn.Module):
    """2D Conv with circular padding in longitude (W) and replicate padding in latitude (H)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, bias: bool = True) -> None:
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=0, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, self.pad, self.pad), mode="replicate")
        return self.conv(x)


class FiLMResBlock(nn.Module):
    """Residual block with GroupNorm, SiLU, Dropout, and FiLM conditioning."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        g1 = min(8, in_ch)
        while in_ch % g1 != 0:
            g1 -= 1
        g2 = min(8, out_ch)
        while out_ch % g2 != 0:
            g2 -= 1
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = PeriodicLonConv2d(in_ch, out_ch, kernel_size=3)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = PeriodicLonConv2d(out_ch, out_ch, kernel_size=3)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class PeriodicResUNet(nn.Module):
    """
    4-level Periodic-Lon ResUNet (192x288 -> 96x144 -> 48x72 -> 24x36 -> 12x18)
    predicting 25 forced monthly distributional anomaly channels with guaranteed
    strict quantile ordering on (tas, tasmax, tasmin).
    """

    def __init__(
        self,
        in_ch: int,
        cond_dim: int = 6,
        base_ch: int = 48,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        c_emb = 128
        self.stem = PeriodicLonConv2d(in_ch, base_ch, kernel_size=3)

        self.enc1 = FiLMResBlock(base_ch, base_ch, c_emb, dropout=dropout)
        self.down1 = nn.AvgPool2d(2)
        self.enc2 = FiLMResBlock(base_ch, base_ch * 2, c_emb, dropout=dropout)
        self.down2 = nn.AvgPool2d(2)
        self.enc3 = FiLMResBlock(base_ch * 2, base_ch * 4, c_emb, dropout=dropout)
        self.down3 = nn.AvgPool2d(2)

        self.mid = FiLMResBlock(base_ch * 4, base_ch * 4, c_emb, dropout=dropout)

        self.dec3 = FiLMResBlock(base_ch * 8, base_ch * 2, c_emb, dropout=dropout)
        self.dec2 = FiLMResBlock(base_ch * 4, base_ch, c_emb, dropout=dropout)
        self.dec1 = FiLMResBlock(base_ch * 2, base_ch, c_emb, dropout=dropout)

        # Output: 3*5 (tas, tasmax, tasmin q5 increments) + 6 (huss, psl, sfcWind mean/logstd) + 2 (pr lmean, lp95) = 23
        self.head = PeriodicLonConv2d(base_ch, 23, kernel_size=1)

    def forward(self, x: torch.Tensor, cond_raw: torch.Tensor) -> torch.Tensor:
        c = self.cond_mlp(cond_raw)
        h0 = self.stem(x)
        e1 = self.enc1(h0, c)
        e2 = self.enc2(self.down1(e1), c)
        e3 = self.enc3(self.down2(e2), c)
        m = self.mid(self.down3(e3), c)

        u3 = F.interpolate(m, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1), c)
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1), c)
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1), c)
        return self.head(d1)


def build_static_spatial_channels(
    lats: np.ndarray,
    lons: np.ndarray,
    ar6_mask: np.ndarray,
) -> np.ndarray:
    """Build (5, nlat, nlon) float32 static geographic channels."""
    lat_rad = np.deg2rad(lats)[:, None] * np.ones((1, len(lons)), dtype=np.float64)
    lon_rad = np.ones((len(lats), 1), dtype=np.float64) * np.deg2rad(lons)[None, :]
    land = (ar6_mask >= 0).astype(np.float32)
    return np.stack(
        [
            np.sin(lat_rad).astype(np.float32),
            np.cos(lat_rad).astype(np.float32),
            np.sin(lon_rad).astype(np.float32),
            np.cos(lon_rad).astype(np.float32),
            land,
        ],
        axis=0,
    )


def pack_target_tensor(stats: Mapping[str, np.ndarray]) -> np.ndarray:
    """
    Pack scenario qdm_stats into (Y, 12, 23, nlat, nlon) float32 array in canonical channel order:
      0..14: tas_q5 (5), tasmax_q5 (5), tasmin_q5 (5)
      15..20: huss_mean, huss_logstd, psl_mean, psl_logstd, sfcWind_mean, sfcWind_logstd
      21..22: pr_logmean, pr_logp95
    """
    parts = [stats[f"{v}_q5"] for v in CONT_QDM_VARS]  # each (Y, 12, 5, H, W)
    ls_parts = []
    for v in CONT_LS_VARS:
        ls_parts.append(stats[f"{v}_mean"][:, :, None, :, :])
        ls_parts.append(stats[f"{v}_logstd"][:, :, None, :, :])
    pr_parts = [
        stats["pr_logmean"][:, :, None, :, :],
        stats["pr_logp95"][:, :, None, :, :],
    ]
    return np.concatenate(parts + ls_parts + pr_parts, axis=2).astype(np.float32)


def unpack_target_tensor(arr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Unpack (Y, 12, 23, H, W) back into dist_tgt dict compatible with FamilyAQDMEmulator.synthesize_daily_realization.
    Enforces strict quantile monotonicity on q5 channels.
    """
    out: dict[str, np.ndarray] = {}
    for vi, v in enumerate(CONT_QDM_VARS):
        q5 = arr[:, :, vi * 5 : (vi + 1) * 5].copy()
        for qi in range(1, 5):
            q5[:, :, qi] = np.maximum(q5[:, :, qi], q5[:, :, qi - 1] + 1e-4)
        out[f"{v}_q5"] = q5.astype(np.float32)
    off = 15
    for v in CONT_LS_VARS:
        out[f"{v}_mean"] = arr[:, :, off].astype(np.float32)
        out[f"{v}_sd"] = np.exp(np.clip(arr[:, :, off + 1], -8.0, 6.0)).astype(np.float32)
        off += 2
    out["pr_mean"] = np.exp(np.clip(arr[:, :, 21], -8.0, 6.0)).astype(np.float32)
    out["pr_p95"] = np.exp(np.clip(arr[:, :, 22], -8.0, 7.0)).astype(np.float32)
    return out


class FamilyBResUNetEmulator:
    """
    Trains PeriodicResUNet on (scenario-year, month) distributional anomalies relative to
    fold-local historical monthly baseline, predicting full-grid 23-channel distributional maps.
    """

    def __init__(
        self,
        lats: np.ndarray,
        lons: np.ndarray,
        ar6_mask: np.ndarray,
        *,
        base_ch: int = 48,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        epochs: int = 35,
        batch_size: int = 32,
        seed: int = 1000,
        forcing_mode: str = "ghg2",
        device: str | None = None,
    ) -> None:
        if forcing_mode not in {"ghg2", "ghg4"}:
            raise ValueError(f"Unsupported forcing_mode: {forcing_mode}")
        self.lats = np.asarray(lats, dtype=np.float32)
        self.lons = np.asarray(lons, dtype=np.float32)
        self.ar6_mask = np.asarray(ar6_mask, dtype=np.int16)
        self.base_ch = int(base_ch)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.forcing_mode = forcing_mode
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.static_ch = build_static_spatial_channels(self.lats, self.lons, self.ar6_mask)
        # Spatial loss weight: 2.0 * cos(lat) on AR6 land, 0.5 * cos(lat) on ocean
        cos_w = np.cos(np.deg2rad(self.lats))[:, None] * np.ones((1, len(self.lons)), dtype=np.float32)
        land_w = np.where(self.ar6_mask >= 0, 2.0, 0.5).astype(np.float32)
        self.loss_weight = torch.from_numpy((cos_w * land_w) / float(np.mean(cos_w * land_w))).to(self.device)

        self.cond_mean: np.ndarray | None = None
        self.cond_std: np.ndarray | None = None
        self.hist_monthly_base: np.ndarray | None = None  # (12, 23, H, W)
        self.delta_scale: np.ndarray | None = None  # (23,)
        self.model: PeriodicResUNet | None = None

    def _forcing_rows(self, rf: Mapping[str, np.ndarray]) -> np.ndarray:
        if self.forcing_mode == "ghg2":
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"]]
        else:
            cols = [rf["f_fast_4yr"], rf["f_slow_60yr"], rf["f_ch4"], rf["f_n2o"]]
        return np.column_stack(cols).astype(np.float32)

    def _build_month_samples_inplace(
        self,
        scenarios: list[dict],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        OOM-safe single-buffer assembly: computes hist_monthly_base month-by-month, allocates a single
        float32 `(N, 23, H, W)` normalized delta buffer, and scales it in place.
        """
        import gc

        hist_sc = None
        ghg_list, m_list = [], []
        total_n = 0
        for sc in scenarios:
            if sc["name"] == "hist":
                hist_sc = sc
            g = self._forcing_rows(sc["rf"])
            Y = g.shape[0]
            total_n += Y * 12
            for m_idx in range(12):
                ghg_list.append(g)
                m_list.append(np.full(Y, m_idx, dtype=np.int64))

        assert hist_sc is not None, "Training scenarios must include 'hist'"
        ghg_all = np.vstack(ghg_list)
        m_all = np.concatenate(m_list)
        self.cond_mean = ghg_all.mean(axis=0)
        self.cond_std = np.maximum(ghg_all.std(axis=0), 1e-6)

        h_years = hist_sc["rf_years"]
        hm = np.asarray(h_years) >= 1950
        sample_q = hist_sc["qdm_stats"]["tas_q5"]
        _, _, _, H, W = sample_q.shape
        self.hist_monthly_base = np.empty((12, 23, H, W), dtype=np.float32)
        for m_idx in range(12):
            h_m = _pack_month_tensor_b(hist_sc["qdm_stats"], m_idx)[hm]
            self.hist_monthly_base[m_idx] = h_m.mean(axis=0, dtype=np.float64).astype(np.float32)

        delta_all = np.empty((total_n, 23, H, W), dtype=np.float32)
        row_cur = 0
        for sc in scenarios:
            Y = int(self._forcing_rows(sc["rf"]).shape[0])
            for m_idx in range(12):
                arr_m = _pack_month_tensor_b(sc["qdm_stats"], m_idx)
                arr_m -= self.hist_monthly_base[m_idx][None, ...]
                delta_all[row_cur : row_cur + Y] = arr_m
                row_cur += Y
                del arr_m

        # Streaming channel std across (N, H, W)
        sum_c = np.zeros(23, dtype=np.float64)
        sum_sq_c = np.zeros(23, dtype=np.float64)
        chunk = 128
        for s in range(0, total_n, chunk):
            sl = delta_all[s : s + chunk]
            sum_c += sl.sum(axis=(0, 2, 3), dtype=np.float64)
            sum_sq_c += np.square(sl, dtype=np.float32).sum(axis=(0, 2, 3), dtype=np.float64)
        cnt = float(total_n * H * W)
        mu_c = sum_c / cnt
        var_c = np.maximum(sum_sq_c / cnt - mu_c * mu_c, 0.0)
        self.delta_scale = np.maximum(np.sqrt(var_c), 1e-3).astype(np.float32)

        # In-place normalization and immediate pack into bfloat16 tensor (20.5 GB -> 10.2 GB host RAM)
        inv_scale = (1.0 / self.delta_scale)[None, :, None, None].astype(np.float32)
        for s in range(0, total_n, chunk):
            delta_all[s : s + chunk] *= inv_scale
        tgt_t = torch.empty((total_n, 23, H, W), dtype=torch.bfloat16)
        for s in range(0, total_n, chunk):
            tgt_t[s : s + chunk].copy_(torch.from_numpy(delta_all[s : s + chunk]).to(torch.bfloat16))
        del delta_all
        gc.collect()
        return ghg_all, m_all, tgt_t

    def _make_cond_vec(self, ghg: np.ndarray, m_idx: np.ndarray) -> np.ndarray:
        assert self.cond_mean is not None and self.cond_std is not None
        g_std = (ghg - self.cond_mean) / self.cond_std
        angle = 2.0 * np.pi * (m_idx.astype(np.float32) / 12.0)
        return np.column_stack([g_std, np.sin(angle), np.cos(angle)]).astype(np.float32)

    def fit(self, train_scenarios: list[dict]) -> "FamilyBResUNetEmulator":
        import gc
        import os

        torch.set_num_threads(min(8, os.cpu_count() or 4))
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        ghg_all, m_all, tgt_t = self._build_month_samples_inplace(train_scenarios)
        assert self.hist_monthly_base is not None and self.delta_scale is not None

        cond_all = self._make_cond_vec(ghg_all, m_all)

        # Input spatial maps: 5 static + 23 hist_monthly_base (standardized globally across H,W)
        base_mean = self.hist_monthly_base.mean(axis=(0, 2, 3), keepdims=True)
        base_std = np.maximum(self.hist_monthly_base.std(axis=(0, 2, 3), keepdims=True), 1e-4)
        self._base_in_mean = base_mean.astype(np.float32)
        self._base_in_std = base_std.astype(np.float32)
        norm_base = ((self.hist_monthly_base - self._base_in_mean) / self._base_in_std).astype(np.float32)
        static_t = torch.from_numpy(self.static_ch).to(self.device)  # (5, H, W)
        base_t = torch.from_numpy(norm_base).to(self.device)  # (12, 23, H, W)

        in_ch = static_t.shape[0] + base_t.shape[1]  # 28
        cond_dim = int(cond_all.shape[1])
        self.model = PeriodicResUNet(in_ch=in_ch, cond_dim=cond_dim, base_ch=self.base_ch, dropout=0.1).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        n_samples = cond_all.shape[0]
        cond_t = torch.from_numpy(cond_all)
        m_t = torch.from_numpy(m_all)

        rng = np.random.default_rng(self.seed)
        use_amp = self.device.type == "cuda"
        self.model.train()
        for ep in range(self.epochs):
            perm = rng.permutation(n_samples)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                mb_m = m_t[idx].to(self.device)
                mb_c = cond_t[idx].to(self.device)
                mb_y = tgt_t[idx].to(self.device, non_blocking=True)
                if not use_amp:
                    mb_y = mb_y.float()

                B = mb_m.shape[0]
                mb_x = torch.cat([static_t.unsqueeze(0).expand(B, -1, -1, -1), base_t[mb_m]], dim=1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    pred = self.model(mb_x, mb_c)
                    loss_map = F.smooth_l1_loss(pred, mb_y, reduction="none", beta=0.5)
                    loss = (loss_map * self.loss_weight[None, None, :, :]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            sched.step()

        del tgt_t, cond_t, m_t, ghg_all, m_all, cond_all
        gc.collect()
        return self

    @torch.no_grad()
    def predict_for_forcing(self, rf: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        assert self.model is not None and self.hist_monthly_base is not None and self.delta_scale is not None
        self.model.eval()
        g = self._forcing_rows(rf)
        Y = g.shape[0]
        _, _, H, W = self.hist_monthly_base.shape

        norm_base = ((self.hist_monthly_base - self._base_in_mean) / self._base_in_std).astype(np.float32)
        static_t = torch.from_numpy(self.static_ch).to(self.device)
        base_t = torch.from_numpy(norm_base).to(self.device)

        out_arr = np.empty((Y, 12, 23, H, W), dtype=np.float32)
        use_amp = self.device.type == "cuda"
        for m_idx in range(12):
            m_arr = np.full(Y, m_idx, dtype=np.int64)
            cond = torch.from_numpy(self._make_cond_vec(g, m_arr)).to(self.device)
            preds_m = []
            for s in range(0, Y, self.batch_size):
                e = min(Y, s + self.batch_size)
                bs = e - s
                xb = torch.cat([static_t.unsqueeze(0).expand(bs, -1, -1, -1), base_t[m_idx : m_idx + 1].expand(bs, -1, -1, -1)], dim=1)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    p = self.model(xb, cond[s:e]).float()
                preds_m.append(p.cpu().numpy())
            delta_m = np.concatenate(preds_m, axis=0) * self.delta_scale[None, :, None, None]
            out_arr[:, m_idx] = self.hist_monthly_base[m_idx][None, ...] + delta_m

        return unpack_target_tensor(out_arr)
