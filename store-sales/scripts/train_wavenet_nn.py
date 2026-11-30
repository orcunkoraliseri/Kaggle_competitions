"""Branch E: PyTorch direct 16-day multi-output dilated 1D-CNN (WaveNet-lite).

Designed per SECOND_OPINION_REVIEW.md §5.2 to deliver genuine model diversity
(different representation, daily origin augmentation, direct multi-horizon head):
  - History encoder: 112-day causal window ending at t0 of residualized log1p(sales)
    (minus causal mean_28d), open mask, zero indicator, log1p(promo), centered store
    transactions, calendar/holiday/annual phase (20 channels), processed by 6 gated
    dilated residual 1D-CNN blocks (dilations 1,2,4,8,16,32 -> receptive field 127).
  - Entity embeddings: store (54), family (33), cluster (17), type (5), state (16).
  - Future exogenous head: 16 known future days (promo, promo_diff_28d, store_promo,
    dow, payday/month-end, holidays, annual phase, hierarchical YoY lift <= t0-340d,
    base_mean28) + learned horizon embedding -> 2-layer temporal Conv1d + MLP -> 16
    residual outputs, clipped >= 0 after adding base_mean28 back.
  - Strictly causal daily origin sampling on-the-fly over [max(2015-07-01, t0-730d), t0-16d].
  - Built-in bit-exact leakage canary verification before training.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from store_sales.cv import build_eval_masks, load_folds
from store_sales.experiment import (
    get_peak_ram_mb,
    load_prediction_archive,
    log_experiment,
    save_prediction_archive,
    summarize_oof,
)
from store_sales.features import (
    PanelCache,
    _group_mean,
    _nanmean_safe,
    build_origin_frame,
    build_panel_cache,
    get_unopened_stores_at_origin,
    recompute_derived_cache_fields,
)
from store_sales.features_v2 import _compute_dom_buckets
from store_sales.io import HORIZON, N_FAMILIES, N_SERIES, N_STORES, PREDS_DIR, REPORTS_DIR, compute_rmse_log, load_raw_data

HIST_LEN = 112
SEEDS_5 = [101, 202, 303, 404, 505]


class NeuralPanelPrecomp:
    """Compact daily tensors (T, 1782) for fast strictly causal WaveNet window extraction."""

    def __init__(self, cache: PanelCache) -> None:
        self.cache = cache
        T = len(cache.dates)
        self.T = T
        self.log_open = cache.log_sales_open_mat.astype(np.float32)             # (T, 1782), NaN if closed
        self.raw_sales = cache.raw_sales_mat.astype(np.float32)                 # (T, 1782)
        self.open_rep = np.repeat(cache.store_open_mat, N_FAMILIES, axis=1).astype(np.float32)  # (T, 1782)
        self.is_zero = ((self.open_rep > 0.5) & (np.nan_to_num(self.raw_sales, nan=1.0) == 0.0)).astype(np.float32)
        self.log_promo = np.log1p(np.maximum(cache.promo_mat, 0.0)).astype(np.float32)          # (T, 1782)
        # Store total log1p(promo) per day (known for d <= t0 + 16)
        p_3d = cache.promo_mat.reshape(T, N_STORES, N_FAMILIES)
        st_p = np.log1p(p_3d.sum(axis=2)).astype(np.float32)                    # (T, 54)
        self.store_log_promo = np.repeat(st_p, N_FAMILIES, axis=1)              # (T, 1782)

        # Transactions (strictly <= t0 only!)
        self.tx_log_rep = np.repeat(cache.tx_log_mat, N_FAMILIES, axis=1).astype(np.float32)    # (T, 1782)

        # Deterministic daily calendar tensors (T, C)
        cal = cache.cal_features
        dow = cal["dow"].astype(np.int64)
        dow_oh = np.eye(7, dtype=np.float32)[dow]                               # (T, 7)
        _, d2me, _ = _compute_dom_buckets(cache.dates)
        is_d2me1 = (d2me == 1.0).astype(np.float32)
        self.cal_hist = np.concatenate([
            dow_oh,
            cal["is_month_end"][:, None],
            is_d2me1[:, None],
            cal["is_dom_1"][:, None],
            cal["is_payday_15"][:, None],
            cal["sin_1"][:, None],
            cal["cos_1"][:, None],
        ], axis=1).astype(np.float32)                                           # (T, 13)

        self.cal_fut = np.concatenate([
            dow_oh,
            cal["is_month_end"][:, None],
            is_d2me1[:, None],
            cal["is_dom_1"][:, None],
            cal["is_dom_2"][:, None],
            cal["is_payday_15"][:, None],
            (cal["days_since_payday"] / 15.0)[:, None],
            (cal["days_to_payday"] / 15.0)[:, None],
            cal["sin_1"][:, None],
            cal["cos_1"][:, None],
        ], axis=1).astype(np.float32)                                           # (T, 16)

        # Holiday channels per (T, 54) -> (T, 1782)
        # HOL_FEATURE_NAMES indices: 3=transfer, 4=additional, 7=work_day, 9=effective, 11=prev1d, 12=next1d
        self.hol_hist = np.repeat(cache.hol_feats[:, :, [9, 4]], N_FAMILIES, axis=1).astype(np.float32)              # (T, 1782, 2)
        self.hol_fut = np.repeat(cache.hol_feats[:, :, [9, 3, 4, 7, 11, 12]], N_FAMILIES, axis=1).astype(np.float32) # (T, 1782, 6)

        # Static entity indices (1782,)
        self.store_idx = cache.series_store_idx.astype(np.int64)
        self.fam_idx = cache.series_fam_idx.astype(np.int64)
        uniq_c = sorted(np.unique(cache.series_cluster).tolist())
        c_map = {c: i for i, c in enumerate(uniq_c)}
        self.cluster_idx = np.array([c_map[int(c)] for c in cache.series_cluster], dtype=np.int64)
        self.type_idx = cache.series_type_idx.astype(np.int64)
        self.state_idx = cache.series_state_idx.astype(np.int64)
        self.n_clusters = len(uniq_c)
        self.n_types = int(self.type_idx.max()) + 1
        self.n_states = int(self.state_idx.max()) + 1

        # Precompute strictly causal running 28d open mean & 28d promo mean at every origin i0 (depends ONLY on <= i0!)
        self.mean_28d = np.zeros((T, N_SERIES), dtype=np.float32)
        self.promo_28d = np.zeros((T, N_SERIES), dtype=np.float32)
        self.tx_28d = np.zeros((T, N_SERIES), dtype=np.float32)
        self.ever_open = np.zeros((T, N_SERIES), dtype=bool)

        valid_z = ~np.isnan(self.log_open)
        z_zero = np.where(valid_z, self.log_open, 0.0).astype(np.float64)
        z_cs = np.vstack([np.zeros((1, N_SERIES)), np.cumsum(z_zero, axis=0)])
        vc_cs = np.vstack([np.zeros((1, N_SERIES)), np.cumsum(valid_z.astype(np.float64), axis=0)])

        p_cs = np.vstack([np.zeros((1, N_SERIES)), np.cumsum(self.log_promo.astype(np.float64), axis=0)])

        valid_tx = ~np.isnan(self.tx_log_rep)
        tx_zero = np.where(valid_tx, self.tx_log_rep, 0.0).astype(np.float64)
        tx_cs = np.vstack([np.zeros((1, N_SERIES)), np.cumsum(tx_zero, axis=0)])
        txc_cs = np.vstack([np.zeros((1, N_SERIES)), np.cumsum(valid_tx.astype(np.float64), axis=0)])

        open_any = np.cumsum(self.open_rep > 0.5, axis=0) > 0
        self.ever_open = open_any

        for i in range(T):
            lo28 = max(0, i - 27)
            lo91 = max(0, i - 90)
            c28 = vc_cs[i + 1] - vc_cs[lo28]
            m28 = np.where(c28 > 0, (z_cs[i + 1] - z_cs[lo28]) / np.maximum(c28, 1.0), np.nan)
            c91 = vc_cs[i + 1] - vc_cs[lo91]
            m91 = np.where(c91 > 0, (z_cs[i + 1] - z_cs[lo91]) / np.maximum(c91, 1.0), 0.0)
            self.mean_28d[i] = np.where(np.isfinite(m28), m28, m91).astype(np.float32)
            self.promo_28d[i] = ((p_cs[i + 1] - p_cs[lo28]) / float(i + 1 - lo28)).astype(np.float32)
            tc28 = txc_cs[i + 1] - txc_cs[lo28]
            self.tx_28d[i] = np.where(tc28 > 0, (tx_cs[i + 1] - tx_cs[lo28]) / np.maximum(tc28, 1.0), 0.0).astype(np.float32)

    def extract_origin_tensors(self, i0: int, include_target: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Strictly causal tensor extraction for all 1,782 series at origin index i0.

        Returns:
          x_hist: (1782, 20, 112) float32
          x_fut : (1782, 16, 28)  float32
          base  : (1782,)         float32 (causal mean_28d <= i0)
          y_true: (1782, 16) or None
          y_mask: (1782, 16) bool or None
        """
        assert i0 >= 395, f"i0={i0} too small for YoY + 112d history"
        base = self.mean_28d[i0]                                                # (1782,)
        p28 = self.promo_28d[i0]                                                # (1782,)
        tx28 = self.tx_28d[i0]                                                  # (1782,)

        # History window: [i0 - HIST_LEN + 1 .. i0] strictly <= i0
        h_lo = i0 - HIST_LEN + 1
        h_hi = i0 + 1
        z_win = self.log_open[h_lo:h_hi]                                        # (112, 1782)
        z_res = np.where(np.isnan(z_win), 0.0, z_win - base[None, :]).astype(np.float32)
        op_win = self.open_rep[h_lo:h_hi]                                       # (112, 1782)
        zr_win = self.is_zero[h_lo:h_hi]                                        # (112, 1782)
        pr_win = (self.log_promo[h_lo:h_hi] / 4.0).astype(np.float32)           # (112, 1782)
        tx_win = self.tx_log_rep[h_lo:h_hi]
        tx_c = np.where(np.isnan(tx_win), 0.0, tx_win - tx28[None, :]).astype(np.float32)
        hol_h = self.hol_hist[h_lo:h_hi]                                        # (112, 1782, 2)
        cal_h = np.broadcast_to(self.cal_hist[h_lo:h_hi, None, :], (HIST_LEN, N_SERIES, 13))

        # Assemble (112, 1782, 20) -> transpose to (1782, 20, 112)
        hist_cat = np.concatenate([
            z_res[:, :, None],
            op_win[:, :, None],
            zr_win[:, :, None],
            pr_win[:, :, None],
            tx_c[:, :, None],
            hol_h,
            cal_h,
        ], axis=2)
        x_hist = np.transpose(hist_cat, (1, 2, 0)).astype(np.float32)           # (1782, 20, 112)

        # Future window: [i0 + 1 .. i0 + 16] strictly <= i0 + 16
        f_lo = i0 + 1
        f_hi = i0 + HORIZON + 1
        pr_fut = (self.log_promo[f_lo:f_hi] / 4.0).astype(np.float32)           # (16, 1782)
        pr_diff = ((self.log_promo[f_lo:f_hi] - p28[None, :]) / 4.0).astype(np.float32)
        is_pr = (self.log_promo[f_lo:f_hi] > 0.0).astype(np.float32)
        st_pr = (self.store_log_promo[f_lo:f_hi] / 6.0).astype(np.float32)
        hol_f = self.hol_fut[f_lo:f_hi]                                         # (16, 1782, 6)
        cal_f = np.broadcast_to(self.cal_fut[f_lo:f_hi, None, :], (HORIZON, N_SERIES, 16))

        # Strictly causal hierarchical YoY lift (d - 364 +- 7 <= i0 - 341)
        yoy_base = self.mean_28d[i0 - 364]                                      # (1782,)
        yoy_lift = np.empty((HORIZON, N_SERIES), dtype=np.float32)
        log_hist = self.log_open[: i0 + 1]
        for hi in range(HORIZON):
            idx_y = i0 + hi + 1 - 364
            w15 = _nanmean_safe(log_hist[idx_y - 7 : idx_y + 8], axis=0)
            sl = (w15 - yoy_base).astype(np.float32)
            sf = _group_mean(sl, self.cache.state_fam_ids, self.cache.n_state_fam)
            fm = _group_mean(sl, self.cache.series_fam_idx, N_FAMILIES)
            hl = np.where(~np.isnan(sl), sl, np.where(~np.isnan(sf), sf, np.where(~np.isnan(fm), fm, 0.0)))
            yoy_lift[hi] = np.clip(hl, -3.0, 3.0).astype(np.float32)

        base_scaled = np.broadcast_to((base / 5.0)[None, :], (HORIZON, N_SERIES))

        # Assemble (16, 1782, 28) -> transpose to (1782, 16, 28)
        fut_cat = np.concatenate([
            pr_fut[:, :, None],
            pr_diff[:, :, None],
            is_pr[:, :, None],
            st_pr[:, :, None],
            hol_f,
            cal_f,
            yoy_lift[:, :, None],
            base_scaled[:, :, None],
        ], axis=2)
        x_fut = np.transpose(fut_cat, (1, 0, 2)).astype(np.float32)             # (1782, 16, 28)

        if not include_target:
            return x_hist, x_fut, base, None, None

        raw_y = self.raw_sales[f_lo:f_hi]                                       # (16, 1782)
        y_true = np.log1p(np.maximum(np.nan_to_num(raw_y, nan=0.0), 0.0)).T.astype(np.float32)  # (1782, 16)
        y_mask = ((self.open_rep[f_lo:f_hi] > 0.5) & (~np.isnan(raw_y))).T      # (1782, 16)
        return x_hist, x_fut, base, y_true, y_mask


class GatedDilatedBlock(nn.Module):
    """Causal WaveNet-lite gated residual block with LayerNorm & dropout."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.pad = 2 * dilation  # kernel_size=3 causal left padding
        self.conv_f = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv_g = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.proj_res = nn.Conv1d(channels, channels, kernel_size=1)
        self.proj_skip = nn.Conv1d(channels, channels, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xp = F.pad(x, (self.pad, 0))
        h = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        h = self.drop(h)
        res = self.norm(x + self.proj_res(h))
        skip = self.proj_skip(h)
        return res, skip


class StoreSalesWaveNet(nn.Module):
    """Direct 16-day multi-output WaveNet-lite + Entity Embeddings + Future Exogenous Head."""

    def __init__(self, n_clusters: int, n_types: int, n_states: int, hidden: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.emb_store = nn.Embedding(N_STORES, 12)
        self.emb_fam = nn.Embedding(N_FAMILIES, 16)
        self.emb_cluster = nn.Embedding(n_clusters, 6)
        self.emb_type = nn.Embedding(n_types, 4)
        self.emb_state = nn.Embedding(n_states, 6)
        self.emb_h = nn.Embedding(HORIZON, 12)
        emb_dim = 12 + 16 + 6 + 4 + 6  # 44

        self.in_conv = nn.Conv1d(20, hidden, kernel_size=1)
        self.blocks = nn.ModuleList([GatedDilatedBlock(hidden, d, dropout=dropout) for d in (1, 2, 4, 8, 16, 32)])

        # Multi-scale context: last step + mean(last 7d) + mean(last 28d) + entity embeddings
        self.ctx_proj = nn.Sequential(
            nn.Linear(hidden * 3 + emb_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Future temporal refinement across the 16-day horizon (allows adjacent promo/holiday days to interact)
        fut_in_dim = 128 + 28 + 12  # 168
        self.fut_conv1 = nn.Conv1d(fut_in_dim, 128, kernel_size=3, padding=1)
        self.fut_norm1 = nn.GroupNorm(8, 128)
        self.fut_conv2 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.fut_norm2 = nn.GroupNorm(8, 64)
        self.fut_drop = nn.Dropout(dropout)
        self.head = nn.Linear(64, 1)

    def forward(
        self,
        x_hist: torch.Tensor,
        x_fut: torch.Tensor,
        s_idx: torch.Tensor,
        f_idx: torch.Tensor,
        c_idx: torch.Tensor,
        t_idx: torch.Tensor,
        st_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_conv(x_hist)
        skip_sum = torch.zeros_like(h)
        for blk in self.blocks:
            h, sk = blk(h)
            skip_sum = skip_sum + sk
        sk_act = F.gelu(skip_sum)
        ctx_last = sk_act[:, :, -1]
        ctx_7 = sk_act[:, :, -7:].mean(dim=2)
        ctx_28 = sk_act[:, :, -28:].mean(dim=2)

        emb = torch.cat([
            self.emb_store(s_idx),
            self.emb_fam(f_idx),
            self.emb_cluster(c_idx),
            self.emb_type(t_idx),
            self.emb_state(st_idx),
        ], dim=-1)
        ctx = self.ctx_proj(torch.cat([ctx_last, ctx_7, ctx_28, emb], dim=-1))  # (B, 128)

        B = x_hist.shape[0]
        ctx_rep = ctx.unsqueeze(1).expand(B, HORIZON, -1)
        h_ids = torch.arange(HORIZON, device=x_hist.device).unsqueeze(0).expand(B, HORIZON)
        h_emb = self.emb_h(h_ids)
        fut_cat = torch.cat([ctx_rep, x_fut, h_emb], dim=-1).transpose(1, 2)    # (B, 168, 16)

        z = self.fut_drop(F.gelu(self.fut_norm1(self.fut_conv1(fut_cat))))
        z = self.fut_drop(F.gelu(self.fut_norm2(self.fut_conv2(z))))            # (B, 64, 16)
        delta = self.head(z.transpose(1, 2)).squeeze(-1)                        # (B, 16)
        return delta


def run_neural_leakage_canary(cache: PanelCache) -> None:
    """Verify WaveNet tensors for eval(t0) are bit-identical under future mutation."""
    origin = "2017-03-15"
    i0 = cache.date_to_idx[pd.Timestamp(origin)]
    p_clean = NeuralPanelPrecomp(cache)
    xh0, xf0, b0, _, _ = p_clean.extract_origin_tensors(i0, include_target=False)

    c_mut = cache.clone()
    rng = np.random.default_rng(999)
    c_mut.raw_sales_mat[i0 + 1 :] = rng.uniform(0.0, 50000.0, size=c_mut.raw_sales_mat[i0 + 1 :].shape).astype(np.float32)
    recompute_derived_cache_fields(c_mut)
    c_mut.tx_log_mat[i0 + 1 :] = rng.uniform(0.0, 12.0, size=c_mut.tx_log_mat[i0 + 1 :].shape).astype(np.float32)
    c_mut.promo_mat[i0 + HORIZON + 1 :] = rng.uniform(0.0, 500.0, size=c_mut.promo_mat[i0 + HORIZON + 1 :].shape).astype(np.float32)

    p_mut = NeuralPanelPrecomp(c_mut)
    xh1, xf1, b1, _, _ = p_mut.extract_origin_tensors(i0, include_target=False)
    assert np.array_equal(xh0, xh1, equal_nan=True), "LEAKAGE in WaveNet x_hist!"
    assert np.array_equal(xf0, xf1, equal_nan=True), "LEAKAGE in WaveNet x_fut!"
    assert np.array_equal(b0, b1, equal_nan=True), "LEAKAGE in WaveNet base!"
    assert np.isfinite(xh0).all() and np.isfinite(xf0).all() and np.isfinite(b0).all(), "Non-finite values in WaveNet inputs!"
    print("[PASS] WaveNet-lite causal leakage canary PASSED (bit-identical, 100% finite)", flush=True)


def build_training_bank(
    pre: NeuralPanelPrecomp,
    eval_origin: str,
    train_start: str = "2015-07-01",
    origin_stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-extract strictly causal daily/stride-2 origin windows into compact contiguous RAM arrays.

    With origin_stride=2 across 2015-07-01..t0-16 (~200-380 origins -> ~350k-670k series-windows,
    keep only active ever-open series), fits comfortably in ~4-8 GB RAM on 64 GB node and gives
    3.5x denser temporal augmentation than GBDT's stride=7!
    """
    eval_t0 = pd.Timestamp(eval_origin)
    start_dt = pd.Timestamp(train_start)
    last_t0 = eval_t0 - pd.Timedelta(days=HORIZON)
    origins = []
    cur = last_t0
    while cur >= start_dt:
        origins.append(pre.cache.date_to_idx[cur])
        cur -= pd.Timedelta(days=origin_stride)
    origins.reverse()

    xh_list, xf_list, b_list, y_list, m_list, ser_list = [], [], [], [], [], []
    for i0 in origins:
        xh, xf, b, yt, ym = pre.extract_origin_tensors(i0, include_target=True)
        # Keep series with >=1 valid target day in h=1..16
        keep = ym.any(axis=1)
        xh_list.append(xh[keep])
        xf_list.append(xf[keep])
        b_list.append(b[keep])
        y_list.append(yt[keep])
        m_list.append(ym[keep])
        ser_list.append(np.where(keep)[0].astype(np.int16))

    return (
        np.concatenate(xh_list, axis=0).astype(np.float16),
        np.concatenate(xf_list, axis=0).astype(np.float16),
        np.concatenate(b_list, axis=0).astype(np.float32),
        np.concatenate(y_list, axis=0).astype(np.float32),
        np.concatenate(m_list, axis=0),
        np.concatenate(ser_list, axis=0),
    )


def train_one_wavenet(
    pre: NeuralPanelPrecomp,
    bank_gpu: tuple[torch.Tensor, ...],
    eval_i0: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    val_i0: int | None = None,
) -> tuple[np.ndarray, int]:
    """Train one WaveNet-lite seed on GPU-resident float16 bank with bfloat16 AMP."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    xh_g, xf_g, b_g, y_g, m_g, ser_g = bank_gpu
    N = int(b_g.shape[0])
    use_amp = device.type == "cuda"

    s_map = torch.tensor(pre.store_idx, dtype=torch.long, device=device)
    f_map = torch.tensor(pre.fam_idx, dtype=torch.long, device=device)
    c_map = torch.tensor(pre.cluster_idx, dtype=torch.long, device=device)
    t_map = torch.tensor(pre.type_idx, dtype=torch.long, device=device)
    st_map = torch.tensor(pre.state_idx, dtype=torch.long, device=device)

    model = StoreSalesWaveNet(pre.n_clusters, pre.n_types, pre.n_states, hidden=64, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    val_pack = None
    if val_i0 is not None:
        v_xh, v_xf, v_b, v_y, v_m = pre.extract_origin_tensors(val_i0, include_target=True)
        val_pack = (
            torch.tensor(v_xh, device=device),
            torch.tensor(v_xf, device=device),
            torch.tensor(v_b, device=device),
            v_y,
            v_m,
        )

    best_val = 1e9
    best_ep = epochs
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb_h = xh_g[idx]
            xb_f = xf_g[idx]
            bb = b_g[idx]
            yb = y_g[idx]
            mb = m_g[idx]
            ser = ser_g[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                delta = model(xb_h.float() if not use_amp else xb_h, xb_f.float() if not use_amp else xb_f, s_map[ser], f_map[ser], c_map[ser], t_map[ser], st_map[ser])
                pred = bb.unsqueeze(1) + delta.float()
                sq = ((pred - yb) ** 2) * mb.float()
                loss = sq.sum() / mb.float().sum().clamp(min=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if val_pack is not None:
            model.eval()
            with torch.no_grad():
                v_xh_t, v_xf_t, v_b_t, v_y_np, v_m_np = val_pack
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    v_delta = model(v_xh_t, v_xf_t, s_map, f_map, c_map, t_map, st_map)
                v_pred = torch.clamp(v_b_t.unsqueeze(1) + v_delta.float(), min=0.0).cpu().numpy()
                v_rmse = float(np.sqrt(np.mean((v_pred[v_m_np] - v_y_np[v_m_np]) ** 2)))
            if v_rmse < best_val:
                best_val = v_rmse
                best_ep = ep

    model.eval()
    e_xh, e_xf, e_b, _, _ = pre.extract_origin_tensors(eval_i0, include_target=False)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            e_delta = model(
                torch.from_numpy(e_xh).to(device),
                torch.from_numpy(e_xf).to(device),
                s_map, f_map, c_map, t_map, st_map,
            )
        e_pred = torch.clamp(torch.from_numpy(e_b).to(device).unsqueeze(1) + e_delta.float(), min=0.0).cpu().numpy()
    return e_pred.astype(np.float32), best_ep


def bank_to_device(bank_np: tuple[np.ndarray, ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    xh, xf, b, y, m, ser = bank_np
    in_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return (
        torch.from_numpy(xh).to(device=device, dtype=in_dtype),
        torch.from_numpy(xf).to(device=device, dtype=in_dtype),
        torch.from_numpy(b).to(device=device),
        torch.from_numpy(y).to(device=device),
        torch.from_numpy(m).to(device=device),
        torch.from_numpy(ser.astype(np.int64)).to(device=device),
    )


def flatten_h_series_preds(pred_ser_h: np.ndarray) -> np.ndarray:
    """Convert (1782, 16) predictions into build_origin_frame order (16 x 1782 = 28,512)."""
    return pred_ser_h.T.reshape(HORIZON * N_SERIES).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Fast single-origin probe on tune_03 seed 42")
    parser.add_argument("--epochs", type=int, default=0, help="Fixed epochs (0 = calibrate on tune inner holdouts)")
    parser.add_argument("--stride", type=int, default=2, help="Daily origin sampling stride for NN bank")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WaveNet] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t0 = time.perf_counter()
    raw = load_raw_data()
    cache = build_panel_cache(raw)
    run_neural_leakage_canary(cache)
    pre = NeuralPanelPrecomp(cache)
    tune_folds = load_folds(tiers=["tune"])
    all_folds = load_folds(tiers=["tune", "conf"])

    if args.epochs > 0:
        fixed_epochs = args.epochs
    else:
        best_eps = []
        for _, frow in tune_folds.iterrows():
            t0_in = (pd.Timestamp(frow["origin_date"]) - pd.Timedelta(days=16)).strftime("%Y-%m-%d")
            i0_in = cache.date_to_idx[pd.Timestamp(t0_in)]
            bank_in_np = build_training_bank(pre, t0_in, origin_stride=args.stride)
            bank_in_g = bank_to_device(bank_in_np, device)
            del bank_in_np
            _, bep = train_one_wavenet(
                pre, bank_in_g, i0_in, seed=42, epochs=20, batch_size=args.batch_size, lr=args.lr, device=device, val_i0=i0_in
            )
            best_eps.append(bep)
            print(f"  [WaveNet cal] {frow['fold_id']} inner={t0_in} -> best_epoch={bep}", flush=True)
            del bank_in_g
            if device.type == "cuda":
                torch.cuda.empty_cache()
        fixed_epochs = max(10, min(int(round(float(np.mean(best_eps)))), 22))
        print(f"  [WaveNet cal] Fixed epochs={fixed_epochs} (from {best_eps})", flush=True)

    if args.probe:
        origin = "2017-07-14"
        i0 = cache.date_to_idx[pd.Timestamp(origin)]
        bank_np = build_training_bank(pre, origin, origin_stride=args.stride)
        bank_g = bank_to_device(bank_np, device)
        del bank_np
        pred_sh, _ = train_one_wavenet(pre, bank_g, i0, seed=42, epochs=fixed_epochs, batch_size=args.batch_size, lr=args.lr, device=device)
        del bank_g
        pred_flat = flatten_h_series_preds(pred_sh)
        ev_df = build_origin_frame(cache, origin, include_target=True)
        unopened = get_unopened_stores_at_origin(cache, origin)
        if unopened:
            pred_flat[ev_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
        masks = build_eval_masks(ev_df, "tune_03", unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_flat[masks["clean_mask"]])
        print(f"[WaveNet PROBE] tune_03 seed=42 epochs={fixed_epochs} RMSLE={sc:.5f} wall={time.perf_counter()-t0:.1f}s", flush=True)
        return

    oof_parts = []
    for _, frow in all_folds.iterrows():
        origin = str(frow["origin_date"])
        fid = str(frow["fold_id"])
        seeds = [42] if str(frow["tier"]) == "tune" else SEEDS_5
        t_f = time.perf_counter()
        i0 = cache.date_to_idx[pd.Timestamp(origin)]
        bank_np = build_training_bank(pre, origin, origin_stride=args.stride)
        bank_g = bank_to_device(bank_np, device)
        del bank_np
        preds_acc = np.zeros((N_SERIES, HORIZON), dtype=np.float64)
        for sd in seeds:
            p_sh, _ = train_one_wavenet(pre, bank_g, i0, seed=sd, epochs=fixed_epochs, batch_size=args.batch_size, lr=args.lr, device=device)
            preds_acc += p_sh
        pred_flat = flatten_h_series_preds((preds_acc / len(seeds)).astype(np.float32))
        del bank_g
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ev_df = build_origin_frame(cache, origin, include_target=True)
        unopened = get_unopened_stores_at_origin(cache, origin)
        if unopened:
            pred_flat[ev_df["store_nbr"].isin(unopened).to_numpy()] = 0.0
        masks = build_eval_masks(ev_df, fid, unopened)
        sc = compute_rmse_log(ev_df.loc[masks["clean_mask"], "true_log"], pred_flat[masks["clean_mask"]])
        print(f"  [WaveNet] {fid} ({origin}, n_seeds={len(seeds)}) -> clean={sc:.5f} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        oof_parts.append(pd.DataFrame({
            "fold_id": fid,
            "tier": str(frow["tier"]),
            "id": ev_df["id"].to_numpy(dtype=np.int64),
            "date": ev_df["date"].to_numpy(),
            "store_nbr": ev_df["store_nbr"].to_numpy(dtype=np.int16),
            "family": [cache.families[i] for i in ev_df["family_idx"].to_numpy()],
            "pred_log": pred_flat,
            "true_log": ev_df["true_log"].to_numpy(dtype=np.float32),
            "clean_mask": masks["clean_mask"],
            "active_clean_mask": masks["active_clean_mask"],
        }))

    # Test predictions (5 seeds)
    test_i0 = cache.date_to_idx[pd.Timestamp("2017-08-15")]
    test_bank_np = build_training_bank(pre, "2017-08-15", origin_stride=args.stride)
    test_bank_g = bank_to_device(test_bank_np, device)
    del test_bank_np
    t_acc = np.zeros((N_SERIES, HORIZON), dtype=np.float64)
    for sd in SEEDS_5:
        p_sh, _ = train_one_wavenet(pre, test_bank_g, test_i0, seed=sd, epochs=fixed_epochs, batch_size=args.batch_size, lr=args.lr, device=device)
        t_acc += p_sh
    del test_bank_g
    if device.type == "cuda":
        torch.cuda.empty_cache()
    test_pred_log = flatten_h_series_preds((t_acc / len(SEEDS_5)).astype(np.float32))
    test_ev = build_origin_frame(cache, "2017-08-15", include_target=False)
    dt = time.perf_counter() - t0
    peak_mb = get_peak_ram_mb()

    ref_id = "xgb_v0_5seed" if (PREDS_DIR / "xgb_v0_5seed.npz").exists() else "xgb_v0"
    ref_oof, _, _, _ = load_prediction_archive(ref_id)
    oof_df = pd.concat(oof_parts, ignore_index=True)
    summary = summarize_oof(oof_df, ref_oof_df=ref_oof)
    # Check pred_diff_std vs ref
    ref_c = ref_oof[(ref_oof["tier"] == "conf") & ref_oof["clean_mask"]]["pred_log"].to_numpy(dtype=np.float64)
    cur_c = oof_df[(oof_df["tier"] == "conf") & oof_df["clean_mask"]]["pred_log"].to_numpy(dtype=np.float64)
    pdiff = float(np.std(cur_c - ref_c))

    save_prediction_archive(
        "wavenet_1dcnn",
        oof_df,
        test_ev["id"].to_numpy(dtype=np.int64),
        test_pred_log,
        SEEDS_5,
        {
            "model": "torch_wavenet_1dcnn",
            "hist_len": HIST_LEN,
            "epochs": fixed_epochs,
            "origin_stride": args.stride,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seeds": SEEDS_5,
        },
    )
    log_experiment({
        "run_id": "wavenet_1dcnn",
        "model_family": "torch_wavenet_1dcnn",
        "feature_set": "seq_112d_res28",
        "train_window": f"2015-07-01..t0 (stride={args.stride})",
        "seeds": "42 (tune) / 101..505 (conf,test)",
        **summary,
        "runtime_sec": round(dt, 2),
        "peak_ram_mb": peak_mb,
        "decision": "KEEP_FAMILY_E",
        "notes": f"WaveNet-lite 112d->16d, epochs={fixed_epochs}, pred_diff_std={pdiff:.4f} (ref={ref_id})",
    }, log_path=REPORTS_DIR / "experiment_log_wavenet.csv")
    print(f"=> wavenet_1dcnn DONE: conf_clean={summary['conf_clean_rmsle']:.5f} (d={summary['delta_vs_ref']:+.5f}, 2017={summary['conf_2017_rmsle']:.5f}, pdiff={pdiff:.4f})", flush=True)


if __name__ == "__main__":
    main()
