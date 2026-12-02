"""Local smoke test for FamilyBResUNet on 12x18 lite and synthetic 192x288 grids (forward, backward, invariants)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from climx_emu.metrics import _load_official_constants
from climx_emu.models.family_b_unet import FamilyBResUNetEmulator, PeriodicResUNet


def main() -> None:
    mask_full, _, full_lat, full_lon = _load_official_constants()
    # 1. Shape & backward pass check at full 192x288 resolution
    net = PeriodicResUNet(in_ch=28, cond_dim=6, base_ch=32)
    x = torch.randn(2, 28, 192, 288)
    c = torch.randn(2, 6)
    y = net(x, c)
    assert y.shape == (2, 23, 192, 288), f"Unexpected output shape: {y.shape}"
    y.mean().backward()
    print(f"Full 192x288 PeriodicResUNet forward/backward PASS, params={sum(p.numel() for p in net.parameters()):,}")

    # 2. End-to-end 2-epoch CPU fit/predict smoke on lite 12x18 grid
    nlat, nlon = 12, 18
    lats = np.linspace(-82.5, 82.5, nlat)
    lons = np.linspace(10.0, 350.0, nlon)
    ar6_lite = np.ones((nlat, nlon), dtype=np.int16)

    def _fake_sc(name: str, ny: int) -> dict:
        return {
            "name": name,
            "rf_years": np.arange(1850, 1850 + ny, dtype=np.int32),
            "rf": {
                "f_fast_4yr": np.linspace(0.0, 4.0, ny),
                "f_slow_60yr": np.linspace(0.0, 2.0, ny),
                "f_ch4": np.linspace(0.0, 0.5, ny),
                "f_n2o": np.linspace(0.0, 0.2, ny),
            },
            "qdm_stats": {
                "tas_q5": np.sort(np.random.randn(ny, 12, 5, nlat, nlon).astype(np.float32), axis=2),
                "tasmax_q5": np.sort(np.random.randn(ny, 12, 5, nlat, nlon).astype(np.float32), axis=2) + 2.0,
                "tasmin_q5": np.sort(np.random.randn(ny, 12, 5, nlat, nlon).astype(np.float32), axis=2) - 2.0,
                "huss_mean": np.zeros((ny, 12, nlat, nlon), dtype=np.float32),
                "huss_logstd": np.full((ny, 12, nlat, nlon), -1.0, dtype=np.float32),
                "psl_mean": np.zeros((ny, 12, nlat, nlon), dtype=np.float32),
                "psl_logstd": np.full((ny, 12, nlat, nlon), 5.0, dtype=np.float32),
                "sfcWind_mean": np.zeros((ny, 12, nlat, nlon), dtype=np.float32),
                "sfcWind_logstd": np.full((ny, 12, nlat, nlon), 0.2, dtype=np.float32),
                "pr_logmean": np.zeros((ny, 12, nlat, nlon), dtype=np.float32),
                "pr_logp95": np.ones((ny, 12, nlat, nlon), dtype=np.float32),
            },
        }

    tr = [_fake_sc("hist", 165), _fake_sc("ssp126", 86)]
    emu = FamilyBResUNetEmulator(lats, lons, ar6_lite, base_ch=16, epochs=2, batch_size=32, device="cpu").fit(tr)
    pred = emu.predict_for_forcing(_fake_sc("ssp245", 86)["rf"])
    for v in ("tas_q5", "tasmax_q5", "tasmin_q5"):
        diffs = np.diff(pred[v], axis=2)
        assert np.all(diffs > 0), f"Quantile monotonicity violated in {v}"
    assert np.isfinite(pred["pr_mean"]).all() and pred["pr_mean"].min() > 0
    print("FamilyBResUNetEmulator fit/predict/monotonicity smoke PASS!")


if __name__ == "__main__":
    main()
