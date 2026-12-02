"""Full-grid (192x288) Family C (Spatial-EOF KernelRidge) evaluation & OOM-safe pipeline on Speed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from climx_emu.models.family_c_eof import FamilyCSpatialEOFEmulator
from run_full_famA_v2 import run_full_emulator_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forcing-mode", type=str, default="ghg2")
    parser.add_argument("--n-eofs", type=int, default=24)
    parser.add_argument("--rbf-weight", type=float, default=0.0)
    parser.add_argument("--ridge-alpha", type=float, default=20.0)
    parser.add_argument("--precip-mode", type=str, default="P2")
    parser.add_argument("--pool-mode", type=str, default="temp_weighted")
    parser.add_argument("--temp-kernel-sigma", type=float, default=0.8)
    parser.add_argument("--sampling-mode", type=str, default="stratified")
    parser.add_argument("--m-max", type=int, default=60)
    args = parser.parse_args()

    def _builder(lats: np.ndarray) -> FamilyCSpatialEOFEmulator:
        return FamilyCSpatialEOFEmulator(
            lats=lats,
            n_eofs=args.n_eofs,
            ridge_alpha=args.ridge_alpha,
            rbf_weight=args.rbf_weight,
            forcing_mode=args.forcing_mode,
            precip_mode=args.precip_mode,
            pool_mode=args.pool_mode,
            pool_min_year=1950,
            temp_kernel_sigma=args.temp_kernel_sigma,
            sampling_mode=args.sampling_mode,
        )

    notes = (
        f"forcing={args.forcing_mode}, n_eofs={args.n_eofs}, rbf_w={args.rbf_weight}, "
        f"alpha={args.ridge_alpha}, sigma={args.temp_kernel_sigma}, sampling={args.sampling_mode}"
    )
    run_full_emulator_pipeline(_builder, "famC", "FamilyC_EOF", notes=notes, m_max=args.m_max)


if __name__ == "__main__":
    main()
