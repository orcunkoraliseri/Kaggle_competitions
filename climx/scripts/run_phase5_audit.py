"""Phase 5 independent audit: MIT reproducibility, zero-leakage checks, metric/index parity, and submission verification."""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path

from climx_emu.cv import LOSO_FOLDS
from climx_emu.indices import compute_historical_thresholds
from climx_emu.verify_submission import verify_main_submission, verify_uq_submission


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-parquet", type=str, default=None)
    parser.add_argument("--uq-parquet", type=str, default=None)
    parser.add_argument("--smoke", action="store_true", help="Audit smoke parquets when full submissions are not local yet.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    report: dict = {"checks": {}, "passed": True}

    def _record(name: str, ok: bool, detail: object) -> None:
        report["checks"][name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            report["passed"] = False

    # 1. License & dependency hygiene
    lic_text = (root / "LICENSE").read_text(encoding="utf-8") if (root / "LICENSE").exists() else ""
    has_mit = "MIT License" in lic_text and "Permission is hereby granted, free of charge" in lic_text
    has_pyproj = (root / "pyproject.toml").exists()
    has_uvlock = (root / "uv.lock").exists()
    gi_text = (root / ".gitignore").read_text(encoding="utf-8") if (root / ".gitignore").exists() else ""
    gi_ok = all(pat in gi_text for pat in ("*.parquet", "*.nc", "data/", "submissions/"))

    tracked_large: list[str] = []
    if (root / ".git").exists():
        ls_out = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
        tracked_large = [f for f in ls_out if f.endswith((".nc", ".zip", ".parquet", ".npy"))]

    _record(
        "mit_and_repo_hygiene",
        has_mit and has_pyproj and has_uvlock and gi_ok and len(tracked_large) == 0,
        {
            "mit_license": has_mit,
            "pyproject_toml": has_pyproj,
            "uv_lock": has_uvlock,
            "gitignore_rules": gi_ok,
            "tracked_binary_count": len(tracked_large),
        },
    )

    # 2. Zero-leakage structural assertions
    loso_train_all = {s for f in LOSO_FOLDS for s in f.train_scenarios}
    loso_val_all = {f.val_scenario for f in LOSO_FOLDS}
    no_test_in_loso = ("ssp245" not in loso_train_all) and ("ssp245" not in loso_val_all)
    thresh_src = inspect.getsource(compute_historical_thresholds)
    thresh_61_90 = "1961-01-01" in thresh_src and ("1990-12-30" in thresh_src or "1990-12-31" in thresh_src)
    _record(
        "zero_leakage_structure",
        no_test_in_loso and thresh_61_90,
        {
            "loso_train_scenarios": sorted(loso_train_all),
            "loso_val_scenarios": sorted(loso_val_all),
            "thresholds_strictly_1961_1990": thresh_61_90,
        },
    )

    # 3. Full xclim + rnNSE + crps_nNSE parity test
    parity_proc = subprocess.run(
        [sys.executable, "-u", str(root / "scripts" / "test_parity.py")],
        cwd=root,
        capture_output=True,
        text=True,
    )
    parity_ok = parity_proc.returncode == 0 and "ALL PARITY TESTS PASSED" in parity_proc.stdout
    _record(
        "index_and_metric_parity",
        parity_ok,
        {
            "returncode": parity_proc.returncode,
            "stdout_tail": parity_proc.stdout.strip().splitlines()[-6:],
            "stderr_tail": parity_proc.stderr.strip().splitlines()[-4:],
        },
    )

    # 4. Main & UQ Parquet submission verification
    if args.main_parquet:
        main_p = root / args.main_parquet if not Path(args.main_parquet).is_absolute() else Path(args.main_parquet)
    elif args.smoke:
        main_p = root / "submissions" / "smoke_main_famA_lite.parquet"
    else:
        main_p = root / "submissions" / "full_main_final_M100.parquet"

    if args.uq_parquet:
        uq_p = root / args.uq_parquet if not Path(args.uq_parquet).is_absolute() else Path(args.uq_parquet)
    elif args.smoke:
        uq_p = root / "submissions" / "smoke_uq_famA_lite.parquet"
    else:
        uq_p = root / "submissions" / "full_uq_final_M100.parquet"

    if main_p.exists():
        try:
            main_res = verify_main_submission(main_p)
            main_ok = main_res.get("rows") == 4755456 and main_res.get("cols") == 16
        except Exception as exc:
            main_res = {"error": repr(exc)}
            main_ok = False
    else:
        main_res = {"error": f"Missing {main_p}"}
        main_ok = False

    if uq_p.exists():
        try:
            uq_res = verify_uq_submission(uq_p)
            uq_ok = uq_res.get("rows") == 4755456 and uq_res.get("cols") == 139
        except Exception as exc:
            uq_res = {"error": repr(exc)}
            uq_ok = False
    else:
        uq_res = {"error": f"Missing {uq_p}"}
        uq_ok = False

    _record("main_submission_schema", main_ok, main_res)
    _record("uq_submission_schema", uq_ok, uq_res)

    out_name = "phase5_smoke_audit_report.json" if args.smoke else "phase5_audit_report.json"
    out_path = root / "reports" / out_name
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 5 audit ({out_name}) passed={report['passed']}: saved {out_path}", flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
