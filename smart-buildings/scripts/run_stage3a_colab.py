"""Host orchestrator to execute Stage 3A diagnostics and oracle on Google Colab CLI.

Run this script from a standard non-proxied macOS Terminal (outside any IDE
sandbox proxy that blocks WebSockets). Builds a minimal `tune_fast`-only bundle
(zero `conf`/`audit` leakage), runs `scripts/diagnose_v3_headroom.py` and
`scripts/oracle_v3_surrogate.py` on a Colab `--high-mem` CPU VM, downloads the
4 summary artifacts into `reports/v3_diagnostics/`, and always stops the session
in a `finally` block so zero idle Compute Units are burned.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TUNE_FAST_SCENARIOS = (
    "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
    "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
    "data/raw/smart_buildings/training_scenarios/building_train_5/denver_3",
    "data/raw/smart_buildings/training_scenarios/building_train_5/singapore_4",
    "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1",
    "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8",
)
WEATHER_CSVS = (
    "data/raw/smart_buildings/weather/csv/atlanta.csv",
    "data/raw/smart_buildings/weather/csv/denver.csv",
    "data/raw/smart_buildings/weather/csv/fairbanks.csv",
    "data/raw/smart_buildings/weather/csv/phoenix.csv",
    "data/raw/smart_buildings/weather/csv/singapore.csv",
)
OUTPUT_FILES = (
    "v2_cooling_and_residual_audit.json",
    "v2_cooling_and_residual_audit.md",
    "v3_multistep_oracle_bound.json",
    "v3_multistep_oracle_bound.md",
)


def _resolve_colab_bin() -> str:
    """Locate the `google-colab-cli` executable on PATH or `~/.local/bin`."""
    found = shutil.which("colab")
    if found:
        return found
    candidate = pathlib.Path.home() / ".local" / "bin" / "colab"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(
        "Could not find `colab` CLI. Install via `uv tool install google-colab-cli`."
    )


def _run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a host subprocess and stream output on failure."""
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        msg = f"Command failed ({proc.returncode}): {' '.join(cmd)}"
        if proc.stdout:
            msg += f"\nSTDOUT:\n{proc.stdout}"
        if proc.stderr:
            msg += f"\nSTDERR:\n{proc.stderr}"
        raise RuntimeError(msg)
    return proc


def _parse_cu_balance(usage_text: str) -> float | None:
    """Extract numeric compute-unit balance from `colab usage` stdout."""
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", usage_text)
    return float(m.group(1)) if m else None


def _build_stage3a_bundle(out_tar: pathlib.Path) -> pathlib.Path:
    """Build minimal `tune_fast`-only `.tar.gz` bundle with zero `conf`/`audit`."""
    include_paths = [
        "src/sb_ctrl",
        "scripts/diagnose_v3_headroom.py",
        "scripts/oracle_v3_surrogate.py",
        "reports/folds.csv",
        "data/raw/smart_buildings/__init__.py",
        "data/raw/smart_buildings/evaluate.py",
        "data/raw/smart_buildings/baselines",
        "data/raw/smart_buildings/smart_control",
        *TUNE_FAST_SCENARIOS,
        *WEATHER_CSVS,
    ]
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            src_path = REPO_ROOT / rel
            if not src_path.exists():
                raise FileNotFoundError(f"Missing bundle input: {src_path}")
            tf.add(
                src_path,
                arcname=rel,
                filter=lambda ti: None if "__pycache__" in ti.name else ti,
            )
    return out_tar


def _render_remote_driver(steps: int, workers: int) -> str:
    """Return remote Python script executed inside the Colab VM."""
    return f"""import os
import subprocess
import sys
import time

t0 = time.perf_counter()
print("Python:", sys.version, flush=True)
n_cpus = os.cpu_count() or 4
eff_workers = min({workers}, max(1, n_cpus))
print(f"Colab CPUs={{n_cpus}}, workers={{eff_workers}}, steps={steps}", flush=True)

os.makedirs("/content/sb_stage3a", exist_ok=True)
subprocess.run(
    ["tar", "-xzf", "/content/sb_stage3a_bundle.tar.gz", "-C", "/content/sb_stage3a"],
    check=True,
)
pkgs = [
    "gin-config",
    "gymnasium",
    "protobuf",
    "holidays",
    "opencv-python-headless",
    "scipy",
    "pandas",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

r1 = subprocess.run(
    [
        sys.executable,
        "/content/sb_stage3a/scripts/diagnose_v3_headroom.py",
        "--repo-root",
        "/content/sb_stage3a",
        "--out-dir",
        "/content/sb_stage3a/out",
        "--steps",
        "{steps}",
        "--workers",
        str(eff_workers),
    ],
    check=True,
)
r2 = subprocess.run(
    [
        sys.executable,
        "/content/sb_stage3a/scripts/oracle_v3_surrogate.py",
        "--in-dir",
        "/content/sb_stage3a/out",
    ],
    check=True,
)
print(f"STAGE 3A COMPLETE in {{time.perf_counter() - t0:.1f}}s", flush=True)
"""


def main() -> None:
    """CLI entrypoint for launching Stage 3A on Google Colab CLI."""
    parser = argparse.ArgumentParser(description="Run Stage 3A on Google Colab CLI.")
    parser.add_argument("--session", default="sb_v3_stage3a")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--gpu",
        default="",
        help="Optional GPU variant (e.g. T4/L4); empty uses --high-mem CPU.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "reports" / "v3_diagnostics"),
    )
    args = parser.parse_args()

    proxy = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or ""
    if "127.0.0.1" in proxy or "localhost" in proxy:
        print(
            "WARNING: Localhost HTTP proxy detected in environment "
            f"({proxy}). Colab WebSockets may fail with 403; run this "
            "script from a standard Mac Terminal.",
            file=sys.stderr,
            flush=True,
        )

    colab_bin = _resolve_colab_bin()
    usage_before = _run_cmd([colab_bin, "usage"]).stdout
    cu_before = _parse_cu_balance(usage_before)
    print(usage_before.strip(), flush=True)

    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sb_stage3a_") as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        tar_path = _build_stage3a_bundle(tmp_dir / "sb_stage3a_bundle.tar.gz")
        driver_path = tmp_dir / "stage3a_driver.py"
        driver_path.write_text(
            _render_remote_driver(args.steps, args.workers), encoding="utf-8"
        )
        print(
            f"Bundle built: {tar_path.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )

        new_cmd = [colab_bin, "new", "-s", args.session]
        if args.gpu:
            new_cmd.extend(["--gpu", args.gpu])
        else:
            new_cmd.append("--high-mem")

        t0 = time.perf_counter()
        print(f"Allocating Colab session '{args.session}'...", flush=True)
        _run_cmd(new_cmd)
        try:
            print("Uploading Stage 3A bundle...", flush=True)
            _run_cmd(
                [
                    colab_bin,
                    "upload",
                    "-s",
                    args.session,
                    str(tar_path),
                    "/content/sb_stage3a_bundle.tar.gz",
                ]
            )
            print("Executing Stage 3A on Colab...", flush=True)
            exec_proc = subprocess.run(
                [
                    colab_bin,
                    "exec",
                    "-s",
                    args.session,
                    "--timeout",
                    "0",
                    "-f",
                    str(driver_path),
                ],
                text=True,
            )
            if exec_proc.returncode != 0:
                raise RuntimeError(
                    f"Remote Colab execution exited with code {exec_proc.returncode}"
                )

            print("Downloading Stage 3A diagnostic outputs...", flush=True)
            for fname in OUTPUT_FILES:
                remote_p = f"/content/sb_stage3a/out/{fname}"
                local_p = out_dir / fname
                _run_cmd(
                    [
                        colab_bin,
                        "download",
                        "-s",
                        args.session,
                        remote_p,
                        str(local_p),
                    ]
                )
                print(f"  Saved {local_p}", flush=True)
        finally:
            print(f"Stopping Colab session '{args.session}'...", flush=True)
            stop_proc = _run_cmd([colab_bin, "stop", "-s", args.session], check=False)
            if stop_proc.returncode != 0:
                _run_cmd([colab_bin, "stop", "--all"], check=False)

    sessions_out = _run_cmd([colab_bin, "sessions"], check=False).stdout.strip()
    usage_after = _run_cmd([colab_bin, "usage"], check=False).stdout
    cu_after = _parse_cu_balance(usage_after)
    print(f"Wall time: {time.perf_counter() - t0:.1f}s", flush=True)
    print(sessions_out, flush=True)
    print(usage_after.strip(), flush=True)
    if cu_before is not None and cu_after is not None:
        print(f"CU spent: {cu_before - cu_after:.3f}", flush=True)


if __name__ == "__main__":
    main()
