"""Execute Stage 4A.0 Tier-1 exact parity & V3 census on Google Colab Pro+ CLI.

Used when Speed HPC's shared 32-CPU account quota is full. Builds a minimal
`tier1_8`-only `.tar.gz` bundle (`tune_fast-6` + `2` ASHP stress scenarios,
strictly ZERO `conf`/`audit` files), executes `run_tier1_parity.py` +
`summarize_tier1.py` on a `--high-mem` CPU VM, downloads `tier1_parity.json`,
`v3_census.json`, and `tier1_summary.md` to `reports/v4_stage4a/`, and always
stops the Colab session in a `finally:` block.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
TIER1_SCENARIOS: tuple[str, ...] = (
    "data/raw/smart_buildings/training_scenarios/building_train_2/fairbanks_2",
    "data/raw/smart_buildings/training_scenarios/building_train_2/phoenix_6",
    "data/raw/smart_buildings/training_scenarios/building_train_5/denver_3",
    "data/raw/smart_buildings/training_scenarios/building_train_5/singapore_4",
    "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1",
    "data/raw/smart_buildings/training_scenarios/building_train_8/fairbanks_8",
    "data/generated/v2_stress/v2_stress/v2_ashp_fairbanks",
    "data/generated/v2_stress/v2_stress/v2_ashp_atlanta",
)
WEATHER_CSVS: tuple[str, ...] = (
    "data/raw/smart_buildings/weather/csv/atlanta.csv",
    "data/raw/smart_buildings/weather/csv/denver.csv",
    "data/raw/smart_buildings/weather/csv/fairbanks.csv",
    "data/raw/smart_buildings/weather/csv/phoenix.csv",
    "data/raw/smart_buildings/weather/csv/singapore.csv",
)
OUTPUT_FILES: tuple[str, ...] = (
    "tier1_parity.json",
    "v3_census.json",
    "tier1_summary.md",
)


def _resolve_colab_bin() -> str:
    """Locate the `colab` CLI binary on PATH or `~/.local/bin`."""
    found = shutil.which("colab")
    if found:
        return found
    candidate = pathlib.Path.home() / ".local" / "bin" / "colab"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError("Could not find `colab` CLI executable.")


def _run_cmd(
    cmd: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess and raise with captured output on failure."""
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
    """Parse numeric Compute Unit balance from `colab usage` output."""
    match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", usage_text)
    return float(match.group(1)) if match else None


def _build_tier1_bundle(out_tar: pathlib.Path) -> pathlib.Path:
    """Build minimal `tier1_8` `.tar.gz` bundle with zero `conf`/`audit` files."""
    include_paths = [
        "src/sb_ctrl",
        "src/sb_ctrl_v3",
        "scripts/v4_stage4a/__init__.py",
        "scripts/v4_stage4a/scenarios.py",
        "scripts/v4_stage4a/exact_billing.py",
        "scripts/v4_stage4a/run_tier1_parity.py",
        "scripts/v4_stage4a/summarize_tier1.py",
        "reports/folds.csv",
        "reports/train_proc_folds.csv",
        "reports/v2_stress_folds.csv",
        "data/raw/smart_buildings/__init__.py",
        "data/raw/smart_buildings/evaluate.py",
        "data/raw/smart_buildings/baselines",
        "data/raw/smart_buildings/smart_control",
        *TIER1_SCENARIOS,
        *WEATHER_CSVS,
    ]
    forbidden_substrings = (
        "building_train_1/",
        "building_train_4/",
        "building_train_7/",
        "building_audit_",
    )
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            for bad in forbidden_substrings:
                assert bad not in rel, f"Refusing forbidden holdout path: {rel}"
            src_path = REPO_ROOT / rel
            if not src_path.exists():
                raise FileNotFoundError(f"Missing bundle input: {src_path}")
            tf.add(
                src_path,
                arcname=rel,
                filter=lambda ti: None if "__pycache__" in ti.name else ti,
            )
    return out_tar


def _render_remote_driver(suite: str, steps: int, workers: int) -> str:
    """Render the remote Python driver executed inside the Colab VM."""
    return f"""import os
import subprocess
import sys
import time

t0 = time.perf_counter()
n_cpus = os.cpu_count() or 4
eff_workers = min({workers}, max(1, n_cpus))
print(f"Python={{sys.version.split()[0]}} CPUs={{n_cpus}} workers={{eff_workers}} steps={steps}", flush=True)

root = "/content/sb_4a0"
os.makedirs(root, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/sb_4a0_bundle.tar.gz", "-C", root], check=True)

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

env = os.environ.copy()
env["PYTHONPATH"] = f"{{root}}/src:{{root}}"
env["OMP_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
env["NUMEXPR_NUM_THREADS"] = "1"
env["NUMBA_NUM_THREADS"] = "1"

def _stream_run(cmd: list[str], cwd: str, env: dict[str, str]) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return int(proc.wait())

rc_run = _stream_run(
    [
        sys.executable,
        f"{{root}}/scripts/v4_stage4a/run_tier1_parity.py",
        "--suite",
        "{suite}",
        "--steps",
        "{steps}",
        "--workers",
        str(eff_workers),
        "--out-dir",
        "reports/v4_stage4a/tier1_tasks",
    ],
    cwd=root,
    env=env,
)
rc_sum = _stream_run(
    [
        sys.executable,
        f"{{root}}/scripts/v4_stage4a/summarize_tier1.py",
        "--suite",
        "{suite}",
        "--tasks-dir",
        "reports/v4_stage4a/tier1_tasks",
        "--out-root",
        "reports/v4_stage4a",
    ],
    cwd=root,
    env=env,
)
print(
    f"STAGE 4A.0 FINISHED rc_run={{rc_run}} rc_sum={{rc_sum}} "
    f"in {{time.perf_counter() - t0:.1f}}s",
    flush=True,
)
if rc_sum != 0:
    raise SystemExit(rc_sum)
if rc_run != 0:
    print("WARNING: Tier-1 parity gate failed; summary files preserved for download.", flush=True)
"""


def main() -> None:
    """CLI entry point for launching Stage 4A.0 on Colab Pro+ CLI."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4A.0 Tier-1 parity & V3 census on Colab CLI."
    )
    parser.add_argument("--session", default="sb_v4_stage4a0")
    parser.add_argument("--suite", default="tier1_8", choices=("tune_fast_6", "tier1_8"))
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default="reports/v4_stage4a")
    args = parser.parse_args()

    colab_bin = _resolve_colab_bin()
    usage_before = _run_cmd([colab_bin, "usage"]).stdout
    cu_before = _parse_cu_balance(usage_before)
    print(usage_before.strip(), flush=True)

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sb_4a0_") as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        tar_path = _build_tier1_bundle(tmp_dir / "sb_4a0_bundle.tar.gz")
        driver_path = tmp_dir / "driver_4a0.py"
        driver_path.write_text(
            _render_remote_driver(args.suite, args.steps, args.workers),
            encoding="utf-8",
        )
        print(f"Bundle built: {tar_path.stat().st_size / 1e6:.2f} MB", flush=True)

        t0 = time.perf_counter()
        print(f"Allocating Colab --high-mem CPU session '{args.session}'...", flush=True)
        _run_cmd([colab_bin, "new", "-s", args.session, "--high-mem"])
        try:
            print("Uploading Stage 4A.0 bundle...", flush=True)
            _run_cmd(
                [
                    colab_bin,
                    "upload",
                    "-s",
                    args.session,
                    str(tar_path),
                    "/content/sb_4a0_bundle.tar.gz",
                ]
            )
            print("Executing Stage 4A.0 on Colab...", flush=True)
            proc = subprocess.run(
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
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Colab Stage 4A.0 exited with code {proc.returncode}"
                )

            print("Downloading Stage 4A.0 outputs...", flush=True)
            for fname in OUTPUT_FILES:
                remote_p = f"/content/sb_4a0/reports/v4_stage4a/{fname}"
                local_p = out_dir / fname
                _run_cmd(
                    [colab_bin, "download", "-s", args.session, remote_p, str(local_p)]
                )
                print(f"  Saved {local_p}", flush=True)
        finally:
            print(f"Stopping Colab session '{args.session}'...", flush=True)
            stop_p = _run_cmd([colab_bin, "stop", "-s", args.session], check=False)
            if stop_p.returncode != 0:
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
