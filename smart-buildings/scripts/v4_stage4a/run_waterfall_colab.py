"""Execute Stage 4A.1 real-`sbsim` waterfall Wave 1 on Google Colab Pro+ CLI."""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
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
    "oracle_bound.json",
    "oracle_bound.md",
)


def _resolve_colab_bin() -> str:
    """Locate the `colab` CLI binary."""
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
    """Run a host subprocess and raise with captured output on failure."""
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
    """Extract numeric Compute Unit balance from `colab usage` output."""
    match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", usage_text)
    return float(match.group(1)) if match else None


def _build_waterfall_bundle(out_tar: pathlib.Path) -> pathlib.Path:
    """Build minimal `tier1_8`-only `.tar.gz` bundle with zero `conf`/`audit`."""
    include_paths = [
        "src/sb_ctrl",
        "src/sb_ctrl_v3",
        "scripts/v4_stage4a",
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
    forbidden = (
        "building_train_1/",
        "building_train_4/",
        "building_train_7/",
        "building_audit_",
    )
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            for bad in forbidden:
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


def _render_remote_driver(
    suite: str, rungs: str, steps: int, workers: int
) -> str:
    """Render remote Python driver for Colab Stage 4A.1 Wave 1."""
    return f"""import os
import subprocess
import sys
import time

t0 = time.perf_counter()
n_cpus = os.cpu_count() or 4
eff_workers = min({workers}, max(1, n_cpus))
print(f"Python={{sys.version.split()[0]}} CPUs={{n_cpus}} workers={{eff_workers}} suite={suite}", flush=True)

root = "/content/sb_4a1"
os.makedirs(root, exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/sb_4a1_bundle.tar.gz", "-C", root], check=True)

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
        f"{{root}}/scripts/v4_stage4a/run_waterfall.py",
        "--suite",
        "{suite}",
        "--rungs",
        "{rungs}",
        "--steps",
        "{steps}",
        "--workers",
        str(eff_workers),
        "--out-dir",
        "reports/v4_stage4a/waterfall_cache",
    ],
    cwd=root,
    env=env,
)
rungs_list = [r.strip() for r in "{rungs}".split(",") if r.strip()]
rc_sum = 0
if "L0_V3" in rungs_list:
    rc_sum = _stream_run(
        [
            sys.executable,
            f"{{root}}/scripts/v4_stage4a/summarize_waterfall.py",
            "--suite",
            "{suite}",
            "--rungs",
            "{rungs}",
            "--cache-dir",
            "reports/v4_stage4a/waterfall_cache",
            "--out-root",
            "reports/v4_stage4a",
        ],
        cwd=root,
        env=env,
    )
print(
    f"STAGE 4A.1 FINISHED rc_run={{rc_run}} rc_sum={{rc_sum}} "
    f"in {{time.perf_counter() - t0:.1f}}s",
    flush=True,
)
subprocess.run(
    [
        "tar",
        "-czf",
        f"{{root}}/reports/v4_stage4a/waterfall_cache.tar.gz",
        "-C",
        f"{{root}}/reports/v4_stage4a",
        "waterfall_cache",
    ],
    check=False,
)
if rc_run != 0 or rc_sum != 0:
    raise SystemExit(rc_run or rc_sum)
"""


def main() -> None:
    """CLI entry point for launching Stage 4A.1 Wave 1 on Colab CLI."""
    parser = argparse.ArgumentParser(description="Run Stage 4A.1 Wave 1 on Colab.")
    parser.add_argument("--session", default="sb_v4_stage4a1")
    parser.add_argument("--suite", default="tier1_8", choices=("tune_fast_6", "tier1_8"))
    parser.add_argument(
        "--rungs",
        default=(
            "L0_V3,L1a_Hygiene_TankDrain,L1_StartLate_Full,L1b_OmniDep,"
            "L1b_CausalDep,L2a_HighTdis_200Pa,L2b_Occupied_AHU_PWM,"
            "L3_Econ_ASHP_Arbitrage,L3_NoPWM_LOO,L4_SoftL1_MicroShed,L5_Clairvoyance"
        ),
    )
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

    with tempfile.TemporaryDirectory(prefix="sb_4a1_") as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        tar_path = _build_waterfall_bundle(tmp_dir / "sb_4a1_bundle.tar.gz")
        driver_path = tmp_dir / "driver_4a1.py"
        driver_path.write_text(
            _render_remote_driver(args.suite, args.rungs, args.steps, args.workers),
            encoding="utf-8",
        )
        print(f"Bundle built: {tar_path.stat().st_size / 1e6:.2f} MB", flush=True)

        t0 = time.perf_counter()
        print(f"Allocating Colab --high-mem CPU session '{args.session}'...", flush=True)
        _run_cmd([colab_bin, "new", "-s", args.session, "--high-mem"])
        try:
            _run_cmd(
                [
                    colab_bin,
                    "upload",
                    "-s",
                    args.session,
                    str(tar_path),
                    "/content/sb_4a1_bundle.tar.gz",
                ]
            )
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
                    f"Colab Stage 4A.1 exited with code {proc.returncode}"
                )
            has_l0 = "L0_V3" in [r.strip() for r in args.rungs.split(",") if r.strip()]
            dl_files = (*OUTPUT_FILES, "waterfall_cache.tar.gz") if has_l0 else ("waterfall_cache.tar.gz",)
            for fname in dl_files:
                local_name = (
                    f"waterfall_cache_{args.session}.tar.gz"
                    if fname == "waterfall_cache.tar.gz"
                    else fname
                )
                local_p = out_dir / local_name
                dl = _run_cmd(
                    [
                        colab_bin,
                        "download",
                        "-s",
                        args.session,
                        f"/content/sb_4a1/reports/v4_stage4a/{fname}",
                        str(local_p),
                    ],
                    check=True,
                )
                if fname.endswith(".md") and local_p.exists():
                    raw_txt = local_p.read_text(encoding="utf-8")
                    if raw_txt.lstrip().startswith("{"):
                        import json as _json
                        nb = _json.loads(raw_txt)
                        md = "\n".join(
                            "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
                            for c in nb.get("cells", [])
                        )
                        local_p.write_text(md.rstrip() + "\n", encoding="utf-8")
                if fname == "waterfall_cache.tar.gz" and dl.returncode == 0 and local_p.exists():
                    with tarfile.open(local_p, "r:gz") as tf:
                        tf.extractall(out_dir)
                    local_p.unlink(missing_ok=True)
        finally:
            print(f"Stopping Colab session '{args.session}'...", flush=True)
            _run_cmd([colab_bin, "stop", "-s", args.session], check=False)

    usage_after = _run_cmd([colab_bin, "usage"], check=False).stdout
    cu_after = _parse_cu_balance(usage_after)
    print(f"Wall time: {time.perf_counter() - t0:.1f}s", flush=True)
    if cu_before is not None and cu_after is not None:
        print(f"CU spent: {cu_before - cu_after:.3f}", flush=True)


if __name__ == "__main__":
    main()
