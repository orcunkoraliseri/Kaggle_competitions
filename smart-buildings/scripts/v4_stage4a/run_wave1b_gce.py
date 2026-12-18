"""Cloud-detached GCE launcher for Stage 4A.1 Wave 1b isolated rollouts.

Uploads a zero-holdout scenario bundle (`wave1b_16` = `T8 + NF4 + TAIL4` plus
generated shifted-weather CSVs) to GCS, launches a detached `c2d-highcpu-32`
GCE worker (`--no-address`, Cloud NAT), syncs 5-minute progress checkpoints and
final artifacts (`wave1b_cache.tar.gz`, `wave1b_summary.md`, `wave1b_summary.json`,
`wave1b_gce.log`), and unconditionally self-deletes the VM on exit or 3h watchdog.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GCLOUD_BIN = pathlib.Path("/Users/orcunkoraliseri/google-cloud-sdk/bin/gcloud")
DEFAULT_PROJECT = "project-c9778841-70c2-4f91-a07"
DEFAULT_BUCKET = "tenj-c9778841-staging"
DEFAULT_PREFIX = "sb_v4_stage4a_wave1b"
DEFAULT_ZONE = "us-central1-a"
DEFAULT_MACHINE = "c2d-highcpu-32"
DEFAULT_VM_NAME = "sb-v4-stage4a1-wave1b"

for _p in (REPO_ROOT, REPO_ROOT / "src", REPO_ROOT / "scripts" / "v4_stage4a"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.v4_stage4a.run_waterfall_colab import WEATHER_CSVS  # noqa: E402
from scripts.v4_stage4a.scenarios import load_stage4a_scenarios  # noqa: E402
from scripts.v4_stage4a.wave1b_policy import WAVE1B_RUNG_ORDER  # noqa: E402

FORBIDDEN_HOLDOUT_MARKERS: tuple[str, ...] = (
    "building_train_1/",
    "building_train_4/",
    "building_train_7/",
    "building_audit_",
)

GEN_WEATHER_DIRS: tuple[str, ...] = (
    "data/generated/train_proc/weather",
    "data/generated/v2_stress/weather",
)


def _assert_no_holdout(rel_path: str) -> None:
    """Abort immediately if any `conf-15` or `audit-18` path is referenced."""
    for marker in FORBIDDEN_HOLDOUT_MARKERS:
        if marker in rel_path:
            raise AssertionError(
                f"Refusing forbidden holdout path in Wave 1b cloud bundle: {rel_path}"
            )


def build_wave1b_bundle(
    out_tar: pathlib.Path,
    suite: str,
    cache_dir: pathlib.Path | None,
) -> tuple[pathlib.Path, int]:
    """Build zero-holdout `.tar.gz` bundle for Wave 1b."""
    scenarios = load_stage4a_scenarios(suite)
    scen_paths = sorted(
        {
            str(
                (REPO_ROOT / sc["scenario_dir"])
                .resolve()
                .relative_to(REPO_ROOT)
            )
            for sc in scenarios
        }
    )
    gen_weather = [d for d in GEN_WEATHER_DIRS if (REPO_ROOT / d).exists()]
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
        *scen_paths,
        *WEATHER_CSVS,
        *gen_weather,
    ]

    cached_count = 0
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            _assert_no_holdout(rel)
            src_path = REPO_ROOT / rel
            if not src_path.exists():
                raise FileNotFoundError(f"Missing bundle input: {src_path}")
            tf.add(
                src_path,
                arcname=rel,
                filter=lambda ti: None if "__pycache__" in ti.name else ti,
            )
        if cache_dir is not None and cache_dir.exists():
            for json_path in sorted(cache_dir.rglob("*.json")):
                rel_json = str(json_path.resolve().relative_to(REPO_ROOT))
                _assert_no_holdout(rel_json)
                tf.add(json_path, arcname=rel_json)
                cached_count += 1

    with tarfile.open(out_tar, "r:gz") as tf:
        for member in tf.getmembers():
            _assert_no_holdout(member.name)

    return out_tar, cached_count


def render_wave1b_startup(
    *,
    bucket: str,
    prefix: str,
    bundle_name: str,
    suite: str,
    rungs: str,
    steps: int,
    workers: int,
    timeout_sec: int,
) -> str:
    """Render cloud-detached startup script with unconditional self-delete."""
    return f"""#!/usr/bin/env bash
set -uo pipefail

BUCKET="{bucket}"
PREFIX="{prefix}"
BUNDLE_OBJ="${{PREFIX}}/{bundle_name}"
SUITE="{suite}"
RUNGS="{rungs}"
STEPS="{steps}"
WORKERS="{workers}"
TIMEOUT_SEC="{timeout_sec}"
LOG_FILE="/var/log/sb_wave1b.log"
WORK_ROOT="/work/sb_4a1b"
SYNC_PID=""
WATCHDOG_PID=""
FINAL_RC=1

exec > >(tee -a "$LOG_FILE" /dev/console) 2>&1
echo "[$(date -u +%FT%TZ)] === SB V4 Stage 4A.1 Wave 1b GCE Worker Boot ==="

meta() {{
  curl -sf -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/$1"
}}

get_token() {{
  meta "instance/service-accounts/default/token" \
    | python3 -c "import json,sys; print(json.load(sys.stdin)['access_token'])"
}}

urlenc() {{
  python3 -c "import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=''))" "$1"
}}

gcs_upload() {{
  local src="$1"
  local obj="$2"
  [ -f "$src" ] || return 0
  local tok enc
  tok="$(get_token)" || return 1
  enc="$(urlenc "$obj")"
  curl -sf -X POST \
    -H "Authorization: Bearer $tok" \
    -H "Content-Type: application/octet-stream" \
    --data-binary "@$src" \
    "https://storage.googleapis.com/upload/storage/v1/b/${{BUCKET}}/o?uploadType=media&name=${{enc}}" \
    >/dev/null
}}

gcs_download() {{
  local obj="$1"
  local dst="$2"
  local tok enc
  tok="$(get_token)" || return 1
  enc="$(urlenc "$obj")"
  curl -sfL \
    -H "Authorization: Bearer $tok" \
    "https://storage.googleapis.com/storage/v1/b/${{BUCKET}}/o/${{enc}}?alt=media" \
    -o "$dst"
}}

PROJECT="$(meta project/project-id)"
VM_NAME="$(meta instance/name)"
ZONE_FULL="$(meta instance/zone)"
ZONE="${{ZONE_FULL##*/}}"
N_CPUS="$(nproc)"
echo "[$(date -u +%FT%TZ)] project=$PROJECT vm=$VM_NAME zone=$ZONE cpus=$N_CPUS"

self_delete_vm() {{
  local tok
  tok="$(get_token)" || true
  echo "[$(date -u +%FT%TZ)] Self-deleting VM $VM_NAME in $ZONE..."
  if [ -n "$tok" ]; then
    curl -sf -X DELETE \
      -H "Authorization: Bearer $tok" \
      "https://compute.googleapis.com/compute/v1/projects/${{PROJECT}}/zones/${{ZONE}}/instances/${{VM_NAME}}" \
      || true
  fi
  if command -v gcloud >/dev/null 2>&1; then
    gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet || true
  fi
  poweroff || true
}}

upload_progress() {{
  if [ -d "$WORK_ROOT/reports/v4_stage4a/wave1b_cache" ]; then
    local n_json
    n_json="$(find "$WORK_ROOT/reports/v4_stage4a/wave1b_cache" -name '*.json' 2>/dev/null | wc -l)"
    printf "ts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \
      "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/PROGRESS.txt
    gcs_upload /tmp/PROGRESS.txt "${{PREFIX}}/PROGRESS.txt" || true
    tar -czf /tmp/wave1b_cache_sync.tar.gz \
      -C "$WORK_ROOT/reports/v4_stage4a" wave1b_cache 2>/dev/null \
      && gcs_upload /tmp/wave1b_cache_sync.tar.gz "${{PREFIX}}/wave1b_cache.tar.gz" || true
  fi
  gcs_upload "$LOG_FILE" "${{PREFIX}}/wave1b_gce.log" || true
}}

cleanup() {{
  local trap_rc=$?
  set +e
  [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  echo "[$(date -u +%FT%TZ)] === Cleanup & Final GCS Upload (final_rc=$FINAL_RC trap_rc=$trap_rc) ==="
  upload_progress
  if [ -f "$WORK_ROOT/reports/v4_stage4a/wave1b_summary.json" ]; then
    gcs_upload "$WORK_ROOT/reports/v4_stage4a/wave1b_summary.json" "${{PREFIX}}/wave1b_summary.json" || true
  fi
  if [ -f "$WORK_ROOT/reports/v4_stage4a/wave1b_summary.md" ]; then
    gcs_upload "$WORK_ROOT/reports/v4_stage4a/wave1b_summary.md" "${{PREFIX}}/wave1b_summary.md" || true
  fi
  local n_json=0
  if [ -d "$WORK_ROOT/reports/v4_stage4a/wave1b_cache" ]; then
    n_json="$(find "$WORK_ROOT/reports/v4_stage4a/wave1b_cache" -name '*.json' 2>/dev/null | wc -l)"
  fi
  if [ "$FINAL_RC" -eq 0 ]; then
    printf "status=DONE\\nts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \
      "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/DONE.txt
    gcs_upload /tmp/DONE.txt "${{PREFIX}}/DONE.txt" || true
  else
    printf "status=FAILED\\nrc=%s\\nts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \
      "$FINAL_RC" "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/FAILED.txt
    gcs_upload /tmp/FAILED.txt "${{PREFIX}}/FAILED.txt" || true
  fi
  gcs_upload "$LOG_FILE" "${{PREFIX}}/wave1b_gce.log" || true
  sleep 2
  self_delete_vm
}}
trap cleanup EXIT

# Hard 3-hour unconditional self-delete watchdog (cannot ever leak billing).
(sleep 10800; echo "[$(date -u +%FT%TZ)] WATCHDOG 3h HIT"; self_delete_vm) &
WATCHDOG_PID=$!

set -e

printf "status=STARTED\\nts=%s\\nvm=%s\\nzone=%s\\ncpus=%s\\nsuite=%s\\n" \
  "$(date -u +%FT%TZ)" "$VM_NAME" "$ZONE" "$N_CPUS" "$SUITE" > /tmp/STARTED.txt
gcs_upload /tmp/STARTED.txt "${{PREFIX}}/STARTED.txt"
echo "[$(date -u +%FT%TZ)] Uploaded STARTED.txt to gs://${{BUCKET}}/${{PREFIX}}/STARTED.txt"

mkdir -p "$WORK_ROOT"
gcs_download "$BUNDLE_OBJ" /tmp/bundle.tar.gz
tar -xzf /tmp/bundle.tar.gz -C "$WORK_ROOT"
SEED_JSONS="$(find "$WORK_ROOT/reports/v4_stage4a/wave1b_cache" -name '*.json' 2>/dev/null | wc -l || echo 0)"
echo "[$(date -u +%FT%TZ)] Unpacked bundle into $WORK_ROOT (seeded_cached_jsons=$SEED_JSONS)"

export HOME="/root"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"
uv venv --python /usr/bin/python3 /work/venv
uv pip install --python /work/venv/bin/python \
  numpy scipy pandas numba gin-config gymnasium protobuf grpcio pyyaml \
  absl-py matplotlib seaborn plotly holidays pytz pydantic pillow tqdm \
  scikit-learn imageio opencv-python-headless importlib-resources \
  mediapy ipython opentelemetry-api opentelemetry-sdk
export PYTHONPATH="${{WORK_ROOT}}/src:${{WORK_ROOT}}/data/raw:${{WORK_ROOT}}"
/work/venv/bin/python -c "import numpy,scipy,pandas,numba,gin,gymnasium,google.protobuf,holidays,cv2,absl,PIL,yaml,pytz,matplotlib,seaborn,imageio,pydantic; from smart_buildings import evaluate; from sb_ctrl.io import load_scenario_env; import scripts.v4_stage4a.run_wave1b; print('WAVE1B_DEPS_OK', numpy.__version__, scipy.__version__, numba.__version__)"
gcs_upload "$LOG_FILE" "${{PREFIX}}/wave1b_gce.log" || true

(
  while true; do
    sleep 300
    upload_progress
  done
) &
SYNC_PID=$!

export PYTHONPATH="${{WORK_ROOT}}/src:${{WORK_ROOT}}/data/raw:${{WORK_ROOT}}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

EFF_WORKERS="$WORKERS"
if [ "$EFF_WORKERS" -gt "$N_CPUS" ]; then
  EFF_WORKERS="$N_CPUS"
fi
echo "[$(date -u +%FT%TZ)] Launching run_wave1b.py suite=$SUITE steps=$STEPS workers=$EFF_WORKERS"
cd "$WORK_ROOT"
set +e
timeout "$TIMEOUT_SEC" /work/venv/bin/python \
  scripts/v4_stage4a/run_wave1b.py \
  --suite "$SUITE" \
  --rungs "$RUNGS" \
  --steps "$STEPS" \
  --workers "$EFF_WORKERS" \
  --out-dir reports/v4_stage4a/wave1b_cache
RC_RUN=$?
echo "[$(date -u +%FT%TZ)] run_wave1b.py exited rc=$RC_RUN"

RC_SUM=0
if [ "$RC_RUN" -eq 0 ]; then
  /work/venv/bin/python \
    scripts/v4_stage4a/summarize_wave1b.py \
    --suite "$SUITE" \
    --rungs "$RUNGS" \
    --cache-dir reports/v4_stage4a/wave1b_cache \
    --out-root reports/v4_stage4a
  RC_SUM=$?
  echo "[$(date -u +%FT%TZ)] summarize_wave1b.py exited rc=$RC_SUM"
fi
set -e

if [ "$RC_RUN" -eq 0 ] && [ "$RC_SUM" -eq 0 ]; then
  FINAL_RC=0
else
  FINAL_RC=$((RC_RUN != 0 ? RC_RUN : RC_SUM))
fi
exit "$FINAL_RC"
"""


def _run_gcloud(args: list[str]) -> str:
    """Execute a `gcloud` CLI command and return stdout."""
    cmd = [str(GCLOUD_BIN), *args]
    res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"gcloud failed (rc={res.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def main() -> None:
    """CLI entry point to bundle, upload, and launch detached Wave 1b GCE worker."""
    parser = argparse.ArgumentParser(
        description="Launch cloud-detached Stage 4A.1 Wave 1b GCE worker."
    )
    parser.add_argument("--suite", default="wave1b_16")
    parser.add_argument("--rungs", default=",".join(WAVE1B_RUNG_ORDER))
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout-sec", type=int, default=8400)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--zone", default=DEFAULT_ZONE)
    parser.add_argument("--machine-type", default=DEFAULT_MACHINE)
    parser.add_argument("--vm-name", default=DEFAULT_VM_NAME)
    parser.add_argument(
        "--cache-dir",
        default="reports/v4_stage4a/wave1b_cache",
    )
    args = parser.parse_args()

    bundle_name = f"sb_4a1b_{args.suite}_gce_bundle.tar.gz"
    cache_path = (REPO_ROOT / args.cache_dir).resolve()

    with tempfile.TemporaryDirectory(prefix="sb_v4_w1b_gce_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        bundle_path = tmp_dir / bundle_name
        _, n_cached = build_wave1b_bundle(bundle_path, args.suite, cache_path)
        size_mb = bundle_path.stat().st_size / (1024 * 1024)
        print(
            f"[gce-w1b] Built zero-holdout bundle {bundle_name}: "
            f"{size_mb:.2f} MB (seeded_cached_jsons={n_cached})",
            flush=True,
        )

        for marker in (
            "STARTED.txt",
            "DONE.txt",
            "FAILED.txt",
            "PROGRESS.txt",
            "wave1b_gce.log",
        ):
            subprocess.run(
                [
                    str(GCLOUD_BIN),
                    "storage",
                    "rm",
                    f"gs://{args.bucket}/{args.prefix}/{marker}",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        gcs_bundle = f"gs://{args.bucket}/{args.prefix}/{bundle_name}"
        print(f"[gce-w1b] Uploading bundle to {gcs_bundle} ...", flush=True)
        _run_gcloud(["storage", "cp", str(bundle_path), gcs_bundle])

        startup_path = tmp_dir / "startup_wave1b.sh"
        startup_path.write_text(
            render_wave1b_startup(
                bucket=args.bucket,
                prefix=args.prefix,
                bundle_name=bundle_name,
                suite=args.suite,
                rungs=args.rungs,
                steps=args.steps,
                workers=args.workers,
                timeout_sec=args.timeout_sec,
            ),
            encoding="utf-8",
        )
        _run_gcloud(
            [
                "storage",
                "cp",
                str(startup_path),
                f"gs://{args.bucket}/{args.prefix}/startup_wave1b.sh",
            ]
        )

        print(
            f"[gce-w1b] Creating detached VM {args.vm_name} "
            f"({args.machine_type}, {args.zone}) ...",
            flush=True,
        )
        out = _run_gcloud(
            [
                "compute",
                "instances",
                "create",
                args.vm_name,
                f"--project={args.project}",
                f"--zone={args.zone}",
                f"--machine-type={args.machine_type}",
                "--image-family=ubuntu-2404-lts-amd64",
                "--image-project=ubuntu-os-cloud",
                "--boot-disk-size=30GB",
                "--boot-disk-type=pd-balanced",
                "--no-address",
                "--scopes=cloud-platform",
                f"--metadata-from-file=startup-script={startup_path}",
                "--labels=project=sb-v4,stage=stage4a1b,autodelete=true",
            ]
        )
        print(out.strip(), flush=True)


if __name__ == "__main__":
    main()
