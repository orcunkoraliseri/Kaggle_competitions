"""Cloud-detached GCE launcher for Stage 5A (`dev_29 + nofp_6`) & Experiment E1.

Uploads a strictly zero-holdout `.tar.gz` bundle to GCS (explicitly asserting
exclusion of `building_train_{1,4,7}`, `building_audit_`, `building_fresh_`,
and `fresh_v5_holdout`), launches a detached `c2d-highcpu-32` VM
(`ubuntu-2404-lts-amd64`, `--no-address` via Cloud NAT), syncs 5-min progress
checkpoints + final summary/cache to GCS, and unconditionally self-deletes on
`EXIT` or 3h watchdog.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
GCLOUD_BIN: pathlib.Path = pathlib.Path(
    "/Users/orcunkoraliseri/google-cloud-sdk/bin/gcloud"
)
DEFAULT_PROJECT: str = "project-c9778841-70c2-4f91-a07"
DEFAULT_BUCKET: str = "tenj-c9778841-staging"
DEFAULT_PREFIX: str = "sb_v5_stage5a_e1"
DEFAULT_ZONE: str = "us-central1-a"
DEFAULT_MACHINE: str = "c2d-highcpu-32"
DEFAULT_VM_NAME: str = "sb-v5-stage5a-e1-dev29"

for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.v4_stage4c.run_stage4c import load_stage4c_scenarios
from scripts.v5.run_v5_dev import DEFAULT_CONFIG_ORDER

FORBIDDEN_HOLDOUT_MARKERS: tuple[str, ...] = (
    "building_train_1/",
    "building_train_4/",
    "building_train_7/",
    "building_audit_",
    "building_fresh_",
    "fresh_v5_holdout",
)


def _assert_no_holdout(rel_path: str) -> None:
    """Abort immediately if any holdout path (`conf`/`audit`/`fresh`) appears."""
    for marker in FORBIDDEN_HOLDOUT_MARKERS:
        if marker in rel_path:
            raise AssertionError(
                f"Refusing forbidden holdout path in Stage 5A GCE bundle: {rel_path}"
            )


def build_stage5a_bundle(out_tar: pathlib.Path) -> pathlib.Path:
    """Build strictly zero-holdout `.tar.gz` bundle for Stage 5A + E1."""
    scenarios = load_stage4c_scenarios(include_nofp6=True)
    scen_paths = sorted(
        {
            str((REPO_ROOT / sc["scenario_dir"]).resolve().relative_to(REPO_ROOT))
            for sc in scenarios
        }
    )
    include_paths = [
        "src/sb_ctrl",
        "src/sb_ctrl_v3",
        "src/sb_ctrl_v4",
        "src/sb_ctrl_v5",
        "scripts/v4_stage4a/__init__.py",
        "scripts/v4_stage4a/scenarios.py",
        "scripts/v4_stage4c/__init__.py",
        "scripts/v4_stage4c/run_stage4c.py",
        "scripts/v5/__init__.py",
        "scripts/v5/run_v5_dev.py",
        "scripts/v5/e1_public_ref/__init__.py",
        "scripts/v5/e1_public_ref/optsplitv4_extracted.py",
        "scripts/v5/e1_public_ref/optsplitv4_wrapper.py",
        "reports/folds.csv",
        "reports/train_proc_folds.csv",
        "reports/v2_stress_folds.csv",
        "reports/v4_stage4c/stage4c_summary.json",
        "data/raw/smart_buildings/__init__.py",
        "data/raw/smart_buildings/evaluate.py",
        "data/raw/smart_buildings/baselines",
        "data/raw/smart_buildings/smart_control",
        "data/raw/smart_buildings/weather/csv",
        "data/generated/train_proc/weather",
        "data/generated/v2_stress/weather",
        *scen_paths,
    ]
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
    with tarfile.open(out_tar, "r:gz") as tf:
        for member in tf.getmembers():
            _assert_no_holdout(member.name)
    return out_tar


def render_stage5a_startup(
    *,
    bucket: str,
    prefix: str,
    bundle_name: str,
    configs: str,
    steps: int,
    workers: int,
    timeout_sec: int,
) -> str:
    """Render detached GCE startup script with unconditional self-delete."""
    return f"""#!/usr/bin/env bash
set -uo pipefail

BUCKET="{bucket}"
PREFIX="{prefix}"
BUNDLE_OBJ="${{PREFIX}}/{bundle_name}"
CONFIGS="{configs}"
STEPS="{steps}"
WORKERS="{workers}"
TIMEOUT_SEC="{timeout_sec}"
LOG_FILE="/var/log/sb_stage5a.log"
WORK_ROOT="/work/sb_5a"
SYNC_PID=""
WATCHDOG_PID=""
FINAL_RC=1

exec > >(tee -a "$LOG_FILE" /dev/console) 2>&1
echo "[$(date -u +%FT%TZ)] === SB V5 Stage 5A + E1 GCE Worker Boot ==="

meta() {{
  curl -sf -H "Metadata-Flavor: Google" \\
    "http://metadata.google.internal/computeMetadata/v1/$1"
}}

get_token() {{
  meta "instance/service-accounts/default/token" \\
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
  curl -sf -X POST \\
    -H "Authorization: Bearer $tok" \\
    -H "Content-Type: application/octet-stream" \\
    --data-binary "@$src" \\
    "https://storage.googleapis.com/upload/storage/v1/b/${{BUCKET}}/o?uploadType=media&name=${{enc}}" \\
    >/dev/null
}}

gcs_download() {{
  local obj="$1"
  local dst="$2"
  local tok enc
  tok="$(get_token)" || return 1
  enc="$(urlenc "$obj")"
  curl -sfL \\
    -H "Authorization: Bearer $tok" \\
    "https://storage.googleapis.com/storage/v1/b/${{BUCKET}}/o/${{enc}}?alt=media" \\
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
    curl -sf -X DELETE \\
      -H "Authorization: Bearer $tok" \\
      "https://compute.googleapis.com/compute/v1/projects/${{PROJECT}}/zones/${{ZONE}}/instances/${{VM_NAME}}" \\
      || true
  fi
  if command -v gcloud >/dev/null 2>&1; then
    gcloud compute instances delete "$VM_NAME" --zone="$ZONE" --quiet || true
  fi
  poweroff || true
}}

upload_progress() {{
  if [ -d "$WORK_ROOT/reports/v5_stage5a/cache" ]; then
    local n_json
    n_json="$(find "$WORK_ROOT/reports/v5_stage5a/cache" -name '*.json' 2>/dev/null | wc -l)"
    printf "ts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \\
      "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/PROGRESS.txt
    gcs_upload /tmp/PROGRESS.txt "${{PREFIX}}/PROGRESS.txt" || true
    tar -czf /tmp/stage5a_cache_sync.tar.gz \\
      -C "$WORK_ROOT/reports/v5_stage5a" cache 2>/dev/null \\
      && gcs_upload /tmp/stage5a_cache_sync.tar.gz "${{PREFIX}}/stage5a_cache.tar.gz" || true
  fi
  gcs_upload "$LOG_FILE" "${{PREFIX}}/stage5a_gce.log" || true
}}

cleanup() {{
  local trap_rc=$?
  set +e
  [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
  [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
  echo "[$(date -u +%FT%TZ)] === Cleanup & Final GCS Upload (final_rc=$FINAL_RC trap_rc=$trap_rc) ==="
  upload_progress
  gcs_upload "$WORK_ROOT/reports/v5_stage5a/stage5a_summary.json" "${{PREFIX}}/stage5a_summary.json" || true
  gcs_upload "$WORK_ROOT/reports/v5_stage5a/stage5a_summary.md" "${{PREFIX}}/stage5a_summary.md" || true
  local n_json=0
  if [ -d "$WORK_ROOT/reports/v5_stage5a/cache" ]; then
    n_json="$(find "$WORK_ROOT/reports/v5_stage5a/cache" -name '*.json' 2>/dev/null | wc -l)"
  fi
  if [ "$FINAL_RC" -eq 0 ]; then
    printf "status=DONE\\nts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \\
      "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/DONE.txt
    gcs_upload /tmp/DONE.txt "${{PREFIX}}/DONE.txt" || true
  else
    printf "status=FAILED\\nrc=%s\\nts=%s\\nvm=%s\\ncompleted_jsons=%s\\n" \\
      "$FINAL_RC" "$(date -u +%FT%TZ)" "$VM_NAME" "$n_json" > /tmp/FAILED.txt
    gcs_upload /tmp/FAILED.txt "${{PREFIX}}/FAILED.txt" || true
  fi
  gcs_upload "$LOG_FILE" "${{PREFIX}}/stage5a_gce.log" || true
  sleep 2
  self_delete_vm
}}
trap cleanup EXIT

(sleep 10800; echo "[$(date -u +%FT%TZ)] WATCHDOG 3h HIT"; self_delete_vm) &
WATCHDOG_PID=$!

set -e

printf "status=STARTED\\nts=%s\\nvm=%s\\nzone=%s\\ncpus=%s\\nconfigs=%s\\n" \\
  "$(date -u +%FT%TZ)" "$VM_NAME" "$ZONE" "$N_CPUS" "$CONFIGS" > /tmp/STARTED.txt
gcs_upload /tmp/STARTED.txt "${{PREFIX}}/STARTED.txt"

mkdir -p "$WORK_ROOT"
gcs_download "$BUNDLE_OBJ" /tmp/bundle.tar.gz
tar -xzf /tmp/bundle.tar.gz -C "$WORK_ROOT"

export HOME="/root"
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="/root/.local/bin:$PATH"
uv venv --python /usr/bin/python3 /work/venv
uv pip install --python /work/venv/bin/python \\
  numpy scipy pandas numba gin-config gymnasium protobuf grpcio pyyaml \\
  absl-py matplotlib seaborn plotly holidays pytz pydantic pillow tqdm \\
  scikit-learn imageio opencv-python-headless importlib-resources \\
  mediapy ipython opentelemetry-api opentelemetry-sdk
export PYTHONPATH="${{WORK_ROOT}}/src:${{WORK_ROOT}}/data/raw:${{WORK_ROOT}}"
/work/venv/bin/python -c "import numpy,scipy,pandas,numba,gin,gymnasium,google.protobuf,holidays,cv2,absl,PIL,yaml,pytz,matplotlib,seaborn,imageio,pydantic; from smart_buildings import evaluate; from sb_ctrl_v5 import SwitchedMPCV9Policy, compute_v5_hash; from scripts.v5.e1_public_ref.optsplitv4_wrapper import OptSplitV4BenchPolicy; print('STAGE5A_DEPS_OK', numpy.__version__, compute_v5_hash())"
gcs_upload "$LOG_FILE" "${{PREFIX}}/stage5a_gce.log" || true

(
  while true; do
    sleep 300
    upload_progress
  done
) &
SYNC_PID=$!

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

EFF_WORKERS="$WORKERS"
if [ "$EFF_WORKERS" -gt "$N_CPUS" ]; then
  EFF_WORKERS="$N_CPUS"
fi
echo "[$(date -u +%FT%TZ)] Launching run_v5_dev.py configs=$CONFIGS steps=$STEPS workers=$EFF_WORKERS"
cd "$WORK_ROOT"
set +e
timeout "$TIMEOUT_SEC" /work/venv/bin/python -u scripts/v5/run_v5_dev.py \\
  --configs "$CONFIGS" \\
  --steps "$STEPS" \\
  --workers "$EFF_WORKERS" \\
  --cache-dir "$WORK_ROOT/reports/v5_stage5a/cache" \\
  --out-dir "$WORK_ROOT/reports/v5_stage5a"
RUN_RC=$?
echo "[$(date -u +%FT%TZ)] run_v5_dev.py exited rc=$RUN_RC"

FINAL_RC="$RUN_RC"
exit "$FINAL_RC"
"""


def _run_gcloud(
    args: list[str], *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Invoke `gcloud` CLI with captured stdout/stderr."""
    cmd = [str(GCLOUD_BIN), *args]
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> None:
    """Upload Stage 5A + E1 zero-holdout bundle and launch detached GCE VM."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIG_ORDER))
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout-sec", type=int, default=9600)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--zone", default=DEFAULT_ZONE)
    ap.add_argument("--machine-type", default=DEFAULT_MACHINE)
    ap.add_argument("--vm-name", default=DEFAULT_VM_NAME)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bundle_name = "sb_v5_stage5a_e1_gce_bundle.tar.gz"
    with tempfile.TemporaryDirectory(prefix="sb_5a_gce_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        tar_path = tmp_dir / bundle_name
        build_stage5a_bundle(tar_path)
        size_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[GCE-5A] Built verified zero-holdout bundle ({size_mb:.2f} MB)",
            flush=True,
        )
        if args.dry_run:
            print("[GCE-5A] Dry run complete — not uploading or launching VM.")
            return

        startup_path = tmp_dir / "startup_stage5a.sh"
        startup_path.write_text(
            render_stage5a_startup(
                bucket=args.bucket,
                prefix=args.prefix,
                bundle_name=bundle_name,
                configs=args.configs,
                steps=int(args.steps),
                workers=int(args.workers),
                timeout_sec=int(args.timeout_sec),
            ),
            encoding="utf-8",
        )

        for marker in ("STARTED.txt", "DONE.txt", "FAILED.txt", "PROGRESS.txt"):
            _run_gcloud(
                [
                    "storage",
                    "rm",
                    f"gs://{args.bucket}/{args.prefix}/{marker}",
                    "--quiet",
                ],
                check=False,
            )

        _run_gcloud(
            [
                "storage",
                "cp",
                str(tar_path),
                f"gs://{args.bucket}/{args.prefix}/{bundle_name}",
            ]
        )
        _run_gcloud(
            [
                "storage",
                "cp",
                str(startup_path),
                f"gs://{args.bucket}/{args.prefix}/startup_stage5a.sh",
            ]
        )
        print(
            f"[GCE-5A] Uploaded bundle & startup script to gs://{args.bucket}/{args.prefix}/",
            flush=True,
        )

        res = _run_gcloud(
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
                "--boot-disk-size=40GB",
                "--no-address",
                "--scopes=https://www.googleapis.com/auth/cloud-platform",
                f"--metadata-from-file=startup-script={startup_path}",
            ]
        )
        print(res.stdout.strip(), flush=True)
        print(
            f"[GCE-5A] Launched detached VM {args.vm_name} ({args.machine_type}, {args.zone}).",
            flush=True,
        )


if __name__ == "__main__":
    main()
