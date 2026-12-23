"""Run V8 Stage 8A on one self-deleting Google Cloud machine.

  start   pack development files, upload, create the machine
  watch   print progress until done, copy results back, confirm the machine is gone

The machine first runs two short episodes and stops if they fail. It deletes
itself when it finishes; Google also deletes it after 3 hours whatever happens.
"""

from __future__ import annotations

import os
import argparse
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v8.colab_v8_stage import make_bundle, pins  # noqa: E402

GCLOUD = "/Users/orcunkoraliseri/google-cloud-sdk/bin/gcloud"
ACCOUNT = os.environ.get("SB_GCLOUD_ACCOUNT", "")  # set before use; not stored in this public repo
PROJECT = "project-c9778841-70c2-4f91-a07"
ZONE = "us-central1-a"
MACHINE = "c2d-highcpu-32"
VM = "sb-v8-stage8a"
GCS = "gs://tenj-c9778841-staging/sb_v8_stage8a"
STAGE = "reports/v8_stage8a"
TOTAL = 100

STARTUP = """#!/usr/bin/env bash
set -uo pipefail
GCS="@GCS@"
LOG=/var/log/sb_v8.log
exec > >(tee -a "$LOG" /dev/console) 2>&1
export HOME=/root PATH="/root/.local/bin:/snap/bin:$PATH"
RC=1
push() {
  cd /work/sb 2>/dev/null || return 0
  find @STAGE@/cache -name '*.json' 2>/dev/null | wc -l > /tmp/PROGRESS.txt
  gcloud storage cp -q /tmp/PROGRESS.txt "$LOG" "$GCS/" || true
  if [ -d @STAGE@/cache ]; then
    tar -czf /tmp/cache.tar.gz -C @STAGE@ cache && gcloud storage cp -q /tmp/cache.tar.gz "$GCS/" || true
  fi
  [ -f @STAGE@/run_local.log ] && gcloud storage cp -q @STAGE@/run_local.log "$GCS/" || true
}
finish() {
  set +e
  push
  echo "rc=$RC" > /tmp/END.txt
  gcloud storage cp -q "$LOG" /tmp/END.txt "$GCS/"
  NAME=$(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)
  gcloud compute instances delete "$NAME" --zone=@ZONE@ --quiet || poweroff
}
trap finish EXIT
set -e
mkdir -p /work/sb && cd /work/sb
gcloud storage cp -q "$GCS/bundle.tar.gz" /tmp/bundle.tar.gz
tar -xzf /tmp/bundle.tar.gz
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python @PINS@
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
RUN=".venv/bin/python scripts/v8/run_v8_stage_local.py --manifest @STAGE@/manifest.json"
$RUN --workers 2 --limit 2 --steps 420 --out-dir /tmp/smoke
echo SMOKE_OK
(while true; do sleep 180; push; done) &
set +e
$RUN --workers "$(nproc)"
RC=$?
exit $RC
"""


def gcloud(*args: str, check: bool = True) -> str:
    """Run one gcloud command with the account and project fixed."""
    p = subprocess.run(
        [GCLOUD, *args, f"--account={ACCOUNT}", f"--project={PROJECT}", "--quiet"],
        capture_output=True, text=True, check=False,
    )
    if check and p.returncode:
        raise RuntimeError(f"gcloud {args[:3]} failed: {p.stderr[-1200:]}")
    return p.stdout.strip()


def start() -> None:
    """Upload the bundle and create the machine."""
    if gcloud("compute", "instances", "list", "--format=value(name)"):
        raise SystemExit("a machine is already running in this project")
    text = STARTUP
    for key, val in (("GCS", GCS), ("STAGE", STAGE), ("ZONE", ZONE), ("PINS", " ".join(pins()))):
        text = text.replace(f"@{key}@", val)
    with tempfile.TemporaryDirectory() as tmp:
        bundle, script = pathlib.Path(tmp) / "bundle.tar.gz", pathlib.Path(tmp) / "startup.sh"
        make_bundle(REPO_ROOT / STAGE / "manifest.json", bundle)
        script.write_text(text, encoding="utf-8")
        subprocess.run(["bash", "-n", str(script)], check=True)
        if gcloud("storage", "ls", f"{GCS}/END.txt", check=False):
            raise SystemExit(f"{GCS} already holds a finished run")
        gcloud("storage", "cp", str(bundle), f"{GCS}/bundle.tar.gz")
        gcloud(
            "compute", "instances", "create", VM, f"--zone={ZONE}",
            f"--machine-type={MACHINE}", "--image-family=ubuntu-2404-lts-amd64",
            "--image-project=ubuntu-os-cloud", "--boot-disk-size=50GB", "--no-address",
            "--scopes=cloud-platform", "--max-run-duration=3h",
            "--instance-termination-action=DELETE",
            f"--metadata-from-file=startup-script={script}",
        )
    print(f"machine {VM} created")


def watch(every: int) -> None:
    """Wait for the end marker, then fetch results and check the machine is gone."""
    t0, first = time.time(), None
    while True:
        end = gcloud("storage", "cat", f"{GCS}/END.txt", check=False)
        done = int(gcloud("storage", "cat", f"{GCS}/PROGRESS.txt", check=False) or 0)
        if done and first is None:
            first = (time.time(), done)
        eta = ""
        if first and done > first[1]:
            rate = (done - first[1]) / (time.time() - first[0])
            eta = f", about {(TOTAL - done) / rate / 60:.0f} min left"
        print(f"{done}/{TOTAL} after {(time.time() - t0) / 60:.0f} min{eta}", flush=True)
        if end:
            break
        if not gcloud("compute", "instances", "list", f"--filter=name={VM}", "--format=value(name)"):
            time.sleep(20)
            end = gcloud("storage", "cat", f"{GCS}/END.txt", check=False) or "machine gone without end marker"
            break
        time.sleep(every)
    with tempfile.TemporaryDirectory() as tmp:
        tgz = pathlib.Path(tmp) / "cache.tar.gz"
        gcloud("storage", "cp", f"{GCS}/cache.tar.gz", str(tgz))
        with tarfile.open(tgz) as tf:
            tf.extractall(REPO_ROOT / STAGE, filter="data")
    time.sleep(60)
    left = gcloud("compute", "instances", "list", "--format=value(name)")
    print(f"end: {end}; machines still running: {left or 'none'}")
    if end != "rc=0":
        print(gcloud("storage", "cat", f"{GCS}/sb_v8.log", check=False)[-2500:])
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("start", "watch"))
    ap.add_argument("--every", type=int, default=180)
    a = ap.parse_args()
    start() if a.command == "start" else watch(a.every)
