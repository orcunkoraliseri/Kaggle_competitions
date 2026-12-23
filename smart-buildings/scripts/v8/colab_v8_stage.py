"""Run a V8 stage on Google Colab high-memory CPU sessions (`colab` CLI).

Follows the pattern of the GSSCanada 10J CPU workers: several named sessions, own
CLI settings, retries, and results copied back while the run is going. Episodes
run detached on the Colab machine, so a dropped connection does not stop them.

  start  --workers N   open sessions, install, launch each session's share
  watch                print progress and copy results until all is done, then stop
  stop                 release this script's sessions (never anyone else's)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = pathlib.Path.home() / ".config/colab-cli/sb_v8_sessions.json"
PREFIX = "sb_v8_w"
ROOT = "/content/sb"
PACKAGES = (
    "numpy", "pandas", "scipy", "numba", "gin-config", "gymnasium", "protobuf",
    "grpcio", "holidays", "pytz", "opencv-python-headless", "pyyaml", "matplotlib",
    "absl-py", "pydantic", "opentelemetry-api", "opentelemetry-sdk", "polars",
    "pyarrow", "seaborn", "plotly", "pillow", "tqdm", "imageio", "scikit-learn",
    "setuptools",
)
# Raw files that describe holdout buildings must never leave this machine.
RAW_SKIP = ("training_scenarios", "evaluation_scenarios", "buildings", "__pycache__")


def colab(*args: str, check: bool = True, tries: int = 1) -> str:
    """Run one CLI command, retrying when the service is busy."""
    out = ""
    for k in range(tries):
        p = subprocess.run(
            ["colab", "--config", str(CONFIG), *args],
            capture_output=True, text=True, check=False, timeout=1500,
        )
        out = p.stdout + p.stderr
        if p.returncode == 0:
            return p.stdout
        if k + 1 < tries:
            time.sleep(20)
    if check:
        raise RuntimeError(f"colab {args[0]} failed: {out[-1500:]}")
    return out


def remote(session: str, code: str, timeout: int = 900, tries: int = 3) -> str:
    """Execute Python on a session and return what it printed."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        return colab("exec", "-s", session, "--timeout", str(timeout), "-f", f.name,
                     tries=tries)
    finally:
        pathlib.Path(f.name).unlink(missing_ok=True)


def make_bundle(manifest: pathlib.Path, out: pathlib.Path) -> None:
    """Pack exactly the locked scenario files, the simulator and our code."""
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if doc["stage"] != "8a":
        raise SystemExit("only development scenarios may be sent to Colab")
    paths = {REPO_ROOT / rel for rel in doc["files_sha256"]}
    paths.add(manifest.resolve())
    raw = REPO_ROOT / "data/raw/smart_buildings"
    paths |= {
        p for p in raw.rglob("*")
        if p.is_file() and not set(p.relative_to(raw).parts) & set(RAW_SKIP)
    }
    for folder in ("src/sb_ctrl", "src/sb_ctrl_v7", "src/sb_ctrl_v8",
                   "scripts/v4_stage4a", "scripts/v5", "scripts/v8"):
        paths |= set((REPO_ROOT / folder).rglob("*.py"))
    for folder in ("train_proc/weather", "v2_stress/weather"):
        paths |= set((REPO_ROOT / "data/generated" / folder).glob("*.csv"))
    names = sorted(p.relative_to(REPO_ROOT).as_posix() for p in paths)
    bad = [n for n in names if any(
        b in n for b in ("building_train_1/", "building_train_4/", "building_train_7/",
                         "building_audit_", "building_fresh_", "fresh_v"))
           and n.startswith("data/")]
    if bad:
        raise RuntimeError(f"holdout files in the bundle: {bad[:3]}")
    with tarfile.open(out, "w:gz") as tf:
        for n in names:
            tf.add(REPO_ROOT / n, arcname=n)
    print(f"bundle: {len(names)} files, {out.stat().st_size / 1e6:.1f} MB", flush=True)


def pins() -> list[str]:
    """Exact versions of this repo's environment, so results stay comparable."""
    from importlib.metadata import version

    return [f"{name}=={version(name)}" for name in PACKAGES]


def launch(i: int, n: int, bundle: pathlib.Path, rel: str, extra: list[str]) -> str:
    """Open one session, install, check, and start its share in the background."""
    s = f"{PREFIX}{i}"
    colab("new", "-s", s, "--high-mem", tries=5)
    colab("upload", "-s", s, str(bundle), "/content/sb_bundle.tar.gz", tries=3)
    setup = f"""
import os, subprocess, sys
os.makedirs({ROOT!r}, exist_ok=True)
def sh(*c):
    p = subprocess.run(c, capture_output=True, text=True)
    if p.returncode:
        print("SETUP_FAILED", c[:4], p.stdout[-800:], p.stderr[-1500:]); sys.exit(1)
sh("tar", "-xzf", "/content/sb_bundle.tar.gz", "-C", {ROOT!r})
sh(sys.executable, "-m", "pip", "install", "-q", "uv")
sh("uv", "venv", "-q", "--python", "3.12", "--clear", "{ROOT}/.venv")
sh("uv", "pip", "install", "-q", "--python", "{ROOT}/.venv/bin/python", *{pins()!r})
cpus = os.cpu_count()
cmd = ["{ROOT}/.venv/bin/python", "scripts/v8/run_v8_stage_local.py", "--manifest",
       {rel!r}, "--workers", str(cpus), "--shard", "{i}/{n}", *{extra!r}]
log = open("/content/run.out", "w")
p = subprocess.Popen(cmd, cwd={ROOT!r}, stdout=log, stderr=log, start_new_session=True)
open("/content/run.pid", "w").write(str(p.pid))
print("LAUNCHED cpus", cpus, "pid", p.pid)
"""
    out = remote(s, setup, tries=1).strip().splitlines()[-1]
    if "LAUNCHED" not in out:
        raise RuntimeError(f"{s}: {out}")
    return f"{s}: {out}"


def poll(session: str, stage_rel: str, out_rel: str) -> dict[str, object]:
    """Progress of one session; also packs its finished episodes for download."""
    code = f"""
import glob, json, os, subprocess
os.chdir({ROOT!r})
pid = int(open("/content/run.pid").read())
state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
done = glob.glob({out_rel!r} + "/V*/*.json")
subprocess.run(["tar", "-czf", "/content/results.tar.gz", "-C", {out_rel!r}, "."]) if done else None
log = {stage_rel!r} + "/run_local.log"
lines = open(log).read().splitlines() if os.path.exists(log) else []
print("POLL " + json.dumps(dict(alive=bool(state) and not state.startswith("Z"), done=len(done),
    failed=[x[:300] for x in lines if "rc=0" not in x][:3], out=open("/content/run.out").read()[-400:])))
"""
    line = [x for x in remote(session, code).splitlines() if x.startswith("POLL ")][-1]
    return json.loads(line[5:])


def main() -> None:
    """Parse the command and run it."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("start", "watch", "stop"))
    ap.add_argument("--manifest", type=pathlib.Path,
                    default=REPO_ROOT / "reports/v8_stage8a/manifest.json")
    ap.add_argument("--workers", type=int, default=3, help="number of Colab sessions")
    ap.add_argument("--smoke", action="store_true", help="2 short episodes per session")
    ap.add_argument("--every", type=int, default=240, help="seconds between checks")
    args = ap.parse_args()
    stage_rel = args.manifest.resolve().parent.relative_to(REPO_ROOT).as_posix()
    out_rel = f"{stage_rel}/{'smoke' if args.smoke else 'cache'}"
    sessions = [f"{PREFIX}{i}" for i in range(args.workers)]

    if args.command == "stop":
        for s in sessions:
            print(s, colab("stop", "-s", s, check=False).strip()[-120:])
        return
    if args.command == "start":
        extra = ["--steps", "420", "--limit", "2", "--out-dir", out_rel] if args.smoke else []
        rel = f"{stage_rel}/{args.manifest.name}"
        with tempfile.TemporaryDirectory() as tmp:
            bundle = pathlib.Path(tmp) / "sb_bundle.tar.gz"
            make_bundle(args.manifest, bundle)
            with ThreadPoolExecutor(args.workers) as pool:
                jobs = [pool.submit(launch, i, args.workers, bundle, rel, extra)
                        for i in range(args.workers)]
                errors = []
                for j in jobs:
                    try:
                        print(j.result(), flush=True)
                    except Exception as err:  # noqa: BLE001 - report every session
                        errors.append(str(err))
        if errors:
            sys.exit("\n".join(errors))
        return

    total = json.loads(args.manifest.read_text(encoding="utf-8"))["n_tasks"]
    if args.smoke:
        total = 2 * args.workers
    t0 = time.time()
    first: int | None = None
    local = REPO_ROOT / out_rel
    local.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict[str, object]] = {}
    lost = dict.fromkeys(sessions, 0)
    while True:
        for s in sessions:
            try:
                st = poll(s, stage_rel, out_rel)
                lost[s] = 0
                if st["done"] and st["done"] != seen.get(s, {}).get("done"):
                    with tempfile.TemporaryDirectory() as tmp:
                        tgz = pathlib.Path(tmp) / "r.tar.gz"
                        colab("download", "-s", s, "/content/results.tar.gz", str(tgz), tries=3)
                        with tarfile.open(tgz) as tf:
                            tf.extractall(local, filter="data")
                seen[s] = st
            except (RuntimeError, IndexError, subprocess.TimeoutExpired) as err:
                lost[s] += 1
                print(f"{s}: no answer ({lost[s]}): {str(err)[-200:]}", flush=True)
        done = len(list(local.glob("V*/*.json")))
        first = done if first is None else first
        mins = (time.time() - t0) / 60
        rate = (done - first) / mins if mins > 0 else 0
        eta = f"{(total - done) / rate:.0f} min left" if rate > 0 else "no rate yet"
        print(f"{done}/{total} ({100 * done / total:.0f}%) after {mins:.0f} min, {eta}", flush=True)
        failed = [f for st in seen.values() for f in st["failed"]]  # type: ignore[union-attr]
        idle = len(seen) == len(sessions) and not any(st["alive"] for st in seen.values())
        if failed or idle or max(lost.values()) >= 5:
            break
        time.sleep(args.every)
    for f in failed:
        print("FAILED", f)
    if done < total:
        print("NOT COMPLETE. Sessions left open for inspection:",
              {s: st.get("out") for s, st in seen.items()})
        sys.exit(1)
    for s in sessions:
        colab("stop", "-s", s, check=False)
    print("COMPLETE, sessions released")


if __name__ == "__main__":
    main()
