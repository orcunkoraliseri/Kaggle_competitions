"""Run a stage's task list, or one share of it, on this machine, several episodes at a time.

Finished episodes are skipped, so an interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

RUNNER = pathlib.Path(__file__).with_name("run_v8_stage_task.py")


def main() -> None:
    """Run every task and exit non-zero if any failed."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--open-holdout", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th task, from i")
    ap.add_argument("--steps", type=int, default=None, help="shorter smoke test")
    ap.add_argument("--limit", type=int, default=None, help="first tasks only")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    total = json.loads(args.manifest.read_text(encoding="utf-8"))["n_tasks"]
    ids = list(range(shard, total, shards))[: args.limit]
    n = len(ids)
    log = args.manifest.parent / "run_local.log"

    def one(i: int) -> tuple[int, int, str]:
        cmd = [sys.executable, str(RUNNER), "--manifest", str(args.manifest),
               "--task-index", str(i)]
        if args.open_holdout:
            cmd.append("--open-holdout")
        if args.steps:
            cmd += ["--steps", str(args.steps)]
        if args.out_dir:
            cmd += ["--out-dir", str(args.out_dir)]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        lines = (p.stdout if p.returncode == 0 else p.stderr).strip().splitlines()
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"[{i}] rc={p.returncode} {lines[-1] if lines else ''}\n")
        return i, p.returncode, lines[-1] if lines else ""

    with ThreadPoolExecutor(args.workers) as pool:
        failed = [r for r in pool.map(one, ids) if r[1] != 0]
    print(f"finished {n - len(failed)}/{n}")
    for i, rc, line in failed[:10]:
        print(f"FAILED task {i} rc={rc}: {line[:300]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
