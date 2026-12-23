"""Build the self-contained V8 Kaggle notebook (never uploads anything).

The notebook carries the V7 and V8 packages, both notices and the full Apache-2.0
text. Building is refused unless Stage 8A passed for the current `V8_HASH`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import get_git_revision  # noqa: E402
from sb_ctrl_v8 import compute_v8_hash  # noqa: E402
from scripts.v7 import build_v7_submission as v7_build  # noqa: E402

NAME = "sub_v8_release_mpc"
SUB_DIR = REPO_ROOT / "submissions"
PUSH_DIR = REPO_ROOT / "kaggle_push_v8"
V8_FILES = tuple(
    f"sb_ctrl_v8/{n}"
    for n in ("__init__.py", "release_sensor_v8.py", "switched_mpc_v12.py")
)
LEGAL_FILES = {
    "NOTICE_V8_APACHE_2_0.txt": REPO_ROOT / "NOTICE_V8_APACHE_2_0.txt",
    "NOTICE_V7_APACHE_2_0.txt": REPO_ROOT / "NOTICE_V7_APACHE_2_0.txt",
    "LICENSE_APACHE_2_0.txt": REPO_ROOT / "LICENSES/Apache-2.0.txt",
}

CELL2 = '''import hashlib
import os
import pathlib
import sys

import numpy as np

from sb_ctrl_v8 import SwitchedMPCV12Policy, compute_v8_hash

assert compute_v8_hash() == "@V8_HASH@", "V8 package differs from the locked one"
_h = hashlib.sha256()
for _p in sorted(BUNDLE_ROOT.rglob("*.py")):
    _h.update(_p.relative_to(BUNDLE_ROOT).as_posix().encode("utf-8") + b"\\x00")
    _h.update(_p.read_bytes() + b"\\x00")
assert _h.hexdigest()[:16] == "@BUNDLE_HASH@", "bundle differs from the locked one"

COMP_DIR = os.getenv("SB_COMPETITION_DATA_DIR") or next(
    (
        d
        for d in (
            "/kaggle/input/competitions/neurips-2026-smart-buildings",
            "/kaggle/input/neurips-2026-smart-buildings",
        )
        if os.path.isdir(d)
    ),
    "/kaggle/input/competitions/neurips-2026-smart-buildings",
)
for _p in (COMP_DIR, os.path.join(COMP_DIR, "kaggle_evaluation")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from kaggle_evaluation.smart_buildings_inference_server import (
        Policy,
        SmartBuildingsInferenceServer,
    )
except ImportError:
    from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer


class SubmissionPolicy(Policy):
    """Passes each building to a fresh V8 controller."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._inner = SwitchedMPCV12Policy(building_meta_data, action_spec)
        self._cont_shape = tuple(action_spec["continuous_action"].shape)
        self._disc_shape = tuple(action_spec["discrete_action"].shape)

    def get_action(self, obs: np.ndarray):
        raw = self._inner.get_action(obs)
        return {
            "continuous_action": np.asarray(
                raw["continuous_action"], dtype=np.float32
            ).reshape(self._cont_shape),
            "discrete_action": np.asarray(
                raw["discrete_action"], dtype=np.int32
            ).reshape(self._disc_shape),
        }


if __name__ == "__main__":
    SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=COMP_DIR)
'''


def load_bundle() -> dict[str, str]:
    """Read every file the notebook writes out, after the import safety audit."""
    v7_build.verify_locked_hashes()
    v7_build.load_verified_notice(LEGAL_FILES["NOTICE_V7_APACHE_2_0.txt"])
    # The V7 audit and loader read this list when called.
    v7_build.ALL_RUNTIME_FILES = (
        v7_build.V2_MINIMAL_RUNTIME_FILES + v7_build.V7_RUNTIME_FILES + V8_FILES
    )
    v7_build.audit_bundle_ast()
    bundle = v7_build.load_bundle_sources()
    for name, path in LEGAL_FILES.items():
        bundle[name] = path.read_text(encoding="utf-8")
    if "END OF TERMS AND CONDITIONS" not in bundle["LICENSE_APACHE_2_0.txt"]:
        raise RuntimeError("the full Apache-2.0 text is missing")
    return bundle


def build(force: bool) -> dict[str, Any]:
    """Write the script, the notebook and the (unsent) Kaggle folder."""
    v8_hash = compute_v8_hash()
    stage = json.loads(
        (REPO_ROOT / "reports/v8_stage8a/summary.json").read_text(encoding="utf-8")
    )
    if stage["verdict"] != "PASS" or stage["v8_hash"] != v8_hash:
        raise RuntimeError("Stage 8A has not passed for this V8_HASH")
    bundle = load_bundle()
    bundle_hash = v7_build.compute_bundle_hash(bundle)
    git_sha = get_git_revision()
    cell1 = "\n".join(
        [
            "# Self-contained V8 bundle. Third-party Apache-2.0 credit: see the text",
            "# cell above and the NOTICE and LICENSE files written next to the code.",
            f"# v8_hash={v8_hash} | bundle_hash={bundle_hash} | git_sha={git_sha}",
            "import pathlib",
            "import shutil",
            "import sys",
            "",
            "BUNDLE_ROOT = pathlib.Path('./_sb_v8_bundle').resolve()",
            "if BUNDLE_ROOT.exists():",
            "    shutil.rmtree(BUNDLE_ROOT)",
            f"BUNDLE_FILES = {bundle!r}",
            "for rel_path, src_text in BUNDLE_FILES.items():",
            "    target = BUNDLE_ROOT / rel_path",
            "    target.parent.mkdir(parents=True, exist_ok=True)",
            "    target.write_text(src_text, encoding='utf-8')",
            "sys.path.insert(0, str(BUNDLE_ROOT))",
        ]
    )
    cell2 = CELL2.replace("@V8_HASH@", v8_hash).replace("@BUNDLE_HASH@", bundle_hash)
    legal = "\n\n".join(bundle[n].strip() for n in LEGAL_FILES)
    intro = (
        "# Smart Buildings V8: V7 plus empty-room releases\n\n"
        f"`v8_hash` `{v8_hash}` | `bundle_hash` `{bundle_hash}` | `git_sha` `{git_sha}`\n\n"
        "Adapted in part from public Apache-2.0 notebooks. Credits, changes and the "
        f"full license text follow.\n\n```text\n{legal}\n```\n"
    )

    def cell(kind: str, text: str) -> dict[str, Any]:
        base = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
        if kind == "code":
            base.update(execution_count=None, outputs=[])
        return base

    notebook = {
        "cells": [cell("markdown", intro), cell("code", cell1), cell("code", cell2)],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3", "language": "python", "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    meta = {
        "id": "orcunkoraliseri/sb-v8-release-mpc",
        "title": "SB v8 Release MPC",
        "code_file": f"{NAME}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["neurips-2026-smart-buildings"],
        "kernel_sources": [],
        "model_sources": [],
    }
    nb_text = json.dumps(notebook, indent=1) + "\n"
    outputs = {
        SUB_DIR / f"{NAME}.py": f"{cell1}\n\n{cell2}",
        SUB_DIR / f"{NAME}.ipynb": nb_text,
        PUSH_DIR / f"{NAME}.ipynb": nb_text,
        PUSH_DIR / "kernel-metadata.json": json.dumps(meta, indent=2) + "\n",
    }
    for path in outputs:
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists; use --force to rebuild")
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return {
        "v8_hash": v8_hash,
        "bundle_hash": bundle_hash,
        "git_sha": git_sha,
        "notebook_sha256": hashlib.sha256(nb_text.encode()).hexdigest(),
        "files": [str(p.relative_to(REPO_ROOT)) for p in outputs],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        files = load_bundle()
        print("audit PASS", len(files), v7_build.compute_bundle_hash(files))
    else:
        print(json.dumps(build(args.force), indent=2))
