"""Build self-contained Kaggle submission `.py` and `.ipynb` artifacts from `src/sb_ctrl`."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash, get_git_revision
from sb_ctrl.io import assert_no_smart_buildings_import
from sb_ctrl.policies import get_policy_registry

BUNDLE_FILES = (
    "__init__.py",
    "topology.py",
    "observer.py",
    "observer_v2.py",
    "policies/__init__.py",
    "policies/supervisory.py",
    "policies/hedge.py",
    "policies/mpc.py",
    "policies/switched_mpc.py",
)


def _load_bundle_sources() -> dict[str, str]:
    pkg_dir = SRC_DIR / "sb_ctrl"
    return {rel: (pkg_dir / rel).read_text(encoding="utf-8") for rel in BUNDLE_FILES}


def _build_cell1_code(bundle: dict[str, str], policy_key: str, code_hash: str, git_sha: str) -> str:
    payload_repr = repr(bundle)
    return "\n".join(
        [
            f"# Auto-generated self-contained bundle for `{policy_key}`",
            f"# code_hash={code_hash} | git_sha={git_sha}",
            "import os",
            "import pathlib",
            "import sys",
            "",
            "BUNDLE_ROOT = pathlib.Path('./_sb_bundle').resolve()",
            f"BUNDLE_FILES = {payload_repr}",
            "for rel_path, src_text in BUNDLE_FILES.items():",
            "    target = BUNDLE_ROOT / 'sb_ctrl' / rel_path",
            "    target.parent.mkdir(parents=True, exist_ok=True)",
            "    target.write_text(src_text, encoding='utf-8')",
            "",
            "if str(BUNDLE_ROOT) not in sys.path:",
            "    sys.path.insert(0, str(BUNDLE_ROOT))",
        ]
    )


def _build_cell2_code(policy_key: str, code_hash: str, kwargs_dict: dict[str, object]) -> str:
    kwargs_repr = repr(kwargs_dict)
    return "\n".join(
        [
            "import os",
            "import sys",
            "",
            "import numpy as np",
            "",
            "from sb_ctrl.policies import get_policy_registry",
            "",
            "COMP_DIR = os.getenv('SB_COMPETITION_DATA_DIR')",
            "if not COMP_DIR:",
            "    for _cand in ('/kaggle/input/competitions/neurips-2026-smart-buildings', '/kaggle/input/neurips-2026-smart-buildings'):",
            "        if os.path.isdir(_cand):",
            "            COMP_DIR = _cand",
            "            break",
            "    else:",
            "        COMP_DIR = '/kaggle/input/competitions/neurips-2026-smart-buildings'",
            "if os.path.isdir(COMP_DIR):",
            "    for _p in (COMP_DIR, os.path.join(COMP_DIR, 'kaggle_evaluation')):",
            "        if os.path.isdir(_p) and _p not in sys.path:",
            "            sys.path.insert(0, _p)",
            "",
            "try:",
            "    from kaggle_evaluation.smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer",
            "except ImportError:",
            "    from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer",
            "",
            f"POLICY_KEY = {policy_key!r}",
            f"POLICY_KWARGS = {kwargs_repr}",
            f"EXPECTED_CODE_HASH = {code_hash!r}",
            "",
            "INNER_CLS = get_policy_registry()[POLICY_KEY]",
            "",
            "class SubmissionPolicy(Policy):",
            '    """Self-contained competition wrapper delegating to verified sb_ctrl policy."""',
            "",
            "    def __init__(self, building_meta_data, action_spec):",
            "        super().__init__(building_meta_data, action_spec)",
            "        self._inner = INNER_CLS(building_meta_data, action_spec, **POLICY_KWARGS) if POLICY_KWARGS else INNER_CLS(building_meta_data, action_spec)",
            "        self._cont_shape = tuple(action_spec['continuous_action'].shape)",
            "        self._disc_shape = tuple(action_spec['discrete_action'].shape)",
            "",
            "    def get_action(self, obs: np.ndarray):",
            "        raw = self._inner.get_action(obs)",
            "        cont = np.asarray(raw['continuous_action'], dtype=np.float32).reshape(self._cont_shape)",
            "        disc = np.asarray(raw['discrete_action'], dtype=np.int32).reshape(self._disc_shape)",
            "        return {'continuous_action': cont, 'discrete_action': disc}",
            "",
            "if __name__ == '__main__':",
            "    SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=COMP_DIR)",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone Kaggle `.py` and `.ipynb` submission.")
    parser.add_argument("--policy", default="supervisory_v4_tight")
    parser.add_argument("--kwargs-json", default="{}")
    parser.add_argument("--name", default="sub_v2_candidate")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing submission artifact or a locked sub_final_* name.",
    )
    args = parser.parse_args()

    if args.name.startswith("sub_final_") and not args.force:
        raise ValueError(
            f"Refusing to write locked final name {args.name!r} without --force. "
            "Use a versioned name (e.g. sub_v2_slotA_switched_mpc)."
        )

    reg = get_policy_registry()
    if args.policy not in reg:
        raise KeyError(f"Unknown policy {args.policy!r}; available={sorted(reg)}")
    kwargs_dict = json.loads(args.kwargs_json)

    for rel in BUNDLE_FILES:
        assert_no_smart_buildings_import(SRC_DIR / "sb_ctrl" / rel)

    code_hash = compute_sb_ctrl_hash()
    git_sha = get_git_revision()
    bundle = _load_bundle_sources()

    cell1 = _build_cell1_code(bundle, args.policy, code_hash, git_sha)
    cell2 = _build_cell2_code(args.policy, code_hash, kwargs_dict)

    sub_dir = REPO_ROOT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)

    py_path = sub_dir / f"{args.name}.py"
    ipynb_path = sub_dir / f"{args.name}.ipynb"
    if not args.force and (py_path.exists() or ipynb_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing submission artifact ({py_path.name} / {ipynb_path.name}) without --force."
        )
    py_content = "\n\n".join(
        [
            '"""Self-contained Kaggle Smart Buildings submission script."""',
            cell1,
            cell2,
        ]
    ) + "\n"
    py_path.write_text(py_content, encoding="utf-8", newline="\n")

    nb_payload = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Smart Buildings Competition — `{args.policy}`\n",
                    f"- `code_hash`: `{code_hash}` | `git_sha`: `{git_sha}` | `policy_kwargs`: `{json.dumps(kwargs_dict, sort_keys=True)}`\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in cell1.splitlines()],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in cell2.splitlines()],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    ipynb_path.write_text(json.dumps(nb_payload, indent=2), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "py": str(py_path),
                "ipynb": str(ipynb_path),
                "policy": args.policy,
                "code_hash": code_hash,
                "git_sha": git_sha,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
