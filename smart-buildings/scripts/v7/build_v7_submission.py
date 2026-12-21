"""Build isolated self-contained Kaggle V7 submission artifacts (`kaggle_push_v7`)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash, get_git_revision
from sb_ctrl_v3 import compute_v3_hash
from sb_ctrl_v4 import compute_v4_hash
from sb_ctrl_v5 import compute_v5_hash
from sb_ctrl_v6 import compute_v6_hash
from sb_ctrl_v7 import (
    V7A_STABLE_PER_AHU_KWARGS,
    SwitchedMPCV11Policy,
    compute_v7_hash,
    get_v7_policy_registry,
)

EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"
EXPECTED_V4_HASH = "d5418871dc2730fc"
EXPECTED_V5_HASH = "ef36608fea4efe6a"
EXPECTED_V6_HASH = "074d6bede30ca821"
EXPECTED_V7_HASH = "ec3490f849fe6378"

NOTICE_PATH = REPO_ROOT / "NOTICE_V7_APACHE_2_0.txt"
REQUIRED_NOTICE_TOKENS = (
    "Apache License, Version 2.0",
    "https://www.apache.org/licenses/LICENSE-2.0",
    "fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916",
    "zhk567/smart-buildings-fused-heat-balance-controller",
    "vitorhugobarbedo/round-2-v9",
    "nmindui/smartbuildingbynmindui",
    "mors1337/sb26-stop-heating",
)

V2_MINIMAL_RUNTIME_FILES = (
    "sb_ctrl/__init__.py",
    "sb_ctrl/topology.py",
    "sb_ctrl/observer.py",
    "sb_ctrl/policies/__init__.py",
    "sb_ctrl/policies/supervisory.py",
)

V7_RUNTIME_FILES = (
    "sb_ctrl_v7/__init__.py",
    "sb_ctrl_v7/observer_v7.py",
    "sb_ctrl_v7/lead_tuner_v7.py",
    "sb_ctrl_v7/plant_solver_v7.py",
    "sb_ctrl_v7/switched_mpc_v11.py",
)

ALL_RUNTIME_FILES = V2_MINIMAL_RUNTIME_FILES + V7_RUNTIME_FILES

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "smart_buildings",
        "urllib",
        "requests",
        "http",
        "socket",
        "subprocess",
        "ftplib",
        "ssl",
        "shutil",
        "pickle",
        "dill",
        "cloudpickle",
    }
)
FORBIDDEN_CALL_NAMES = frozenset({"eval", "exec", "open"})
FORBIDDEN_ATTR_CALLS = frozenset({"write_text", "write_bytes", "unlink", "rmdir"})


def load_verified_notice(notice_path: pathlib.Path = NOTICE_PATH) -> str:
    """Load and validate the Apache-2.0 attribution notice text.

    Args:
        notice_path: Path to `NOTICE_V7_APACHE_2_0.txt`.

    Returns:
        UTF-8 text of the verified attribution notice.

    Raises:
        RuntimeError: If the notice file is missing or lacks required credits.
    """
    if not notice_path.is_file():
        raise RuntimeError(f"Missing Apache-2.0 attribution notice: {notice_path}")
    text = notice_path.read_text(encoding="utf-8").strip()
    missing = [tok for tok in REQUIRED_NOTICE_TOKENS if tok not in text]
    if missing:
        raise RuntimeError(f"Attribution notice missing tokens: {missing}")
    return text


def verify_locked_hashes() -> dict[str, str]:
    """Verify all frozen V2–V7 package hashes remain bit-for-bit intact.

    Returns:
        Dictionary of verified package hashes (`v2` through `v7`).

    Raises:
        AssertionError: If any locked package hash drifted.
    """
    actual = {
        "v2": compute_sb_ctrl_hash(),
        "v3": compute_v3_hash(),
        "v4": compute_v4_hash(),
        "v5": compute_v5_hash(),
        "v6": compute_v6_hash(),
        "v7": compute_v7_hash(),
    }
    expected = {
        "v2": EXPECTED_V2_HASH,
        "v3": EXPECTED_V3_HASH,
        "v4": EXPECTED_V4_HASH,
        "v5": EXPECTED_V5_HASH,
        "v6": EXPECTED_V6_HASH,
        "v7": EXPECTED_V7_HASH,
    }
    for key, exp in expected.items():
        if actual[key] != exp:
            raise AssertionError(f"Locked {key} hash drift: {actual[key]} != {exp}")
    return actual


def audit_bundle_ast(src_dir: pathlib.Path = SRC_DIR) -> list[str]:
    """Audit all bundled V7 runtime files for forbidden imports and calls.

    Args:
        src_dir: Source root containing `sb_ctrl/` and `sb_ctrl_v7/`.

    Returns:
        Sorted list of audited relative file paths.

    Raises:
        RuntimeError: If any forbidden import or call is detected.
    """
    violations: list[str] = []
    for rel in ALL_RUNTIME_FILES:
        path = src_dir / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in FORBIDDEN_IMPORT_ROOTS:
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".", 1)[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(f"{rel}:{node.lineno} from {mod}")
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id in FORBIDDEN_CALL_NAMES
                ):
                    violations.append(f"{rel}:{node.lineno} call {node.func.id}()")
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in FORBIDDEN_ATTR_CALLS
                ):
                    violations.append(f"{rel}:{node.lineno} call .{node.func.attr}()")
    if violations:
        raise RuntimeError(f"AST security audit failed: {violations}")
    return sorted(ALL_RUNTIME_FILES)


def load_bundle_sources(
    src_dir: pathlib.Path = SRC_DIR,
    notice_text: str | None = None,
) -> dict[str, str]:
    """Load exact UTF-8 source texts for all bundled runtime files plus NOTICE.

    Args:
        src_dir: Source root containing `sb_ctrl/` and `sb_ctrl_v7/`.
        notice_text: Optional verbatim Apache-2.0 notice text to include.

    Returns:
        Ordered mapping from relative POSIX path to UTF-8 text.
    """
    bundle = {
        rel: (src_dir / rel).read_text(encoding="utf-8") for rel in ALL_RUNTIME_FILES
    }
    if notice_text is not None:
        bundle["NOTICE_V7_APACHE_2_0.txt"] = notice_text + "\n"
    return bundle


def compute_bundle_hash(bundle: dict[str, str]) -> str:
    """Compute deterministic 16-hex SHA-256 over all Python runtime bundle files.

    Args:
        bundle: Mapping from relative POSIX path to UTF-8 file text.

    Returns:
        First 16 hex chars of SHA-256 over sorted Python `(rel, utf8)` pairs.
    """
    h = hashlib.sha256()
    for rel in sorted(k for k in bundle if k.endswith(".py")):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(bundle[rel].encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _build_cell1_code(
    bundle: dict[str, str],
    policy_key: str,
    repo_v7_hash: str,
    bundle_hash: str,
    git_sha: str,
) -> str:
    """Render Cell 1 code that extracts the self-contained V7 runtime bundle."""
    payload_repr = repr(bundle)
    return "\n".join(
        [
            f"# Auto-generated self-contained V7 bundle for `{policy_key}`",
            "# Apache-2.0 attribution: see top Markdown cell and",
            "# extracted NOTICE_V7_APACHE_2_0.txt inside ./_sb_v7_bundle.",
            f"# repo_v7_hash={repo_v7_hash} | bundle_hash={bundle_hash} | "
            f"git_sha={git_sha}",
            "import pathlib",
            "import shutil",
            "import sys",
            "",
            "BUNDLE_ROOT = pathlib.Path('./_sb_v7_bundle').resolve()",
            "if BUNDLE_ROOT.exists():",
            "    shutil.rmtree(BUNDLE_ROOT)",
            f"BUNDLE_FILES = {payload_repr}",
            "for rel_path, src_text in BUNDLE_FILES.items():",
            "    target = BUNDLE_ROOT / rel_path",
            "    target.parent.mkdir(parents=True, exist_ok=True)",
            "    target.write_text(src_text, encoding='utf-8')",
            "",
            "if str(BUNDLE_ROOT) not in sys.path:",
            "    sys.path.insert(0, str(BUNDLE_ROOT))",
        ]
    )


def _build_cell2_code(
    policy_key: str,
    hashes: dict[str, str],
    bundle_hash: str,
    kwargs_dict: dict[str, Any],
) -> str:
    """Render Cell 2 code that verifies hashes and runs the Kaggle server."""
    kwargs_repr = repr(kwargs_dict)
    return "\n".join(
        [
            "import hashlib",
            "import os",
            "import pathlib",
            "import sys",
            "",
            "import numpy as np",
            "",
            "from sb_ctrl_v7 import compute_v7_hash, get_v7_policy_registry",
            "",
            f"EXPECTED_V2_HASH = {hashes['v2']!r}",
            f"EXPECTED_V7_HASH = {hashes['v7']!r}",
            f"EXPECTED_BUNDLE_HASH = {bundle_hash!r}",
            "ACTUAL_V7_HASH = compute_v7_hash()",
            "assert ACTUAL_V7_HASH == EXPECTED_V7_HASH, (",
            "    f'V7 hash mismatch: {ACTUAL_V7_HASH} != {EXPECTED_V7_HASH}'",
            ")",
            "",
            "_bundle_root = pathlib.Path('./_sb_v7_bundle').resolve()",
            "_bh = hashlib.sha256()",
            "for _p in sorted(_bundle_root.rglob('*.py')):",
            "    _rel = _p.relative_to(_bundle_root).as_posix()",
            "    _bh.update(_rel.encode('utf-8'))",
            "    _bh.update(b'\\x00')",
            "    _bh.update(_p.read_bytes())",
            "    _bh.update(b'\\x00')",
            "ACTUAL_BUNDLE_HASH = _bh.hexdigest()[:16]",
            "assert ACTUAL_BUNDLE_HASH == EXPECTED_BUNDLE_HASH, (",
            "    f'Bundle hash mismatch: {ACTUAL_BUNDLE_HASH}'",
            "    f' != {EXPECTED_BUNDLE_HASH}'",
            ")",
            "",
            "COMP_DIR = os.getenv('SB_COMPETITION_DATA_DIR')",
            "if not COMP_DIR:",
            "    for _cand in (",
            "        '/kaggle/input/competitions/neurips-2026-smart-buildings',",
            "        '/kaggle/input/neurips-2026-smart-buildings',",
            "    ):",
            "        if os.path.isdir(_cand):",
            "            COMP_DIR = _cand",
            "            break",
            "    else:",
            "        COMP_DIR = (",
            "            '/kaggle/input/competitions/neurips-2026-smart-buildings'",
            "        )",
            "if os.path.isdir(COMP_DIR):",
            "    for _p in (COMP_DIR, os.path.join(COMP_DIR, 'kaggle_evaluation')):",
            "        if os.path.isdir(_p) and _p not in sys.path:",
            "            sys.path.insert(0, _p)",
            "",
            "try:",
            "    from kaggle_evaluation.smart_buildings_inference_server import (",
            "        Policy,",
            "        SmartBuildingsInferenceServer,",
            "    )",
            "except ImportError:",
            "    from smart_buildings_inference_server import (",
            "        Policy,",
            "        SmartBuildingsInferenceServer,",
            "    )",
            "",
            f"POLICY_KEY = {policy_key!r}",
            f"POLICY_KWARGS = {kwargs_repr}",
            "INNER_CLS = get_v7_policy_registry()[POLICY_KEY]",
            "",
            "class SubmissionPolicy(Policy):",
            '    """Self-contained wrapper delegating to locked V7 policy."""',
            "",
            "    def __init__(self, building_meta_data, action_spec):",
            "        super().__init__(building_meta_data, action_spec)",
            "        self._inner = (",
            "            INNER_CLS(building_meta_data, action_spec, **POLICY_KWARGS)",
            "            if POLICY_KWARGS",
            "            else INNER_CLS(building_meta_data, action_spec)",
            "        )",
            "        self._cont_shape = tuple(action_spec['continuous_action'].shape)",
            "        self._disc_shape = tuple(action_spec['discrete_action'].shape)",
            "",
            "    def get_action(self, obs: np.ndarray):",
            "        raw = self._inner.get_action(obs)",
            "        cont = np.asarray(",
            "            raw['continuous_action'], dtype=np.float32",
            "        ).reshape(self._cont_shape)",
            "        disc = np.asarray(",
            "            raw['discrete_action'], dtype=np.int32",
            "        ).reshape(self._disc_shape)",
            "        return {'continuous_action': cont, 'discrete_action': disc}",
            "",
            "if __name__ == '__main__':",
            "    SmartBuildingsInferenceServer(SubmissionPolicy).run(",
            "        competition_data_folder=COMP_DIR",
            "    )",
        ]
    )


def build_v7_artifacts(
    policy_key: str,
    kwargs_dict: dict[str, Any],
    name: str,
    kernel_slug: str,
    kernel_title: str,
    slot_dir: str = "slotA",
    force: bool = False,
) -> dict[str, Any]:
    """Build isolated `.py`, `.ipynb`, and `kaggle_push_v7/<slot_dir>` artifacts.

    Args:
        policy_key: Registered V7 policy key (`v11_stable_physics_mpc`).
        kwargs_dict: Frozen `policy_kwargs` dictionary (`V7a_StablePerAhu`).
        name: Base submission filename (`sub_v7_*`).
        kernel_slug: Kaggle kernel id (`owner/slug`).
        kernel_title: Kaggle kernel title.
        slot_dir: Subdirectory under `kaggle_push_v7/` (default `slotA`).
        force: Allow overwriting existing V7 artifacts.

    Returns:
        Summary dictionary of written paths, hashes, and verification metadata.
    """
    locked_prefixes = ("sub_final_", "sub_v2_", "sub_v3_", "sub_v4_")
    if name.startswith(locked_prefixes):
        raise ValueError(f"Refusing to touch locked prior artifact name: {name!r}")

    reg = get_v7_policy_registry()
    if policy_key not in reg:
        raise KeyError(f"Unknown V7 policy {policy_key!r}; available={sorted(reg)}")

    hashes = verify_locked_hashes()
    notice_text = load_verified_notice(NOTICE_PATH)
    audited = audit_bundle_ast(SRC_DIR)
    bundle = load_bundle_sources(SRC_DIR, notice_text=notice_text)
    bundle_hash = compute_bundle_hash(bundle)
    git_sha = get_git_revision()

    cell1 = _build_cell1_code(bundle, policy_key, hashes["v7"], bundle_hash, git_sha)
    cell2 = _build_cell2_code(policy_key, hashes, bundle_hash, kwargs_dict)

    sub_dir = REPO_ROOT / "submissions"
    push_dir = REPO_ROOT / "kaggle_push_v7" / slot_dir
    sub_dir.mkdir(parents=True, exist_ok=True)
    push_dir.mkdir(parents=True, exist_ok=True)

    py_path = sub_dir / f"{name}.py"
    ipynb_path = sub_dir / f"{name}.ipynb"
    push_ipynb = push_dir / f"{name}.ipynb"
    meta_path = push_dir / "kernel-metadata.json"

    for p in (py_path, ipynb_path, push_ipynb, meta_path):
        if p.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite {p} without --force")

    py_doc = (
        '"""Self-contained Kaggle Smart Buildings V7 submission script.\n\n'
        + notice_text
        + '\n"""'
    )
    py_content = "\n\n".join([py_doc, cell1, cell2]) + "\n"
    py_path.write_text(py_content, encoding="utf-8", newline="\n")

    md_lines = [
        f"# Smart Buildings Competition — `{policy_key}` (V7, `V7a_StablePerAhu`)\n",
        "\n",
        f"- `v7_hash`: `{hashes['v7']}` | `v2_hash`: `{hashes['v2']}` | "
        f"`bundle_hash`: `{bundle_hash}` | `git_sha`: `{git_sha}`\n",
        "- **Stage 7B Holdout Decision:** `PROMOTE_V7_SLOT_A_RULE_B` "
        "(pre-registered Amendment A3 Kaggle Entry Rule B `PASS 5/5`; "
        "Rule A `FAIL` on 1 longitudinal peak `3.79 K > 3.50 K`, so "
        "`tail_safe_claim = False`)\n",
        "- **Final 2-Slot Portfolio:** `V7a_StablePerAhu` (Slot A) + "
        "Locked `V3` (`59971136`, Public LB `0.01000`, Slot B hedge)\n",
        f"- `policy_kwargs`: `{json.dumps(kwargs_dict, sort_keys=True)}`\n",
        "\n",
        "## Apache-2.0 Attribution & Modification Notice\n",
        "\n",
        "```text\n",
        *[line + "\n" for line in notice_text.splitlines()],
        "```\n",
    ]

    nb_payload = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": md_lines,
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
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_text = json.dumps(nb_payload, indent=2) + "\n"
    ipynb_path.write_text(nb_text, encoding="utf-8", newline="\n")
    push_ipynb.write_text(nb_text, encoding="utf-8", newline="\n")

    meta_payload = {
        "id": kernel_slug,
        "title": kernel_title,
        "code_file": f"{name}.ipynb",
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
    meta_path.write_text(
        json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return {
        "py": str(py_path),
        "ipynb": str(ipynb_path),
        "push_ipynb": str(push_ipynb),
        "kernel_metadata": str(meta_path),
        "policy": policy_key,
        "policy_kwargs": kwargs_dict,
        "locked_hashes": hashes,
        "bundle_hash": bundle_hash,
        "audited_files": len(audited),
        "notice_sha256": hashlib.sha256(notice_text.encode("utf-8")).hexdigest()[:16],
        "git_sha": git_sha,
    }


def main() -> None:
    """CLI entry point for building isolated Kaggle V7 submission artifacts."""
    parser = argparse.ArgumentParser(description="Build isolated Kaggle V7 artifacts.")
    parser.add_argument("--policy", default=SwitchedMPCV11Policy.name)
    parser.add_argument(
        "--kwargs-json",
        default=json.dumps(V7A_STABLE_PER_AHU_KWARGS, sort_keys=True),
    )
    parser.add_argument("--name", default="sub_v7_slotA_stable_physics_mpc")
    parser.add_argument(
        "--kernel-slug",
        default="orcunkoraliseri/sb-v7-slota-v11-stable-physics-mpc",
    )
    parser.add_argument(
        "--kernel-title", default="SB v7 SlotA v11 Stable Physics MPC"
    )
    parser.add_argument("--slot-dir", default="slotA")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        hashes = verify_locked_hashes()
        notice_text = load_verified_notice(NOTICE_PATH)
        audited = audit_bundle_ast(SRC_DIR)
        bundle = load_bundle_sources(SRC_DIR, notice_text=notice_text)
        print(
            json.dumps(
                {
                    "audit": "PASS",
                    "audited_files": len(audited),
                    "locked_hashes": hashes,
                    "bundle_hash": compute_bundle_hash(bundle),
                },
                indent=2,
            )
        )
        return

    res = build_v7_artifacts(
        policy_key=args.policy,
        kwargs_dict=json.loads(args.kwargs_json),
        name=args.name,
        kernel_slug=args.kernel_slug,
        kernel_title=args.kernel_title,
        slot_dir=args.slot_dir,
        force=args.force,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
