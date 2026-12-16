"""Build isolated self-contained Kaggle V3 submission artifacts (`kaggle_push_v3`)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = (REPO_ROOT / "src").resolve()
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sb_ctrl.experiment import compute_sb_ctrl_hash, get_git_revision
from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry

EXPECTED_V2_HASH = "2992711848bcfa11"
EXPECTED_V3_HASH = "238f96383688d7e3"

V2_RUNTIME_FILES = (
    "sb_ctrl/__init__.py",
    "sb_ctrl/topology.py",
    "sb_ctrl/observer.py",
    "sb_ctrl/observer_v2.py",
    "sb_ctrl/policies/__init__.py",
    "sb_ctrl/policies/supervisory.py",
    "sb_ctrl/policies/hedge.py",
    "sb_ctrl/policies/mpc.py",
    "sb_ctrl/policies/switched_mpc.py",
)

V3_RUNTIME_FILES = (
    "sb_ctrl_v3/__init__.py",
    "sb_ctrl_v3/graph_priors.py",
    "sb_ctrl_v3/observer_v3.py",
    "sb_ctrl_v3/switched_mpc_v7.py",
)

ALL_BUNDLE_FILES = V2_RUNTIME_FILES + V3_RUNTIME_FILES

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


def audit_bundle_ast(src_dir: pathlib.Path = SRC_DIR) -> list[str]:
    """Audit all bundled policy files for forbidden imports and unsafe calls.

    Args:
        src_dir: Source root containing `sb_ctrl/` and `sb_ctrl_v3/`.

    Returns:
        Sorted list of audited relative file paths.

    Raises:
        RuntimeError: If any forbidden import or call is detected.
    """
    violations: list[str] = []
    for rel in ALL_BUNDLE_FILES:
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
    return sorted(ALL_BUNDLE_FILES)


def load_bundle_sources(src_dir: pathlib.Path = SRC_DIR) -> dict[str, str]:
    """Load exact UTF-8 source texts of all runtime bundle files.

    Args:
        src_dir: Source root containing `sb_ctrl/` and `sb_ctrl_v3/`.

    Returns:
        Ordered mapping from relative path (`sb_ctrl/...` or `sb_ctrl_v3/...`) to text.
    """
    return {
        rel: (src_dir / rel).read_text(encoding="utf-8") for rel in ALL_BUNDLE_FILES
    }


def compute_bundle_hash(bundle: dict[str, str]) -> str:
    """Compute deterministic 16-hex SHA-256 matching `compute_v3_hash` over bundle.

    Args:
        bundle: Mapping from relative POSIX path to UTF-8 file text.

    Returns:
        First 16 hex chars of SHA-256 over sorted `(rel, bytes)` pairs.
    """
    h = hashlib.sha256()
    for pkg_name in ("sb_ctrl", "sb_ctrl_v3"):
        prefix = f"{pkg_name}/"
        for rel in sorted(k for k in bundle if k.startswith(prefix)):
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(bundle[rel].encode("utf-8"))
            h.update(b"\0")
    return h.hexdigest()[:16]


def _build_cell1_code(
    bundle: dict[str, str],
    policy_key: str,
    repo_v3_hash: str,
    bundle_hash: str,
    git_sha: str,
) -> str:
    payload_repr = repr(bundle)
    return "\n".join(
        [
            f"# Auto-generated self-contained V3 bundle for `{policy_key}`",
            f"# repo_v3_hash={repo_v3_hash} | bundle_hash={bundle_hash} | "
            f"git_sha={git_sha}",
            "import pathlib",
            "import shutil",
            "import sys",
            "",
            "BUNDLE_ROOT = pathlib.Path('./_sb_v3_bundle').resolve()",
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
    repo_v2_hash: str,
    repo_v3_hash: str,
    bundle_hash: str,
    kwargs_dict: dict[str, Any],
) -> str:
    kwargs_repr = repr(kwargs_dict)
    return "\n".join(
        [
            "import os",
            "import sys",
            "",
            "import numpy as np",
            "",
            "from sb_ctrl_v3 import compute_v3_hash, get_v3_policy_registry",
            "",
            f"EXPECTED_V2_HASH = {repo_v2_hash!r}",
            f"EXPECTED_CODE_HASH = {repo_v3_hash!r}",
            f"EXPECTED_BUNDLE_HASH = {bundle_hash!r}",
            "ACTUAL_BUNDLE_HASH = compute_v3_hash()",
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
            "INNER_CLS = get_v3_policy_registry()[POLICY_KEY]",
            "",
            "class SubmissionPolicy(Policy):",
            '    """Self-contained wrapper delegating to locked V3 policy."""',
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


def build_v3_artifacts(
    policy_key: str,
    kwargs_dict: dict[str, Any],
    name: str,
    kernel_slug: str,
    kernel_title: str,
    force: bool = False,
) -> dict[str, Any]:
    """Build isolated `.py`, `.ipynb`, and `kaggle_push_v3/slotA` artifacts.

    Args:
        policy_key: Registered V3 policy key (`v7_graph_switched_mpc`).
        kwargs_dict: Frozen `policy_kwargs` dictionary.
        name: Base submission filename (`sub_v3_slotA_*`).
        kernel_slug: Kaggle kernel id (`owner/slug`).
        kernel_title: Kaggle kernel title.
        force: Allow overwriting existing V3 artifacts.

    Returns:
        Summary dictionary of written paths and hashes.
    """
    if name.startswith(("sub_final_", "sub_v2_")):
        raise ValueError(f"Refusing to touch locked V1/V2 artifact name: {name!r}")

    reg = get_v3_policy_registry()
    if policy_key not in reg:
        raise KeyError(f"Unknown V3 policy {policy_key!r}; available={sorted(reg)}")

    repo_v2_hash = compute_sb_ctrl_hash()
    repo_v3_hash = compute_v3_hash()
    assert repo_v2_hash == EXPECTED_V2_HASH, (
        f"V2 hash drift: {repo_v2_hash} != {EXPECTED_V2_HASH}"
    )
    assert repo_v3_hash == EXPECTED_V3_HASH, (
        f"V3 hash drift: {repo_v3_hash} != {EXPECTED_V3_HASH}"
    )

    audited = audit_bundle_ast(SRC_DIR)
    bundle = load_bundle_sources(SRC_DIR)
    bundle_hash = compute_bundle_hash(bundle)
    git_sha = get_git_revision()

    cell1 = _build_cell1_code(bundle, policy_key, repo_v3_hash, bundle_hash, git_sha)
    cell2 = _build_cell2_code(
        policy_key, repo_v2_hash, repo_v3_hash, bundle_hash, kwargs_dict
    )

    sub_dir = REPO_ROOT / "submissions"
    push_dir = REPO_ROOT / "kaggle_push_v3" / "slotA"
    sub_dir.mkdir(parents=True, exist_ok=True)
    push_dir.mkdir(parents=True, exist_ok=True)

    py_path = sub_dir / f"{name}.py"
    ipynb_path = sub_dir / f"{name}.ipynb"
    push_ipynb = push_dir / f"{name}.ipynb"
    meta_path = push_dir / "kernel-metadata.json"

    for p in (py_path, ipynb_path, push_ipynb, meta_path):
        if p.exists() and not force:
            raise FileExistsError(f"Refusing to overwrite {p} without --force")

    py_content = (
        "\n\n".join(
            [
                '"""Self-contained Kaggle Smart Buildings V3 submission script."""',
                cell1,
                cell2,
            ]
        )
        + "\n"
    )
    py_path.write_text(py_content, encoding="utf-8", newline="\n")

    nb_payload = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Smart Buildings Competition — `{policy_key}` (V3)\n",
                    f"- `code_hash`: `{repo_v3_hash}` | `v2_hash`: `{repo_v2_hash}` | "
                    f"`bundle_hash`: `{bundle_hash}` | `git_sha`: `{git_sha}`\n",
                    f"- `policy_kwargs`: `{json.dumps(kwargs_dict, sort_keys=True)}`\n",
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
        "repo_v2_hash": repo_v2_hash,
        "repo_v3_hash": repo_v3_hash,
        "bundle_hash": bundle_hash,
        "audited_files": len(audited),
        "git_sha": git_sha,
    }


def main() -> None:
    """CLI entry point for building isolated Kaggle V3 artifacts."""
    parser = argparse.ArgumentParser(description="Build isolated Kaggle V3 artifacts.")
    parser.add_argument("--policy", default="v7_graph_switched_mpc")
    parser.add_argument("--kwargs-json", default="{}")
    parser.add_argument("--name", default="sub_v3_slotA_graph_switched_mpc")
    parser.add_argument("--kernel-slug", default="orcunkoraliseri/sb-v3-slota-v7-mpc")
    parser.add_argument("--kernel-title", default="SB v3 SlotA v7 Graph Switched MPC")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        audited = audit_bundle_ast(SRC_DIR)
        bundle = load_bundle_sources(SRC_DIR)
        print(
            json.dumps(
                {
                    "audit": "PASS",
                    "audited_files": len(audited),
                    "repo_v2_hash": compute_sb_ctrl_hash(),
                    "repo_v3_hash": compute_v3_hash(),
                    "bundle_hash": compute_bundle_hash(bundle),
                },
                indent=2,
            )
        )
        return

    res = build_v3_artifacts(
        policy_key=args.policy,
        kwargs_dict=json.loads(args.kwargs_json),
        name=args.name,
        kernel_slug=args.kernel_slug,
        kernel_title=args.kernel_title,
        force=args.force,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
