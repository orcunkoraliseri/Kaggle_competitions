"""Build isolated self-contained Kaggle V9 submission artifacts (`kaggle_push_v9`)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import compute_sb_ctrl_hash, get_git_revision  # noqa: E402
from sb_ctrl_v3 import compute_v3_hash  # noqa: E402
from sb_ctrl_v4 import compute_v4_hash  # noqa: E402
from sb_ctrl_v5 import compute_v5_hash  # noqa: E402
from sb_ctrl_v6 import compute_v6_hash  # noqa: E402
from sb_ctrl_v7 import compute_v7_hash  # noqa: E402
from sb_ctrl_v8 import compute_v8_hash  # noqa: E402
from sb_ctrl_v9 import SwitchedMPCV13Policy, compute_v9_hash  # noqa: E402
from scripts.v7.build_v7_submission import (  # noqa: E402
    EXPECTED_V2_HASH,
    EXPECTED_V3_HASH,
    EXPECTED_V4_HASH,
    EXPECTED_V5_HASH,
    EXPECTED_V6_HASH,
    EXPECTED_V7_HASH,
    FORBIDDEN_ATTR_CALLS,
    FORBIDDEN_CALL_NAMES,
    FORBIDDEN_IMPORT_ROOTS,
    V2_MINIMAL_RUNTIME_FILES,
    V7_RUNTIME_FILES,
    compute_bundle_hash,
    load_verified_notice as load_verified_v7_notice,
)

EXPECTED_V8_HASH: str = "d86d73ab834ead80"
EXPECTED_V9_HASH: str = "472ff455d94cce8a"

NOTICE_V9_PATH: pathlib.Path = REPO_ROOT / "NOTICE_V9_APACHE_2_0.txt"
NOTICE_V7_PATH: pathlib.Path = REPO_ROOT / "NOTICE_V7_APACHE_2_0.txt"
APACHE_LICENSE_PATH: pathlib.Path = REPO_ROOT / "LICENSES" / "Apache-2.0.txt"

REQUIRED_V9_NOTICE_TOKENS: tuple[str, ...] = (
    "Apache License, Version 2.0",
    "fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916",
    "zhk567/smart-buildings-fused-heat-balance-controller",
    "vitorhugobarbedo/round-2-v9",
    "nmindui/smartbuildingbynmindui",
    "https://www.kaggle.com/datasets/mors1337/sb26-stop-heating",
    "NOT a clean-room implementation",
    "Section 4(b)",
)
REQUIRED_LICENSE_TOKENS: tuple[str, ...] = (
    "Apache License",
    "Version 2.0, January 2004",
    "END OF TERMS AND CONDITIONS",
)

V9_RUNTIME_FILES: tuple[str, ...] = (
    "sb_ctrl_v9/__init__.py",
    "sb_ctrl_v9/release_sensor_v9.py",
    "sb_ctrl_v9/switched_mpc_v13.py",
)
ALL_V9_RUNTIME_FILES: tuple[str, ...] = (
    V2_MINIMAL_RUNTIME_FILES + V7_RUNTIME_FILES + V9_RUNTIME_FILES
)


def load_verified_v9_notice(notice_path: pathlib.Path = NOTICE_V9_PATH) -> str:
    """Load and validate the V9 Apache-2.0 attribution and changes notice.

    Args:
        notice_path: Path to `NOTICE_V9_APACHE_2_0.txt`.

    Returns:
        UTF-8 text of the verified V9 attribution notice.

    Raises:
        RuntimeError: If the notice file is missing or lacks required credits.
    """
    if not notice_path.is_file():
        raise RuntimeError(f"Missing V9 Apache-2.0 notice: {notice_path}")
    text = notice_path.read_text(encoding="utf-8").strip()
    missing = [tok for tok in REQUIRED_V9_NOTICE_TOKENS if tok not in text]
    if missing:
        raise RuntimeError(f"V9 notice missing tokens: {missing}")
    return text


def load_verified_apache_license(
    license_path: pathlib.Path = APACHE_LICENSE_PATH,
) -> str:
    """Load and validate the verbatim Apache-2.0 license text.

    Args:
        license_path: Path to `LICENSES/Apache-2.0.txt`.

    Returns:
        UTF-8 text of the full Apache License, Version 2.0.

    Raises:
        RuntimeError: If the license file is missing or incomplete.
    """
    if not license_path.is_file():
        raise RuntimeError(f"Missing Apache-2.0 license text: {license_path}")
    text = license_path.read_text(encoding="utf-8").strip()
    missing = [tok for tok in REQUIRED_LICENSE_TOKENS if tok not in text]
    if missing:
        raise RuntimeError(f"Apache-2.0 license missing tokens: {missing}")
    return text


def verify_locked_v9_hashes() -> dict[str, str]:
    """Verify all frozen V2-V9 package hashes remain bit-for-bit intact.

    Returns:
        Dictionary mapping version keys (`v2` through `v9`) to verified hashes.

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
        "v8": compute_v8_hash(),
        "v9": compute_v9_hash(),
    }
    expected = {
        "v2": EXPECTED_V2_HASH,
        "v3": EXPECTED_V3_HASH,
        "v4": EXPECTED_V4_HASH,
        "v5": EXPECTED_V5_HASH,
        "v6": EXPECTED_V6_HASH,
        "v7": EXPECTED_V7_HASH,
        "v8": EXPECTED_V8_HASH,
        "v9": EXPECTED_V9_HASH,
    }
    for key, exp in expected.items():
        if actual[key] != exp:
            raise AssertionError(f"Locked {key} hash drift: {actual[key]} != {exp}")
    return actual


def audit_v9_bundle_ast(src_dir: pathlib.Path = SRC_DIR) -> list[str]:
    """Audit all 13 bundled V9 runtime files for forbidden imports and calls.

    Args:
        src_dir: Source root containing `sb_ctrl/`, `sb_ctrl_v7/`, `sb_ctrl_v9/`.

    Returns:
        Sorted list of audited relative file paths.

    Raises:
        RuntimeError: If any forbidden import or call is detected.
    """
    violations: list[str] = []
    for rel in ALL_V9_RUNTIME_FILES:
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
    return sorted(ALL_V9_RUNTIME_FILES)


def load_v9_bundle_sources(
    src_dir: pathlib.Path = SRC_DIR,
    notice_v9: str | None = None,
    notice_v7: str | None = None,
    apache_license: str | None = None,
) -> dict[str, str]:
    """Load UTF-8 source texts for all 13 V9 runtime files plus legal texts.

    Args:
        src_dir: Source root directory.
        notice_v9: Optional verbatim `NOTICE_V9_APACHE_2_0.txt` text.
        notice_v7: Optional verbatim `NOTICE_V7_APACHE_2_0.txt` text.
        apache_license: Optional verbatim `LICENSES/Apache-2.0.txt` text.

    Returns:
        Ordered mapping from relative POSIX path to UTF-8 text.
    """
    bundle = {
        rel: (src_dir / rel).read_text(encoding="utf-8")
        for rel in ALL_V9_RUNTIME_FILES
    }
    if notice_v9 is not None:
        bundle["NOTICE_V9_APACHE_2_0.txt"] = notice_v9 + "\n"
    if notice_v7 is not None:
        bundle["NOTICE_V7_APACHE_2_0.txt"] = notice_v7 + "\n"
    if apache_license is not None:
        bundle["LICENSES/Apache-2.0.txt"] = apache_license + "\n"
    return bundle


def _build_cell1_code(
    bundle: dict[str, str],
    policy_key: str,
    repo_v9_hash: str,
    bundle_hash: str,
    git_sha: str,
) -> str:
    """Render Cell 1 code that extracts the self-contained V9 runtime bundle.

    Args:
        bundle: Mapping from relative POSIX path to UTF-8 file text.
        policy_key: Policy identifier (`v13_bounded_release_mpc`).
        repo_v9_hash: Verified `V9_HASH`.
        bundle_hash: Verified 16-hex Python bundle hash.
        git_sha: Short git commit SHA.

    Returns:
        Python source string for notebook Cell 1.
    """
    payload_repr = repr(bundle)
    return "\n".join(
        [
            f"# Auto-generated self-contained V9 bundle for `{policy_key}`",
            "# Apache-2.0 attribution and full license: see Cell 0 Markdown and",
            "# extracted NOTICE_V9_APACHE_2_0.txt, NOTICE_V7_APACHE_2_0.txt,",
            "# and LICENSES/Apache-2.0.txt inside ./_sb_v9_bundle.",
            f"# repo_v9_hash={repo_v9_hash} | bundle_hash={bundle_hash} | "
            f"git_sha={git_sha}",
            "import pathlib",
            "import shutil",
            "import sys",
            "",
            "BUNDLE_ROOT = pathlib.Path('./_sb_v9_bundle').resolve()",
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
    hashes: dict[str, str],
    bundle_hash: str,
) -> str:
    """Render Cell 2 code that verifies V7/V9/bundle hashes and starts server.

    Args:
        hashes: Verified locked package hashes dictionary.
        bundle_hash: Verified 16-hex Python bundle hash.

    Returns:
        Python source string for notebook Cell 2.
    """
    return "\n".join(
        [
            "import hashlib",
            "import os",
            "import pathlib",
            "import sys",
            "",
            "import numpy as np",
            "",
            "from sb_ctrl_v7 import compute_v7_hash",
            "from sb_ctrl_v9 import SwitchedMPCV13Policy, compute_v9_hash",
            "",
            f"EXPECTED_V7_HASH = {hashes['v7']!r}",
            f"EXPECTED_V9_HASH = {hashes['v9']!r}",
            f"EXPECTED_BUNDLE_HASH = {bundle_hash!r}",
            "ACTUAL_V7_HASH = compute_v7_hash()",
            "assert ACTUAL_V7_HASH == EXPECTED_V7_HASH, (",
            "    f'V7 hash mismatch: {ACTUAL_V7_HASH} != {EXPECTED_V7_HASH}'",
            ")",
            "ACTUAL_V9_HASH = compute_v9_hash()",
            "assert ACTUAL_V9_HASH == EXPECTED_V9_HASH, (",
            "    f'V9 hash mismatch: {ACTUAL_V9_HASH} != {EXPECTED_V9_HASH}'",
            ")",
            "",
            "_bundle_root = pathlib.Path('./_sb_v9_bundle').resolve()",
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
            "class SubmissionPolicy(Policy):",
            '    """Self-contained wrapper delegating to locked V9 policy."""',
            "",
            "    def __init__(self, building_meta_data, action_spec):",
            "        super().__init__(building_meta_data, action_spec)",
            "        self._inner = SwitchedMPCV13Policy(",
            "            building_meta_data, action_spec, enable_additions=True",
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


def build_v9_artifacts(
    name: str,
    kernel_slug: str,
    kernel_title: str,
    slot_dir: str = "slotA",
    force: bool = False,
) -> dict[str, Any]:
    """Build isolated `.py`, `.ipynb`, and `kaggle_push_v9/<slot_dir>` artifacts.

    Args:
        name: Base submission filename (`sub_v9_*`).
        kernel_slug: Kaggle kernel slug (`owner/slug`).
        kernel_title: Kaggle kernel title.
        slot_dir: Subdirectory under `kaggle_push_v9/`.
        force: Allow overwriting existing V9 artifacts.

    Returns:
        Summary dictionary of written paths, hashes, and verification metadata.

    Raises:
        ValueError: If `name` collides with locked prior artifact prefixes.
        FileExistsError: If target files exist and `force` is `False`.
    """
    locked_prefixes = (
        "sub_final_",
        "sub_v2_",
        "sub_v3_",
        "sub_v4_",
        "sub_v5_",
        "sub_v6_",
        "sub_v7_",
        "sub_v8_",
    )
    if name.startswith(locked_prefixes):
        raise ValueError(f"Refusing to touch locked prior artifact name: {name!r}")

    hashes = verify_locked_v9_hashes()
    notice_v9 = load_verified_v9_notice(NOTICE_V9_PATH)
    notice_v7 = load_verified_v7_notice(NOTICE_V7_PATH)
    apache_license = load_verified_apache_license(APACHE_LICENSE_PATH)
    audited = audit_v9_bundle_ast(SRC_DIR)
    bundle = load_v9_bundle_sources(
        SRC_DIR,
        notice_v9=notice_v9,
        notice_v7=notice_v7,
        apache_license=apache_license,
    )
    bundle_hash = compute_bundle_hash(bundle)
    git_sha = get_git_revision()
    policy_key = SwitchedMPCV13Policy.name

    cell1 = _build_cell1_code(bundle, policy_key, hashes["v9"], bundle_hash, git_sha)
    cell2 = _build_cell2_code(hashes, bundle_hash)

    sub_dir = REPO_ROOT / "submissions"
    push_dir = REPO_ROOT / "kaggle_push_v9" / slot_dir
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
        '"""Self-contained Kaggle Smart Buildings V9 submission script.\n\n'
        + notice_v9
        + "\n\n"
        + notice_v7
        + '\n"""'
    )
    py_content = "\n\n".join([py_doc, cell1, cell2]) + "\n"
    py_path.write_text(py_content, encoding="utf-8", newline="\n")

    md_lines = [
        f"# Smart Buildings Competition — `{policy_key}` (V9, `V9_BoundedRelease`)\n",
        "\n",
        f"- `v9_hash`: `{hashes['v9']}` | `v7_hash`: `{hashes['v7']}` | "
        f"`bundle_hash`: `{bundle_hash}` | `git_sha`: `{git_sha}`\n",
        "- **Architecture:** Frozen V7a (`ec3490f849fe6378`) + bounded empty-room "
        "release (`3.0 K` depth cap, warm-regime `>= 2` people suppression, "
        "sensor-only detector skipping `_dispatch_core`, strict fault fallback to "
        "plain V7, widened lower band for V7 must-run check).\n",
        "\n",
        "## V9 Apache-2.0 Attribution & Modification Notice\n",
        "\n",
        "```text\n",
        *[line + "\n" for line in notice_v9.splitlines()],
        "```\n",
        "\n",
        "## V7 Base Apache-2.0 Attribution Notice\n",
        "\n",
        "```text\n",
        *[line + "\n" for line in notice_v7.splitlines()],
        "```\n",
        "\n",
        "## Full Apache License, Version 2.0\n",
        "\n",
        "```text\n",
        *[line + "\n" for line in apache_license.splitlines()],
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
        "locked_hashes": hashes,
        "bundle_hash": bundle_hash,
        "audited_files": len(audited),
        "bundled_entries": len(bundle),
        "notice_v9_sha256": hashlib.sha256(notice_v9.encode("utf-8")).hexdigest()[:16],
        "apache_license_sha256": hashlib.sha256(
            apache_license.encode("utf-8")
        ).hexdigest()[:16],
        "git_sha": git_sha,
    }


def main() -> None:
    """CLI entry point for building isolated Kaggle V9 submission artifacts."""
    parser = argparse.ArgumentParser(description="Build isolated Kaggle V9 artifacts.")
    parser.add_argument("--name", default="sub_v9_slotA_bounded_release_mpc")
    parser.add_argument(
        "--kernel-slug",
        default="orcunkoraliseri/sb-v9-slota-v13-bounded-release-mpc",
    )
    parser.add_argument(
        "--kernel-title", default="SB v9 SlotA v13 Bounded Release MPC"
    )
    parser.add_argument("--slot-dir", default="slotA")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.audit_only:
        hashes = verify_locked_v9_hashes()
        notice_v9 = load_verified_v9_notice(NOTICE_V9_PATH)
        notice_v7 = load_verified_v7_notice(NOTICE_V7_PATH)
        apache_license = load_verified_apache_license(APACHE_LICENSE_PATH)
        audited = audit_v9_bundle_ast(SRC_DIR)
        bundle = load_v9_bundle_sources(
            SRC_DIR,
            notice_v9=notice_v9,
            notice_v7=notice_v7,
            apache_license=apache_license,
        )
        print(
            json.dumps(
                {
                    "audit": "PASS",
                    "audited_files": len(audited),
                    "bundled_entries": len(bundle),
                    "locked_hashes": hashes,
                    "bundle_hash": compute_bundle_hash(bundle),
                },
                indent=2,
            )
        )
        return

    res = build_v9_artifacts(
        name=args.name,
        kernel_slug=args.kernel_slug,
        kernel_title=args.kernel_title,
        slot_dir=args.slot_dir,
        force=args.force,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
