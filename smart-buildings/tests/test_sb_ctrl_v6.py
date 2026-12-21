"""Unit, isolation, AST, and smoke tests for isolated `src/sb_ctrl_v6/`."""

from __future__ import annotations

import ast
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR: pathlib.Path = (REPO_ROOT / "src").resolve()
for _p in (SRC_DIR, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import compute_sb_ctrl_hash  # noqa: E402
from sb_ctrl.io import (  # noqa: E402
    ensure_simulator_paths,
    load_scenario_env,
    validate_policy_action,
)
from sb_ctrl_v3 import compute_v3_hash  # noqa: E402
from sb_ctrl_v4 import compute_v4_hash  # noqa: E402
from sb_ctrl_v5 import compute_v5_hash  # noqa: E402
from sb_ctrl_v6 import (  # noqa: E402
    SwitchedMPCV10Policy,
    V6A_PHYSICS_KWARGS,
    V6B_PER_AHU_LEAD_KWARGS,
    compute_v6_hash,
)

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"smart_buildings", "subprocess", "socket", "urllib", "requests", "http"}
)


def test_frozen_hashes_intact() -> None:
    """Verify frozen V2/V3/V4/V5 controller hashes remain bit-for-bit intact."""
    assert compute_sb_ctrl_hash() == "2992711848bcfa11"
    assert compute_v3_hash() == "238f96383688d7e3"
    assert compute_v4_hash() == "d5418871dc2730fc"
    assert compute_v5_hash() == "ef36608fea4efe6a"
    v6h = compute_v6_hash()
    assert len(v6h) == 16 and all(c in "0123456789abcdef" for c in v6h)


def test_ast_isolation() -> None:
    """Verify zero forbidden imports or eval/exec calls inside `src/sb_ctrl_v6/`."""
    pkg = SRC_DIR / "sb_ctrl_v6"
    py_files = sorted(pkg.rglob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, (path, top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, (path, top)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}, (path, node.func.id)


def _smoke_env(
    sdir: pathlib.Path,
    kwargs: dict[str, Any],
    *,
    strip_floor_plan: bool = False,
    steps: int = 36,
) -> None:
    """Run short rollout verifying exact action bounds, shapes, and determinism."""
    ensure_simulator_paths()
    env, meta, spec = load_scenario_env(sdir)
    meta_use = dict(meta)
    if strip_floor_plan:
        meta_use["floor_plan"] = None
        meta_use["zone_map"] = None
    pol1 = SwitchedMPCV10Policy(meta_use, spec, **kwargs)
    pol2 = SwitchedMPCV10Policy(meta_use, spec, **kwargs)
    pol1.reset()
    pol2.reset()
    obs, _ = env.reset()
    for _ in range(steps):
        a1 = pol1.select_action(obs)
        a2 = pol2.get_action(obs)
        validate_policy_action(a1, spec)
        assert np.array_equal(a1["continuous_action"], a2["continuous_action"])
        assert np.array_equal(a1["discrete_action"], a2["discrete_action"])
        obs, _r, term, trunc, _info = env.step(a1)
        if term or trunc:
            break


def test_smoke_boiler_ashp_and_nofp() -> None:
    """Smoke-test V6a and V6b on Boiler, ASHP, and NoFP DEV scenarios."""
    boiler_dir = (
        REPO_ROOT
        / "data/raw/smart_buildings/training_scenarios/building_train_8/atlanta_1"
    )
    ashp_dir = REPO_ROOT / "data/generated/v2_stress/v2_ashp_atlanta"
    _smoke_env(boiler_dir, V6A_PHYSICS_KWARGS, strip_floor_plan=False, steps=36)
    _smoke_env(boiler_dir, V6B_PER_AHU_LEAD_KWARGS, strip_floor_plan=True, steps=36)
    if ashp_dir.exists():
        _smoke_env(ashp_dir, V6A_PHYSICS_KWARGS, strip_floor_plan=False, steps=36)


if __name__ == "__main__":
    test_frozen_hashes_intact()
    test_ast_isolation()
    test_smoke_boiler_ashp_and_nofp()
    print(f"ALL V6 TESTS PASSED | V6_HASH={compute_v6_hash()}")
