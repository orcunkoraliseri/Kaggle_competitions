"""Apply the pre-registered Step 1 drop rules to finished runs.

Compares each fix with the saved V9 results. Rules: section 3 of
`reports/v10_preregistration.md`. Refuses to judge a fix with missing runs.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402
from scripts.v10.build_v10_step1_manifest import (  # noqa: E402
    COLD_ID,
    FIX_A_IDS,
    FIX_B_HOT_IDS,
    OUT_DIR,
    REPEAT_IDS,
)

OUT: pathlib.Path = REPO_ROOT / OUT_DIR
V9_CACHES: tuple[str, ...] = (
    "reports/v9_stage9a/cache/V9",
    "reports/holdout/v9_stage9b/cache/V9",
)


def load_v9() -> dict[str, dict[str, Any]]:
    """Return saved full-length V9 records by scenario id."""
    out = {}
    for rel in V9_CACHES:
        for p in (REPO_ROOT / rel).glob("*.json"):
            rec = json.loads(p.read_text(encoding="utf-8"))
            out[rec["scenario_id"]] = rec
    return out


def load_arm(arm: str, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return this manifest's finished records of one arm by scenario id."""
    out = {}
    for p in (OUT / "cache" / arm).glob("*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if (rec["step1_hash"], rec["num_steps"]) == (
            manifest["step1_hash"],
            manifest["steps"],
        ):
            out[rec["scenario_id"]] = rec
    return out


def pct(new: dict[str, dict], old: dict[str, dict], ids: Any) -> float:
    """Percent change of the summed score over `ids` (negative is better)."""
    ids = list(ids)
    if not ids:
        return 0.0
    before = sum(old[s]["mae"] for s in ids)
    return 100.0 * (sum(new[s]["mae"] for s in ids) / before - 1.0)


def main() -> None:
    """Judge every fix whose runs are complete and write `summary.json`."""
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    want: dict[str, set[str]] = {}
    for t in manifest["tasks"]:
        want.setdefault(t["arm"], set()).add(t["scenario"]["scenario_id"])
    v9 = load_v9()
    runs = {arm: load_arm(arm, manifest) for arm in want}
    missing = {a: sorted(want[a] - set(runs[a])) for a in want}
    faults = [
        f"{a}:{s}"
        for a, recs in runs.items()
        for s, r in recs.items()
        if r["sensor_failures"] or r["reward_identity_max_err"] > 1e-6
    ]
    result: dict[str, Any] = {
        "step1_hash": manifest["step1_hash"],
        "missing": {a: m for a, m in missing.items() if m},
        "faults": faults,
    }

    if not missing["V9_repeat"]:
        diff = {s: abs(runs["V9_repeat"][s]["mae"] - v9[s]["mae"]) for s in REPEAT_IDS}
        result["repeat_abs_diff"] = diff
        result["saved_v9_usable"] = max(diff.values()) == 0.0

    if not missing["V7_trace"] and not missing["V7_forced16"]:
        v7, forced = runs["V7_trace"][COLD_ID], runs["V7_forced16"][COLD_ID]
        cut = 100.0 * (v7["comfort_loss"] - forced["comfort_loss"]) / v7["mae"]
        result["cold_check"] = {
            "v7_mae": v7["mae"],
            "forced_mae": forced["mae"],
            "comfort_cut_pct_of_v7_loss": cut,
            "peak_k": [v7["worst_occupied_k"], forced["worst_occupied_k"]],
            "early_start_can_pass": cut >= 4.0,
        }

    def each(arm: str) -> dict[str, float]:
        return {s: pct(runs[arm], v9, [s]) for s in sorted(want[arm])}

    if not missing["V10_A"]:
        e = each("V10_A")
        others = max(e[s] for s in FIX_A_IDS if s != COLD_ID)
        ok = e[COLD_ID] <= -4.0 and others <= 0.3
        cold = result.get("cold_check")
        if cold is not None:
            ok = ok and cold["early_start_can_pass"]
        result["fix_a"] = {"keep": ok, "target": e[COLD_ID], "worst_other": others}
        result["fix_a"]["each"] = e
    if not missing["V10_B"]:
        e = each("V10_B")
        rest = want["V10_B"] - set(FIX_B_HOT_IDS)
        hot = pct(runs["V10_B"], v9, FIX_B_HOT_IDS)
        worst = max(e[s] for s in FIX_B_HOT_IDS)
        other = pct(runs["V10_B"], v9, rest)
        ok = hot <= -0.5 and worst <= 0.3 and other <= 0.1
        result["fix_b"] = {"keep": ok, "hot": hot, "worst_hot": worst, "rest": other}
        result["fix_b"]["each"] = e
    if not missing["V10_C"]:
        e = each("V10_C")
        used = [s for s in e if runs["V10_C"][s]["mae"] != v9[s]["mae"]]
        gain = pct(runs["V10_C"], v9, used)
        worst = max((e[s] for s in used), default=0.0)
        ok = bool(used) and gain <= -0.5 and worst <= 0.3
        result["fix_c"] = {"keep": ok, "used": len(used), "gain": gain, "worst": worst}
        result["fix_c"]["each"] = e

    atomic_write_json(OUT / "summary.json", result)
    for key, val in result.items():
        if isinstance(val, dict) and "each" in val:
            val = {k: v for k, v in val.items() if k != "each"}
        print(key, val)


if __name__ == "__main__":
    main()
