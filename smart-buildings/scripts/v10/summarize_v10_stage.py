"""Apply the pre-registered Stage 10A or 10B gates and write the summary.

Thresholds are copied from `reports/v10_preregistration.md`. No waivers. Missing
evidence gives `INCOMPLETE`, never `PASS`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402

Recs = dict[str, dict[str, Any]]
SAVED: tuple[str, ...] = (
    "reports/v9_stage9a/cache",
    "reports/holdout/v9_stage9b/cache",
)
V9_GATEWAY: str = "reports/holdout/v9_stage9b/gateway_parity.json"


def load(folder: pathlib.Path) -> Recs:
    """Return one arm's records by scenario id."""
    recs = (json.loads(p.read_text("utf-8")) for p in sorted(folder.glob("*.json")))
    return {r["scenario_id"]: r for r in recs}


def compare(old: Recs, new: Recs, ids: list[str]) -> dict[str, Any]:
    """Compare two arms on the same scenarios (negative percent is better)."""
    pct = {s: 100.0 * (new[s]["mae"] / old[s]["mae"] - 1.0) for s in ids}
    worst = max(pct, key=lambda s: pct[s])

    def total(recs: Recs, *keys: str) -> float:
        return sum(recs[s][k] for s in ids for k in keys)

    back = max(0.0, total(new, "comfort_loss") - total(old, "comfort_loss"))
    saved = total(old, "cost_loss", "carbon_loss") - total(
        new, "cost_loss", "carbon_loss"
    )
    return {
        "n": len(ids),
        "pct": 100.0 * (total(new, "mae") / total(old, "mae") - 1.0),
        "wins": sum(p < 0.0 for p in pct.values()),
        "worse": sum(p > 0.0 for p in pct.values()),
        "worst_pct": pct[worst],
        "worst_scenario": worst,
        "over5k": [total(old, "steps_over_5k"), total(new, "steps_over_5k")],
        "giveback_pct": 100.0 * back / saved if saved > 0.0 else None,
    }


def wrong_k(recs: Recs, ids: list[str]) -> float:
    """Largest excursion (K) in any wrongly released room."""
    return max(float(recs[s]["releases"]["worst_wrong_k"]) for s in ids)


def faults(recs: Recs, ids: list[str]) -> int:
    """Number of episodes with a detector fault or a score that does not add up."""
    return sum(
        bool(
            recs[s]["sensor_failures"]
            or recs[s]["swallowed_sensor_errors"]
            or recs[s]["reward_identity_max_err"] > 1e-6
        )
        for s in ids
    )


def swings(recs: Recs, ids: list[str]) -> int:
    """Room-steps with a 20-minute swing above 1.5 K (reported, never a gate)."""
    return sum(recs[s]["swings"]["20min"]["room_steps_over_1p5k"] for s in ids)


def gates_10a(
    v7: Recs, v9: Recs, v10: Recs, off: Recs, groups: dict[str, list[str]], same: Any
) -> dict[str, Any]:
    """Evaluate the six Stage 10A gates."""
    b30, stress = groups["balanced30"], groups["stress14"]
    dev54 = b30 + groups["fresh24"]
    in_range = dev54 + groups["nofp6"]
    every = in_range + stress
    halves = {
        n: compare(v9, v10, [s for s in b30 if s.startswith(p)])
        for n, p in (("one_person", "c1/"), ("two_person", "c2/"))
    }
    vs9 = {"dev54": compare(v9, v10, dev54), **halves}
    vs7 = {
        "balanced30": compare(v7, v10, b30),
        "fresh24": compare(v7, v10, groups["fresh24"]),
        "stress14": compare(v7, v10, stress),
        "in_range": compare(v7, v10, in_range),
        "all74": compare(v7, v10, every),
    }
    diffs = {s: abs(off[s]["mae"] - v9[s]["mae"]) for s in same}
    wall = sum(v10[s]["wall_s"] for s in every) / sum(v7[s]["wall_s"] for s in every)
    back = [vs7[g]["giveback_pct"] for g in ("balanced30", "stress14")]
    before, after = vs7["all74"]["over5k"]
    return {
        "gates": {
            "10A1_same_code": bool(diffs) and max(diffs.values()) == 0.0,
            "10A2_benefit": vs9["dev54"]["pct"] <= -0.3
            and all(h["pct"] <= 0.0 for h in halves.values()),
            "10A3_no_harm": vs7["in_range"]["worst_pct"] <= 1.0,
            "10A4_tail": after <= before and wrong_k(v10, every) <= 3.5,
            "10A5_cost_of_mistakes": all(b is not None and b <= 25.0 for b in back),
            "10A6_clean_run": faults(v10, every) == 0 and wall <= 1.15,
        },
        "v10_vs_v9": vs9,
        "v10_vs_v7": vs7,
        "same_code_abs_diff": diffs,
        "max_wrong_k": wrong_k(v10, every),
        "wall_ratio": wall,
        "night_swings": {a: swings(r, every) for a, r in (("V7", v7), ("V10", v10))},
    }


def gates_10b(v7: Recs, new: Recs, ids: list[str], gateway: Any) -> dict[str, Any]:
    """Evaluate the four Stage 10B gates for one candidate.

    Args:
        v7: V7 records.
        new: Candidate records.
        ids: The 24 scenarios.
        gateway: Saved notebook check of this exact candidate, or `None`.

    Returns:
        Gates and the numbers behind them.
    """
    allc = compare(v7, new, ids)
    halves = {
        n: compare(v7, new, [s for s in ids if new[s]["people_per_room"] == n])
        for n in (1, 2)
    }
    peak_over = {
        s: new[s]["worst_occupied_k"] - max(3.5, v7[s]["worst_occupied_k"] + 0.25)
        for s in ids
    }
    ms = max(new[s]["policy_ms_mean"] for s in ids)
    ran_clean = faults(new, ids) == 0 and ms <= 15.0
    notebook = None if gateway is None else gateway["abs_diff"] <= 1e-9
    return {
        "gates": {
            "10B1_benefit": allc["pct"] <= -1.0
            and allc["wins"] >= 18
            and all(h["pct"] < 0.0 for h in halves.values()),
            "10B2_no_harm": allc["worst_pct"] <= 2.0,
            "10B3_tail": allc["over5k"][1] <= allc["over5k"][0]
            and max(peak_over.values()) <= 0.0
            and wrong_k(new, ids) <= 3.5,
            "10B4_clean_run": ran_clean if notebook or not ran_clean else notebook,
        },
        "all24": allc,
        "one_person": halves[1],
        "two_person": halves[2],
        "peak_over_limit_k": max(peak_over.values()),
        "max_wrong_k": wrong_k(new, ids),
        "slowest_ms": ms,
        "night_swings": {"V7": swings(v7, ids), "new": swings(new, ids)},
    }


def verdict(gates: dict[str, bool | None]) -> str:
    """`FAIL` on any failed gate, `INCOMPLETE` on missing evidence, else `PASS`."""
    if False in gates.values():
        return "FAIL"
    return "INCOMPLETE" if None in gates.values() else "PASS"


def choose(results: dict[str, dict[str, Any]], pooled: dict[str, float]) -> str:
    """Apply the pre-registered decision order to Stage 10B results."""
    state = {a: r["verdict"] for a, r in results.items()}
    if "INCOMPLETE" in state.values():
        return "UNDECIDED"
    if state.get("V10") == "PASS" and pooled["V10"] < pooled["V9"]:
        return "V10"
    return "V9" if state["V9"] == "PASS" else "V7"


def main() -> None:
    """Write `summary.json` next to the manifest and print the verdict."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    folder = args.manifest.resolve().parent
    arms = sorted({a for t in manifest["tasks"] for a in t["arms"]})
    runs = {a: load(folder / "cache" / a) for a in arms}
    groups: dict[str, list[str]] = {}
    missing = []
    keys = ("v9_hash", "v10_hash", "simulator_hash")
    for t in manifest["tasks"]:
        sid = t["scenario"]["scenario_id"]
        groups.setdefault(t["scenario"]["group"], []).append(sid)
        for a in t["arms"]:
            r = runs[a].get(sid)
            if (
                r is None
                or r["num_steps"] != manifest["steps"]
                or any(r[k] != manifest[k] for k in keys)
            ):
                missing.append(f"{a} {sid}")
    doc: dict[str, Any] = {k: manifest[k] for k in ("stage", "v9_hash", "v10_hash")}
    doc["missing"] = missing
    if missing:
        doc["verdict"] = "INCOMPLETE"
    elif manifest["stage"] == "10a":
        v7, v9 = ({}, {})
        for rel in SAVED:
            v7.update(load(REPO_ROOT / rel / "V7a"))
            v9.update(load(REPO_ROOT / rel / "V9"))
        doc.update(
            gates_10a(
                v7, v9, runs["V10"], runs["V10_off"], groups, manifest["same_code_ids"]
            )
        )
        doc["verdict"] = verdict(doc["gates"])
    else:
        ids = groups["fresh10"]
        doc["results"] = {}
        for a in arms:
            if a == "V7a":
                continue
            path = REPO_ROOT / V9_GATEWAY if a == "V9" else folder / "gateway_v10.json"
            gateway = json.loads(path.read_text("utf-8")) if path.exists() else None
            res = gates_10b(runs["V7a"], runs[a], ids, gateway)
            res["verdict"] = verdict(res["gates"])
            doc["results"][a] = res
        pooled = {a: sum(runs[a][s]["mae"] for s in ids) / len(ids) for a in arms}
        doc["pooled"] = pooled
        doc["verdict"] = choose(doc["results"], pooled)
    atomic_write_json(folder / "summary.json", doc)
    print(doc["verdict"], doc.get("gates") or "")
    for a, res in doc.get("results", {}).items():
        print(a, res["verdict"], res["gates"], f"{res['all24']['pct']:+.2f}%")
    if missing:
        print(f"{len(missing)} runs missing, first: {missing[:3]}")


if __name__ == "__main__":
    main()
