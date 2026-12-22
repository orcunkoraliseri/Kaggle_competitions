"""Gather the V8 diagnostic runs and apply the pre-declared stop rules.

Writes `summary.json` and `summary.md` beside the manifest. The rules and their
thresholds are read from the manifest, which was locked before any run.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sb_ctrl.experiment import atomic_write_json  # noqa: E402

Recs = dict[str, dict[str, dict[str, Any]]]


def load(manifest: dict[str, Any], cache: pathlib.Path) -> tuple[Recs, list[str]]:
    """Read finished records and list every missing or invalid task.

    Args:
        manifest: Locked manifest.
        cache: Directory holding `<arm>/<scenario>.json`.

    Returns:
        `(records[arm][scenario], problems)`.
    """
    recs: Recs = {arm: {} for arm in manifest["arms"]}
    problems: list[str] = []
    for t in manifest["tasks"]:
        arm, sid = t["arm"], t["scenario"]["scenario_id"]
        name = f"{arm} {sid}"
        p = cache / arm / f"{sid.replace('/', '__')}.json"
        if not p.exists():
            problems.append(f"missing: {name}")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if r["v8_diag_hash"] != manifest["v8_diag_hash"]:
            problems.append(f"other code version: {name}")
            continue
        if r["num_steps"] != manifest["steps"]:
            problems.append(f"stopped at step {r['num_steps']}: {name}")
        if r["reward_identity_max_err"] > 1e-6:
            problems.append(f"score breakdown does not add up: {name}")
        if r["sensor_failures"]:
            problems.append(f"detector failed ({r['sensor_error']}): {name}")
        if not r["simulator_matches_manifest"]:
            problems.append(f"different simulator source: {name}")
        recs[arm][sid] = r
    return recs, problems


def compare(recs: Recs, arm: str, base: str, sids: list[str]) -> dict[str, Any]:
    """Paired comparison of two arms; negative percentages mean `arm` is better."""
    a = np.array([recs[arm][s]["mae"] for s in sids])
    b = np.array([recs[base][s]["mae"] for s in sids])
    pct = 100.0 * (a - b) / b
    worst = int(np.argmax(pct))
    return {
        "n": len(sids),
        "mean_mae": float(a.mean()),
        "base_mean_mae": float(b.mean()),
        "pooled_pct": float(100.0 * (a.mean() - b.mean()) / b.mean()),
        "mean_scenario_pct": float(pct.mean()),
        "wins": int((a < b).sum()),
        "worse": int((a > b).sum()),
        "worst_pct": float(pct[worst]),
        "worst_scenario": sids[worst],
    }


def comfort_share(recs: Recs, arm: str, sids: list[str]) -> float:
    """Comfort lost 13:00-19:00 as a percentage of the pooled score."""
    lost = sum(recs[arm][s]["afternoon_comfort_loss"] for s in sids)
    return float(100.0 * lost / sum(recs[arm][s]["mae"] for s in sids))


def apply_rules(recs: Recs, rules: dict[str, Any], sids: list[str]) -> dict[str, Any]:
    """Evaluate stop rules 1-5 and name the candidate for Stage 8A.

    Args:
        recs: Complete records.
        rules: `stop_rules` block of the manifest.
        sids: All 30 scenario ids.

    Returns:
        Rule results, the go/stop verdict and the chosen candidate.
    """
    out: dict[str, Any] = {}
    flags = [
        recs[a][s]["notebook_settings_ok"] for a in recs for s in sids
        if recs[a][s]["notebook_settings_ok"] is not None
    ]
    out["rule1"] = {"pass": bool(flags) and all(flags), "runs_checked": len(flags)}

    r2 = rules["rule2"]
    c = compare(recs, r2["arm"], r2["versus"], sids)
    out["rule2"] = {
        "pass": -c["pooled_pct"] >= r2["min_pooled_gain_pct"]
        and c["wins"] >= r2["min_wins"],
        **c,
    }

    r3 = rules["rule3"]
    share = comfort_share(recs, r3["arm"], sids)
    out["rule3"] = {
        "pass": share <= r3["max_afternoon_comfort_share_pct"],
        "share_pct": share,
    }

    r4 = rules["rule4"]
    vis = {s: recs[r4["arm"]][s]["visibility"] for s in sids}
    # A scenario where visibility could not be measured counts as not visible.
    ratio = {s: (v or {}).get("person_to_noise") for s, v in vis.items()}
    spike = {s: (v or {}).get("spike_share") for s, v in vis.items()}
    low = [s for s in sids if ratio[s] is None or ratio[s] < r4["min_person_to_noise"]]
    spiky = [
        s for s in sids
        if spike[s] is None or 100.0 * spike[s] > r4["max_spike_share_pct"]
    ]
    known = [v for v in ratio.values() if v is not None]
    counts = [(v["spike_share"], v["quiet_readings"]) for v in vis.values()
              if v and v.get("spike_share") is not None]
    pooled = (
        100.0 * sum(s * n for s, n in counts) / sum(n for _, n in counts)
        if counts else 100.0
    )
    visible = len(low) <= r4["max_scenarios_below"]
    pooled_ok = visible and pooled <= r4["max_spike_share_pct"]
    strict_ok = visible and not spiky
    out["rule4"] = {
        "pass": pooled_ok and strict_ok,
        "readings_disagree": pooled_ok != strict_ok,
        "pass_if_pooled": pooled_ok,
        "pass_if_every_scenario": strict_ok,
        "pooled_spike_pct": pooled,
        "min_ratio": min(known) if known else None,
        "median_ratio": float(np.median(known)) if known else None,
        "scenarios_below": low,
        "scenarios_too_spiky": spiky,
        "max_spike_pct": max(
            (100.0 * v for v in spike.values() if v is not None), default=None
        ),
    }

    r5 = rules["rule5"]
    used = [s for s in sids if recs[r5["versus"]][s]["night_cooling_steps"] >= 12]
    everywhere = compare(recs, r5["arm"], r5["versus"], sids)
    gain = (
        -compare(recs, r5["arm"], r5["versus"], used)["mean_scenario_pct"]
        if used else 0.0
    )
    out["rule5"] = {
        "pass": gain >= r5["min_mean_gain_pct"]
        and everywhere["worst_pct"] <= r5["max_any_scenario_worse_pct"],
        "scenarios_with_night_cooling": used,
        "mean_gain_pct_there": gain,
        "worst_pct": everywhere["worst_pct"],
        "worst_scenario": everywhere["worst_scenario"],
        "pooled_pct_all_30": everywhere["pooled_pct"],
    }
    go = all(out[f"rule{i}"]["pass"] for i in (1, 2, 3, 4))
    others_ok = all(out[f"rule{i}"]["pass"] for i in (1, 2, 3))
    undecided = others_ok and out["rule4"]["readings_disagree"]
    out["go"] = go
    out["verdict"] = "GO" if go else "OWNER_DECISION" if undecided else "STOP"
    out["candidate"] = (
        rules["candidate_if_rule5_passes"] if out["rule5"]["pass"]
        else rules["candidate_if_rule5_fails"]
    ) if go or undecided else None
    return out


def mac_parity(recs: Recs, folder: pathlib.Path) -> dict[str, Any] | None:
    """Largest score difference against the episodes already run on the Mac."""
    diffs = {}
    for p in sorted(folder.glob("*/*.json")):
        mac = json.loads(p.read_text(encoding="utf-8"))
        here = recs.get(mac["arm"], {}).get(mac["scenario_id"])
        if here and here["v8_diag_hash"] == mac["v8_diag_hash"]:
            diffs[f"{mac['arm']} {mac['scenario_id']}"] = here["mae"] - mac["mae"]
    if not diffs:
        return None
    return {"n": len(diffs), "max_abs": max(map(abs, diffs.values())), "diffs": diffs}


def preview_8a(recs: Recs, arm: str, sids: list[str]) -> dict[str, Any]:
    """Stage 8A numbers that `balanced-30` already shows. Information only."""
    one = [s for s in sids if s.startswith("c1/")]
    two = [s for s in sids if s.startswith("c2/")]
    every = compare(recs, arm, "V7a_Base", sids)
    half1 = compare(recs, arm, "V7a_Base", one)
    half2 = compare(recs, arm, "V7a_Base", two)
    wrong = {s: recs[arm][s]["releases"]["wrong_share"] for s in sids}
    share = comfort_share(recs, arm, sids)
    over5 = sum(recs[arm][s]["steps_over_5k"] for s in sids)
    over5_v7 = sum(recs["V7a_Base"][s]["steps_over_5k"] for s in sids)
    ms = max(recs[arm][s]["policy_ms_mean"] for s in sids)
    return {
        "all": every,
        "one_person": half1,
        "two_person": half2,
        "A1": every["pooled_pct"] <= -1.5
        and half1["pooled_pct"] <= -2.0
        and half2["pooled_pct"] <= -0.5,
        "A2": every["worse"] <= 4 and every["worst_pct"] <= 5.0,
        "A3": max(wrong.values()) <= 0.01 and share <= 1.0,
        "max_wrong_release_pct": 100.0 * max(wrong.values()),
        "afternoon_comfort_share_pct": share,
        "A4_balanced30_part": over5 <= over5_v7,
        "steps_over_5k": over5,
        "steps_over_5k_v7": over5_v7,
        "max_swing_k_all_hours": max(
            recs[arm][s]["swings"]["20min"]["max_k_all_hours"] for s in sids
        ),
        "slowest_mean_ms": ms,
        "worst_occupied_k": max(recs[arm][s]["worst_occupied_k"] for s in sids),
    }


def to_markdown(doc: dict[str, Any]) -> str:
    """Render the summary for reading."""
    lines = ["# V8 diagnostic on balanced-30", ""]
    if doc["problems"]:
        lines += [f"**Problems: {len(doc['problems'])}**", ""]
        lines += [f"- {p}" for p in doc["problems"][:20]] + [""]
    if "rules" not in doc:
        return "\n".join([*lines, "Not all runs are present, so no rule was applied."])
    r = doc["rules"]
    lines += [
        f"**Verdict: {r['verdict']}**, candidate: {r['candidate']}",
        "",
        "| Rule | Result | Detail |",
        "|---|---|---|",
        f"| 1 right notebook settings | {r['rule1']['pass']} | "
        f"{r['rule1']['runs_checked']} runs checked |",
        f"| 2 benefit of the detector | {r['rule2']['pass']} | "
        f"{r['rule2']['pooled_pct']:+.2f}% pooled, {r['rule2']['wins']}/30 wins |",
        f"| 3 afternoon comfort lost | {r['rule3']['pass']} | "
        f"{r['rule3']['share_pct']:.2f}% of the pooled score |",
        f"| 4 one person is visible | {r['rule4']['pass']} | lowest ratio "
        f"{r['rule4']['min_ratio'] or 0:.1f}, "
        f"{len(r['rule4']['scenarios_below'])} below 5; spikes "
        f"{r['rule4']['pooled_spike_pct']:.1f}% of all readings, above 5% in "
        f"{len(r['rule4']['scenarios_too_spiky'])} scenarios |",
        f"| 5 night cooling (keep or drop) | {r['rule5']['pass']} | "
        f"{r['rule5']['mean_gain_pct_there']:.2f}% gain in "
        f"{len(r['rule5']['scenarios_with_night_cooling'])} scenarios, worst "
        f"{r['rule5']['worst_pct']:+.2f}% ({r['rule5']['worst_scenario']}) |",
        "",
        "## Every arm against V7 (minus means better)",
        "",
        "| Arm | All 30 | 1 person | 2 people | Wins | Worst scenario |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arm, p in doc["preview_8a"].items():
        lines.append(
            f"| {arm} | {p['all']['pooled_pct']:+.2f}% | "
            f"{p['one_person']['pooled_pct']:+.2f}% | "
            f"{p['two_person']['pooled_pct']:+.2f}% | {p['all']['wins']}/30 | "
            f"{p['all']['worst_pct']:+.2f}% {p['all']['worst_scenario']} |"
        )
    lines += [
        "",
        "## Stage 8A gates already visible here (information only)",
        "",
        "| Arm | A1 | A2 | A3 | A4 part | Wrong releases, max | Swing, max | ms/step |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for arm, p in doc["preview_8a"].items():
        lines.append(
            f"| {arm} | {p['A1']} | {p['A2']} | {p['A3']} | "
            f"{p['A4_balanced30_part']} | {p['max_wrong_release_pct']:.2f}% | "
            f"{p['max_swing_k_all_hours']:.2f} K | {p['slowest_mean_ms']:.1f} |"
        )
    arms = list(doc["preview_8a"])
    lines += ["", f"V7 itself: largest swing {doc['v7_max_swing_k']:.2f} K."]
    if doc["mac_parity"]:
        lines.append(
            f"Mac against this machine: {doc['mac_parity']['n']} episodes, largest "
            f"score difference {doc['mac_parity']['max_abs']:.1e}."
        )
    lines += [
        "",
        "## Change against V7 in each scenario",
        "",
        "| Scenario | V7 score | " + " | ".join(arms) + " |",
        "|---|---:|" + "---:|" * len(arms),
    ]
    for s, row in doc["per_scenario"].items():
        cells = " | ".join(f"{row['pct_vs_v7'][a]:+.2f}%" for a in arms)
        lines.append(f"| {s} | {row['v7_mae']:.6f} | {cells} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Gather and summarise."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--cache", type=pathlib.Path, default=None)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    home = args.manifest.resolve().parent
    recs, problems = load(manifest, args.cache or home / "cache")
    sids = list(dict.fromkeys(t["scenario"]["scenario_id"] for t in manifest["tasks"]))
    doc: dict[str, Any] = {
        "v8_diag_hash": manifest["v8_diag_hash"],
        "n_expected": manifest["n_tasks"],
        "n_found": sum(len(v) for v in recs.values()),
        "problems": problems,
    }
    if doc["n_found"] == doc["n_expected"]:
        doc["rules"] = apply_rules(recs, manifest["stop_rules"], sids)
        others = [a for a in recs if a != "V7a_Base"]
        doc["preview_8a"] = {a: preview_8a(recs, a, sids) for a in others}
        doc["v7_max_swing_k"] = max(
            r["swings"]["20min"]["max_k_all_hours"] for r in recs["V7a_Base"].values()
        )
        doc["mac_parity"] = mac_parity(recs, home / "local_mac")
        doc["per_scenario"] = {
            s: {
                "v7_mae": recs["V7a_Base"][s]["mae"],
                "pct_vs_v7": {
                    a: 100.0 * (recs[a][s]["mae"] / recs["V7a_Base"][s]["mae"] - 1.0)
                    for a in others
                },
            }
            for s in sids
        }
        if problems:
            doc["rules"].update(go=False, verdict="FIX_PROBLEMS_FIRST", candidate=None)
    atomic_write_json(home / "summary.json", doc)
    (home / "summary.md").write_text(to_markdown(doc), encoding="utf-8")
    verdict = doc.get("rules", {}).get("verdict")
    print(
        f"GATHERED {doc['n_found']}/{doc['n_expected']} problems={len(problems)} "
        f"verdict={verdict} candidate={doc.get('rules', {}).get('candidate')}"
    )


if __name__ == "__main__":
    main()
