"""Apply the pre-registered V9 Stage 9A or Stage 9B gates and write summaries.

Every threshold is copied verbatim from `reports/v9_preregistration.md`. Zero
waivers. Missing evidence leaves the verdict `INCOMPLETE`, never `PASS`.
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

TOL: float = 1e-9
MAX_MS: float = 10.0
WATCH_IDS: tuple[str, ...] = (
    "c1/building_train_8/fairbanks_8",
    "c2/building_train_8/fairbanks_8",
)
Recs = dict[str, dict[str, dict[str, Any]]]


def _load(folder: pathlib.Path) -> Recs:
    """Load `<folder>/<arm>/*.json` for `V7a`, `V9`, and `V9_off`."""
    out: Recs = {"V7a": {}, "V9": {}, "V9_off": {}}
    for arm, recs in out.items():
        arm_dir = folder / arm
        if not arm_dir.exists():
            continue
        for path in sorted(arm_dir.glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            recs[rec["scenario_id"]] = rec
    return out


def compare(recs: Recs, sids: list[str]) -> dict[str, Any]:
    """Compare V9 against V7a on one scenario group (negative % is better)."""
    v7 = {s: recs["V7a"][s]["mae"] for s in sids}
    v9 = {s: recs["V9"][s]["mae"] for s in sids}
    pct = {s: 100.0 * (v9[s] / v7[s] - 1.0) for s in sids}
    worst = max(pct, key=lambda s: pct[s])
    d_comfort = sum(
        recs["V9"][s]["comfort_loss"] - recs["V7a"][s]["comfort_loss"] for s in sids
    )
    e_saved = sum(
        (recs["V7a"][s]["cost_loss"] + recs["V7a"][s]["carbon_loss"])
        - (recs["V9"][s]["cost_loss"] + recs["V9"][s]["carbon_loss"])
        for s in sids
    )
    giveback_ratio = (
        max(0.0, d_comfort) / e_saved if e_saved > 0.0 else float("inf")
    )
    return {
        "n": len(sids),
        "v7": sum(v7.values()) / len(sids),
        "v9": sum(v9.values()) / len(sids),
        "pooled_pct": 100.0 * (sum(v9.values()) / sum(v7.values()) - 1.0),
        "wins": sum(p < 0.0 for p in pct.values()),
        "worse": sum(p > 0.0 for p in pct.values()),
        "worst_pct": pct[worst],
        "worst_scenario": worst,
        "over5k_v7": sum(recs["V7a"][s]["steps_over_5k"] for s in sids),
        "over5k_v9": sum(recs["V9"][s]["steps_over_5k"] for s in sids),
        "peak_k_v7": max(recs["V7a"][s]["worst_occupied_k"] for s in sids),
        "peak_k_v9": max(recs["V9"][s]["worst_occupied_k"] for s in sids),
        "max_wrong_k": max(recs["V9"][s]["releases"]["worst_wrong_k"] for s in sids),
        "max_wrong_release_pct": 100.0
        * max(recs["V9"][s]["releases"]["wrong_share"] for s in sids),
        "d_comfort": d_comfort,
        "energy_saved": e_saved,
        "comfort_giveback_pct": (
            100.0 * giveback_ratio if e_saved > 0.0 else None
        ),
    }


def speed_report(recs: Recs, sids: list[str], folder: pathlib.Path) -> dict[str, Any]:
    """Summarize wall-clock ratio and policy ms (with optional Mac retiming)."""
    wall_v7 = sum(float(recs["V7a"][s]["wall_s"]) for s in sids)
    wall_v9 = sum(float(recs["V9"][s]["wall_s"]) for s in sids)
    wall_ratio = wall_v9 / max(wall_v7, 1e-9)
    ms_v7 = [float(recs["V7a"][s]["policy_ms_mean"]) for s in sids]
    ms_v9 = [float(recs["V9"][s]["policy_ms_mean"]) for s in sids]
    path = folder / "retimed.json"
    retimed = json.loads(path.read_text("utf-8")) if path.exists() else {}
    slow = {}
    for s in sids:
        ms = float(recs["V9"][s]["policy_ms_mean"])
        if ms > MAX_MS:
            slow[s] = {"cluster_ms": ms, "retimed_ms": retimed.get(f"V9|{s}")}
    if any(v["retimed_ms"] is None for v in slow.values()):
        ms_ok: bool | None = None
    else:
        ms_ok = all(v["retimed_ms"] <= MAX_MS for v in slow.values())
    return {
        "wall_s_v7": round(wall_v7, 1),
        "wall_s_v9": round(wall_v9, 1),
        "wall_ratio": round(wall_ratio, 4),
        "wall_pass_1p10": wall_ratio <= 1.10,
        "policy_ms_mean_v7": round(sum(ms_v7) / len(ms_v7), 3),
        "policy_ms_mean_v9": round(sum(ms_v9) / len(ms_v9), 3),
        "policy_ms_ratio": round(sum(ms_v9) / max(sum(ms_v7), 1e-9), 3),
        "slowest_cluster_ms": round(max(ms_v9), 3),
        "ms_10_pass": ms_ok,
        "above_10ms": slow,
    }


def swing_disclosure(recs: Recs, sids: list[str]) -> dict[str, Any]:
    """Mandatory swing disclosure (reported, never a gate)."""
    def top(arm: str, s: str) -> float:
        return float(recs[arm][s]["swings"]["20min"]["max_k_all_hours"])

    work_bad = [
        s
        for s in sids
        if recs["V9"][s]["work_room_steps_over_1p5k"]
        > recs["V7a"][s]["work_room_steps_over_1p5k"]
    ]
    v7_all = sum(
        recs["V7a"][s]["swings"]["20min"]["room_steps_over_1p5k"] for s in sids
    )
    v9_all = sum(
        recs["V9"][s]["swings"]["20min"]["room_steps_over_1p5k"] for s in sids
    )
    return {
        "largest_k_v7": max(top("V7a", s) for s in sids),
        "largest_k_v9": max(top("V9", s) for s in sids),
        "working_hours_worse_than_v7": work_bad,
        "night_and_day_room_steps_over_1p5k": {"V7a": v7_all, "V9": v9_all},
        "night_and_day_change_pct": round(
            100.0 * (v9_all / max(v7_all, 1) - 1.0), 2
        ),
    }


def stage9a(
    manifest: dict[str, Any],
    recs: Recs,
    groups: dict[str, list[str]],
    folder: pathlib.Path,
) -> dict[str, Any]:
    """Evaluate all six locked Stage 9A gates."""
    b30 = groups["balanced30"]
    in_range = b30 + groups["nofp6"]
    every = [s for g in ("balanced30", "stress14", "nofp6") for s in groups[g]]

    comp = {g: compare(recs, sids) for g, sids in groups.items()}
    comp["one_person"] = compare(recs, [s for s in b30 if s.startswith("c1/")])
    comp["two_person"] = compare(recs, [s for s in b30 if s.startswith("c2/")])
    comp["in_range36"] = compare(recs, in_range)
    comp["all50"] = compare(recs, every)

    same_code_ids = list(manifest.get("same_code_ids", []))
    same_code_diffs: dict[str, float | None] = {}
    same_node_ok = True
    for s in same_code_ids:
        r7 = recs["V7a"].get(s)
        ro = recs["V9_off"].get(s)
        if r7 is None or ro is None:
            same_code_diffs[s] = None
            same_node_ok = False
        else:
            same_code_diffs[s] = abs(float(ro["mae"]) - float(r7["mae"]))
            if (
                r7.get("node") != ro.get("node")
                or r7.get("cpu_model") != ro.get("cpu_model")
            ):
                same_node_ok = False
    same_code_ok = (
        bool(same_code_ids)
        and same_node_ok
        and all(v is not None and v == 0.0 for v in same_code_diffs.values())
    )

    cpu_models = sorted(
        {
            str(recs[arm][s].get("cpu_model", ""))
            for arm in ("V7a", "V9")
            for s in every
        }
    )
    paired_node_mismatches = [
        s for s in every if recs["V7a"][s].get("node") != recs["V9"][s].get("node")
    ]
    swallowed_total = sum(int(recs["V9"][s]["swallowed_sensor_errors"]) for s in every)
    sensor_fail_total = sum(int(recs["V9"][s]["sensor_failures"]) for s in every)
    spd = speed_report(recs, every, folder)

    worst_wrong_top5 = sorted(
        (
            (s, float(recs["V9"][s]["releases"]["worst_wrong_k"]),
             int(recs["V9"][s]["releases"]["wrong_events"]),
             round(100.0 * float(recs["V9"][s]["releases"]["wrong_share"]), 3))
            for s in every
        ),
        key=lambda item: -item[1],
    )[:5]

    b30_gb = comp["balanced30"]["comfort_giveback_pct"]
    str_gb = comp["stress14"]["comfort_giveback_pct"]
    gates = {
        "9A1_same_code": same_code_ok,
        "9A2_benefit": (
            comp["balanced30"]["pooled_pct"] <= -1.5
            and comp["one_person"]["pooled_pct"] <= -2.0
            and comp["two_person"]["pooled_pct"] <= -0.5
        ),
        "9A3_no_harm": comp["in_range36"]["worst_pct"] <= 1.0,
        "9A4_tail": (
            comp["all50"]["over5k_v9"] <= comp["all50"]["over5k_v7"]
            and all(
                comp[g]["over5k_v9"] <= comp[g]["over5k_v7"]
                for g in ("balanced30", "stress14", "nofp6")
            )
            and comp["all50"]["max_wrong_k"] <= 3.5
        ),
        "9A5_cost_of_mistakes": (
            b30_gb is not None
            and b30_gb <= 25.0
            and str_gb is not None
            and str_gb <= 25.0
        ),
        "9A6_clean_run": (
            swallowed_total == 0
            and sensor_fail_total == 0
            and len(cpu_models) == 1
            and not paired_node_mismatches
            and spd["wall_pass_1p10"]
        ),
    }
    return {
        "gates": gates,
        "comparisons": comp,
        "same_code_diffs": same_code_diffs,
        "cpu_models": cpu_models,
        "paired_node_mismatches": paired_node_mismatches,
        "swallowed_sensor_errors_total": swallowed_total,
        "sensor_failures_total": sensor_fail_total,
        "worst_wrong_top5": worst_wrong_top5,
        "speed": spd,
        "swings_disclosure": swing_disclosure(recs, every),
        "watch_spike_share": {
            s: recs["V9"][s]["visibility"]["spike_share"]
            for s in WATCH_IDS
            if s in recs["V9"] and recs["V9"][s].get("visibility")
        },
    }


def stage9b(
    manifest: dict[str, Any],
    recs: Recs,
    groups: dict[str, list[str]],
    folder: pathlib.Path,
) -> dict[str, Any]:
    """Evaluate all four locked Stage 9B gates on `fresh_v8-24`."""
    _ = manifest
    fresh = groups["fresh24"]
    comp = {"fresh24": compare(recs, fresh)}
    for n, name in ((1, "one_person"), (2, "two_person")):
        comp[name] = compare(
            recs, [s for s in fresh if recs["V9"][s]["people_per_room"] == n]
        )
    peaks = [recs["V9"][s]["worst_occupied_k"] for s in fresh]
    spd = speed_report(recs, fresh, folder)
    swallowed_total = sum(int(recs["V9"][s]["swallowed_sensor_errors"]) for s in fresh)
    sensor_fail_total = sum(int(recs["V9"][s]["sensor_failures"]) for s in fresh)
    cpu_models = sorted(
        {str(recs[arm][s].get("cpu_model", "")) for arm in ("V7a", "V9") for s in fresh}
    )
    gw_path = folder / "gateway_parity.json"
    gateway = json.loads(gw_path.read_text("utf-8")) if gw_path.exists() else None
    gateway_ok = (
        None
        if gateway is None
        else (
            gateway["scenario_id"] == "building_train_8/atlanta_1"
            and gateway["steps"] == 8641
            and gateway["abs_diff"] <= TOL
        )
    )
    b5_parts = [
        swallowed_total == 0 and sensor_fail_total == 0 and len(cpu_models) == 1,
        spd["wall_pass_1p10"],
        spd["ms_10_pass"],
        gateway_ok,
    ]
    f = comp["fresh24"]
    return {
        "gates": {
            "B1_benefit": (
                f["pooled_pct"] <= -1.0
                and f["wins"] >= 18
                and comp["one_person"]["pooled_pct"] < 0.0
                and comp["two_person"]["pooled_pct"] < 0.0
            ),
            "B2_no_harm": f["worst_pct"] <= 5.0,
            "B3_tail": (
                sum(p > 3.5 for p in peaks) <= 2
                and max(peaks) <= 8.0
                and f["over5k_v9"] <= max(f["over5k_v7"], 24)
            ),
            "B5_clean_run": (
                False
                if False in b5_parts
                else (None if None in b5_parts else True)
            ),
        },
        "comparisons": comp,
        "cpu_models": cpu_models,
        "swallowed_sensor_errors_total": swallowed_total,
        "sensor_failures_total": sensor_fail_total,
        "speed": spd,
        "swings_disclosure": swing_disclosure(recs, fresh),
        "gateway": gateway,
    }


def problems(manifest: dict[str, Any], recs: Recs) -> list[str]:
    """Return missing, short, stale, or inconsistent episodes."""
    out: list[str] = []
    for t in manifest["tasks"]:
        sid = t["scenario"]["scenario_id"]
        for arm in t["arms"]:
            rec = recs[arm].get(sid)
            if rec is None:
                out.append(f"missing {arm} {sid}")
            elif rec["num_steps"] != manifest["steps"]:
                out.append(f"short run {arm} {sid}: {rec['num_steps']}")
            elif rec["v9_hash"] != manifest["v9_hash"]:
                out.append(f"stale run {arm} {sid}")
            elif rec["reward_identity_max_err"] > 1e-6:
                out.append(f"score parts do not add up {arm} {sid}")
    return out


def to_markdown(doc: dict[str, Any]) -> str:
    """Render a readable Markdown summary with mandatory swing disclosure."""
    lines = [
        f"# V9 Stage {doc['stage'].upper()} summary",
        "",
        f"**Verdict: {doc['verdict']}**, `V9_HASH = {doc['v9_hash']}`",
        "",
    ]
    if doc["problems"]:
        lines += [f"Problems: {len(doc['problems'])}", ""]
        lines += [f"- {p}" for p in doc["problems"][:20]]
        return "\n".join(lines) + "\n"
    word = {True: "PASS", False: "FAIL", None: "MISSING EVIDENCE"}
    lines += ["| Gate | Result |", "|---|---|"]
    lines += [f"| {g} | {word[v]} |" for g, v in doc["gates"].items()]
    lines += [
        "",
        (
            "| Set | n | V7 | V9 | Change | Wins | Worst | >5 K V7/V9 "
            "| Peak V7/V9 | Max wrong K | Giveback % |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in doc["comparisons"].items():
        gb = (
            f"{c['comfort_giveback_pct']:.1f}%"
            if c["comfort_giveback_pct"] is not None
            else "n/a"
        )
        lines.append(
            f"| {name} | {c['n']} | {c['v7']:.6f} | {c['v9']:.6f} | "
            f"{c['pooled_pct']:+.2f}% | {c['wins']} | {c['worst_pct']:+.2f}% "
            f"`{c['worst_scenario']}` | {c['over5k_v7']}/{c['over5k_v9']} | "
            f"{c['peak_k_v7']:.2f}/{c['peak_k_v9']:.2f} K | "
            f"{c['max_wrong_k']:.2f} K | {gb} |"
        )
    sw = doc["swings_disclosure"]
    lines += [
        "",
        "**Mandatory overnight swings disclosure (20-min swings > 1.5 K, all hours):** "
        f"V7 = `{sw['night_and_day_room_steps_over_1p5k']['V7a']}`, "
        f"V9 = `{sw['night_and_day_room_steps_over_1p5k']['V9']}` "
        f"(`{sw['night_and_day_change_pct']:+.2f}%`), "
        f"working-hours worse = `{len(sw['working_hours_worse_than_v7'])}`, "
        f"largest swing V7/V9 = `{sw['largest_k_v7']:.2f}/{sw['largest_k_v9']:.2f} K`.",
    ]
    skip = {"gates", "comparisons", "problems", "stage", "verdict", "v9_hash"}
    rest = {k: v for k, v in doc.items() if k not in skip}
    lines += ["", "```json", json.dumps(rest, indent=1), "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write `summary.json` and `summary.md` next to the manifest."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    folder = args.manifest.resolve().parent
    recs = _load(folder / "cache")
    doc: dict[str, Any] = {
        "stage": manifest["stage"],
        "v9_hash": manifest["v9_hash"],
        "problems": problems(manifest, recs),
        "sensor_failures": {
            s: r["sensor_error"]
            for s, r in recs["V9"].items()
            if r["sensor_failures"] or r["swallowed_sensor_errors"]
        },
    }
    if doc["problems"]:
        doc["verdict"] = "INCOMPLETE"
    else:
        groups: dict[str, list[str]] = {}
        for t in manifest["tasks"]:
            s = t["scenario"]
            groups.setdefault(s["group"], []).append(s["scenario_id"])
        rules = stage9a if manifest["stage"] == "9a" else stage9b
        doc.update(rules(manifest, recs, groups, folder))
        results = list(doc["gates"].values())
        doc["verdict"] = (
            "FAIL"
            if False in results
            else ("INCOMPLETE" if None in results else "PASS")
        )
    atomic_write_json(folder / "summary.json", doc)
    (folder / "summary.md").write_text(to_markdown(doc), encoding="utf-8")
    print(to_markdown(doc)[:2200])


if __name__ == "__main__":
    main()
