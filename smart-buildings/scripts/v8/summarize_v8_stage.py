"""Apply the pre-registered Stage 8A or Stage 8B gates and write the summary.

Every limit below is copied from `reports/v8_preregistration.md`. Side evidence
that cannot come from the job array is read from the stage folder when present:
  - `other_platform/V8/*.json`: reruns on the other system (Mac or Linux) for the
    same-result check (8A).
  - `retimed.json`: `{"<arm>|<scenario>": ms}` measured on the named machine.
  - `gateway_parity.json`: `{"scenario_id", "steps", "abs_diff"}` (8B).
A missing piece leaves the verdict at `INCOMPLETE`; it never counts as a pass.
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

TOL = 1e-9
MAX_MS = 10.0
PARITY_IDS = (
    "c1/building_train_8/fairbanks_8",
    "v2_stress/v2_cold_heavy_m15k",
    "nofp/building_train_8/atlanta_1",
)
WATCH_IDS = ("c1/building_train_8/fairbanks_8", "c2/building_train_8/fairbanks_8")
Recs = dict[str, dict[str, dict[str, Any]]]


def _load(folder: pathlib.Path) -> Recs:
    """Read `<folder>/<arm>/*.json` into `{arm: {scenario_id: record}}`."""
    out: Recs = {"V7a": {}, "V8": {}}
    for arm, recs in out.items():
        for path in sorted((folder / arm).glob("*.json")):
            rec = json.loads(path.read_text(encoding="utf-8"))
            recs[rec["scenario_id"]] = rec
    return out


def compare(recs: Recs, sids: list[str]) -> dict[str, Any]:
    """V8 against V7 on one scenario set (negative percentages are better)."""
    v7 = {s: recs["V7a"][s]["mae"] for s in sids}
    v8 = {s: recs["V8"][s]["mae"] for s in sids}
    pct = {s: 100.0 * (v8[s] / v7[s] - 1.0) for s in sids}
    worst = max(pct, key=lambda s: pct[s])
    return {
        "n": len(sids),
        "v7": sum(v7.values()) / len(sids),
        "v8": sum(v8.values()) / len(sids),
        "pooled_pct": 100.0 * (sum(v8.values()) / sum(v7.values()) - 1.0),
        "wins": sum(p < 0.0 for p in pct.values()),
        "worse": sum(p > 0.0 for p in pct.values()),
        "worst_pct": pct[worst],
        "worst_scenario": worst,
        "over5k_v7": sum(recs["V7a"][s]["steps_over_5k"] for s in sids),
        "over5k_v8": sum(recs["V8"][s]["steps_over_5k"] for s in sids),
        "peak_k_v7": max(recs["V7a"][s]["worst_occupied_k"] for s in sids),
        "peak_k_v8": max(recs["V8"][s]["worst_occupied_k"] for s in sids),
        "max_wrong_release_pct": 100.0
        * max(recs["V8"][s]["releases"]["wrong_share"] for s in sids),
    }


def speed(recs: Recs, sids: list[str], folder: pathlib.Path) -> dict[str, Any]:
    """Speed rule: re-timed numbers replace episodes above the limit."""
    path = folder / "retimed.json"
    retimed = json.loads(path.read_text("utf-8")) if path.exists() else {}
    slow = {}
    for s in sids:
        ms = recs["V8"][s]["policy_ms_mean"]
        if ms > MAX_MS:
            slow[s] = {"cluster_ms": ms, "retimed_ms": retimed.get(f"V8|{s}")}
    if any(v["retimed_ms"] is None for v in slow.values()):
        ok = None
    else:
        ok = all(v["retimed_ms"] <= MAX_MS for v in slow.values())
    return {
        "pass": ok,
        "slowest_cluster_ms": max(recs["V8"][s]["policy_ms_mean"] for s in sids),
        "above_limit": slow,
    }


def swing_rule(recs: Recs, sids: list[str]) -> dict[str, Any]:
    """A5 swings, relative to V7 (see Section 3 of the pre-registration)."""
    def top(arm: str, s: str) -> float:
        return float(recs[arm][s]["swings"]["20min"]["max_k_all_hours"])

    work_bad = [
        s
        for s in sids
        if recs["V8"][s]["work_room_steps_over_1p5k"]
        > recs["V7a"][s]["work_room_steps_over_1p5k"]
    ]
    far = [s for s in sids if top("V8", s) > top("V7a", s) + 1.0]
    v7_max, v8_max = (max(top(a, s) for s in sids) for a in ("V7a", "V8"))
    return {
        "pass": not work_bad and not far and v8_max <= v7_max,
        "largest_k_v7": v7_max,
        "largest_k_v8": v8_max,
        "working_hours_worse_than_v7": work_bad,
        "more_than_1k_above_v7": far,
        "night_and_day_room_steps_over_1p5k": {
            a: sum(recs[a][s]["swings"]["20min"]["room_steps_over_1p5k"] for s in sids)
            for a in ("V7a", "V8")
        },
    }


def stage8a(recs: Recs, groups: dict[str, list[str]], folder: pathlib.Path) -> dict[str, Any]:
    """Gates A1-A5 plus the package-equals-prototype check."""
    b30, every = groups["balanced30"], [s for g in groups.values() for s in g]
    comp = {g: compare(recs, sids) for g, sids in groups.items()}
    comp["one_person"] = compare(recs, [s for s in b30 if s.startswith("c1/")])
    comp["two_person"] = compare(recs, [s for s in b30 if s.startswith("c2/")])

    diag_diff = 0.0
    for arm, old in (("V7a", "V7a_Base"), ("V8", "V8_DetWait")):
        for s in b30:
            path = REPO_ROOT / f"reports/v8_diag/cache/{old}/{s.replace('/', '__')}.json"
            ref = json.loads(path.read_text(encoding="utf-8"))["mae"]
            diag_diff = max(diag_diff, abs(ref - recs[arm][s]["mae"]))

    wrong = {s: recs["V8"][s]["releases"]["wrong_share"] for s in every}
    share = 100.0 * (
        sum(recs["V8"][s]["afternoon_comfort_loss"] for s in b30)
        / sum(recs["V8"][s]["mae"] for s in b30)
    )
    swings, fast = swing_rule(recs, every), speed(recs, every, folder)
    other = _load(folder / "other_platform")["V8"]
    parity: dict[str, float | None] = {}
    for s in PARITY_IDS:
        a, b = recs["V8"][s], other.get(s)
        usable = (
            b is not None
            and b["num_steps"] == a["num_steps"]
            and b["v8_hash"] == a["v8_hash"]
            and {a["platform"].split("-")[0], b["platform"].split("-")[0]}
            == {"Darwin", "Linux"}
        )
        parity[s] = abs(b["mae"] - a["mae"]) if usable else None
    same = (
        None if None in parity.values() else max(parity.values()) <= TOL  # type: ignore[type-var]
    )
    a5_parts = [swings["pass"], fast["pass"], same]
    gates = {
        "equivalence": diag_diff <= TOL,
        "A1": comp["balanced30"]["pooled_pct"] <= -1.5
        and comp["one_person"]["pooled_pct"] <= -2.0
        and comp["two_person"]["pooled_pct"] <= -0.5,
        "A2": comp["balanced30"]["worse"] <= 4 and comp["balanced30"]["worst_pct"] <= 5.0,
        "A3": max(wrong.values()) <= 0.01 and share <= 1.0,
        "A4": all(comp[g]["over5k_v8"] <= comp[g]["over5k_v7"] for g in groups),
        "A5": False if False in a5_parts else (None if None in a5_parts else True),
    }
    return {
        "gates": gates,
        "comparisons": comp,
        "prototype_max_diff": diag_diff,
        "wrong_release_top5": sorted(wrong.items(), key=lambda kv: -kv[1])[:5],
        "afternoon_comfort_share_pct": share,
        "swings": swings,
        "speed": fast,
        "mac_vs_linux_diff": parity,
        "watch_spike_share": {
            s: recs["V8"][s]["visibility"]["spike_share"] for s in WATCH_IDS
        },
    }


def stage8b(recs: Recs, groups: dict[str, list[str]], folder: pathlib.Path) -> dict[str, Any]:
    """Gates B1-B5."""
    fresh, every = groups["fresh24"], [s for g in groups.values() for s in g]
    comp = {g: compare(recs, sids) for g, sids in groups.items()}
    for n, name in ((1, "one_person"), (2, "two_person")):
        comp[name] = compare(
            recs, [s for s in fresh if recs["V8"][s]["people_per_room"] == n]
        )
    peaks = [recs["V8"][s]["worst_occupied_k"] for s in fresh]
    fast = speed(recs, every, folder)
    path = folder / "gateway_parity.json"
    gateway = json.loads(path.read_text("utf-8")) if path.exists() else None
    gateway_ok = None if gateway is None else (
        gateway["scenario_id"] == "building_train_8/atlanta_1"
        and gateway["steps"] == 8641
        and gateway["abs_diff"] <= TOL
    )
    b5_parts = [fast["pass"], gateway_ok]
    f = comp["fresh24"]
    all_peaks = [recs["V8"][s]["worst_occupied_k"] for s in every]
    return {
        "gates": {
            "B1": f["pooled_pct"] <= -1.0
            and f["wins"] >= 18
            and comp["one_person"]["pooled_pct"] < 0.0
            and comp["two_person"]["pooled_pct"] < 0.0,
            "B2": f["worst_pct"] <= 5.0,
            "B3": sum(p > 3.5 for p in peaks) <= 2
            and max(peaks) <= 8.0
            and f["over5k_v8"] <= max(f["over5k_v7"], 24),
            "B4": comp["pooled33"]["v8"] <= comp["pooled33"]["v7"],
            "B5": False if False in b5_parts else (None if None in b5_parts else True),
        },
        "comparisons": comp,
        "speed": fast,
        "gateway": gateway,
        "claims_only": {
            "tail_safe": sum(p <= 3.5 for p in all_peaks) >= 0.95 * len(all_peaks)
            and comp["fresh24"]["over5k_v8"] + comp["pooled33"]["over5k_v8"] == 0,
            "never_releases_occupied_room": sum(
                recs["V8"][s]["releases"]["wrong_room_steps"] for s in every
            )
            == 0,
        },
    }


def problems(manifest: dict[str, Any], recs: Recs) -> list[str]:
    """Missing, short, stale or internally inconsistent episodes."""
    out = []
    for t in manifest["tasks"]:
        arm, sid = t["arm"], t["scenario"]["scenario_id"]
        rec = recs[arm].get(sid)
        if rec is None:
            out.append(f"missing {arm} {sid}")
        elif rec["num_steps"] != manifest["steps"]:
            out.append(f"short run {arm} {sid}: {rec['num_steps']}")
        elif rec["v8_hash"] != manifest["v8_hash"]:
            out.append(f"stale run {arm} {sid}")
        elif rec["reward_identity_max_err"] > 1e-6:
            out.append(f"score parts do not add up {arm} {sid}")
    return out


def to_markdown(doc: dict[str, Any]) -> str:
    """Render the summary for reading."""
    lines = [f"# V8 Stage {doc['stage'].upper()} summary", "", f"**Verdict: {doc['verdict']}**, "
             f"`V8_HASH = {doc['v8_hash']}`", ""]
    if doc["problems"]:
        lines += [f"Problems: {len(doc['problems'])}", ""]
        lines += [f"- {p}" for p in doc["problems"][:20]]
        return "\n".join(lines) + "\n"
    word = {True: "PASS", False: "FAIL", None: "MISSING EVIDENCE"}
    lines += ["| Gate | Result |", "|---|---|"]
    lines += [f"| {g} | {word[v]} |" for g, v in doc["gates"].items()]
    lines += [
        "",
        "| Set | n | V7 | V8 | Change | Wins | Worst | >5 K V7/V8 | Peak V7/V8 | Wrong rel. |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in doc["comparisons"].items():
        lines.append(
            f"| {name} | {c['n']} | {c['v7']:.6f} | {c['v8']:.6f} | "
            f"{c['pooled_pct']:+.2f}% | {c['wins']} | {c['worst_pct']:+.2f}% "
            f"`{c['worst_scenario']}` | {c['over5k_v7']}/{c['over5k_v8']} | "
            f"{c['peak_k_v7']:.2f}/{c['peak_k_v8']:.2f} K | "
            f"{c['max_wrong_release_pct']:.3f}% |"
        )
    skip = {"gates", "comparisons", "problems", "stage", "verdict", "v8_hash"}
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
        "v8_hash": manifest["v8_hash"],
        "problems": problems(manifest, recs),
        "sensor_failures": {
            s: r["sensor_error"] for s, r in recs["V8"].items() if r["sensor_failures"]
        },
    }
    if doc["problems"]:
        doc["verdict"] = "INCOMPLETE"
    else:
        groups: dict[str, list[str]] = {}
        for t in manifest["tasks"]:
            if t["arm"] == "V8":
                s = t["scenario"]
                groups.setdefault(s["group"], []).append(s["scenario_id"])
        rules = stage8a if manifest["stage"] == "8a" else stage8b
        doc.update(rules(recs, groups, folder))
        results = list(doc["gates"].values())
        doc["verdict"] = (
            "FAIL" if False in results else "INCOMPLETE" if None in results else "PASS"
        )
    atomic_write_json(folder / "summary.json", doc)
    (folder / "summary.md").write_text(to_markdown(doc), encoding="utf-8")
    print(to_markdown(doc)[:1800])


if __name__ == "__main__":
    main()
