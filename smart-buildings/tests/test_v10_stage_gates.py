"""Check the Stage 10 gate script against the saved V7 and V9 runs."""

from __future__ import annotations

import copy
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.v10 import summarize_v10_stage as s10  # noqa: E402

V7, V9 = {}, {}
for _rel in s10.SAVED:
    V7.update(s10.load(REPO_ROOT / _rel / "V7a"))
    V9.update(s10.load(REPO_ROOT / _rel / "V9"))
GROUPS: dict[str, list[str]] = {}
for _s, _r in V9.items():
    GROUPS.setdefault(_r["group"], []).append(_s)
SAME = GROUPS["balanced30"][:5]
GATEWAY = {"abs_diff": 5e-11}


def scaled(factor: float) -> dict:
    """V9 records with every score part multiplied by `factor`."""
    out = copy.deepcopy(V9)
    for r in out.values():
        for k in ("mae", "comfort_loss", "cost_loss", "carbon_loss"):
            r[k] *= factor
    return out


def test_reproduces_published_v9_numbers() -> None:
    b30 = s10.compare(V7, V9, GROUPS["balanced30"])
    f24 = s10.compare(V7, V9, GROUPS["fresh24"])
    assert (round(b30["pct"], 2), round(f24["pct"], 2)) == (-1.76, -1.62)
    assert (f24["wins"], f24["worse"], f24["over5k"]) == (22, 0, [308, 307])
    assert round(b30["giveback_pct"], 1) == 13.6
    assert round(s10.wrong_k(V9, list(V9)), 2) == 3.08


def test_10a_needs_a_gain_over_v9() -> None:
    same = s10.gates_10a(V7, V9, V9, V9, GROUPS, SAME)["gates"]
    assert same.pop("10A2_benefit") is False and all(same.values())
    better = scaled(0.99)
    assert all(s10.gates_10a(V7, V9, better, V9, GROUPS, SAME)["gates"].values())
    assert not s10.gates_10a(V7, V9, better, better, GROUPS, SAME)["gates"][
        "10A1_same_code"
    ]


def test_10b_gates_fail_when_they_should() -> None:
    ids = GROUPS["fresh24"]
    assert s10.verdict(s10.gates_10b(V7, V9, ids, None)["gates"]) == "INCOMPLETE"
    assert s10.verdict(s10.gates_10b(V7, scaled(1.03), ids, GATEWAY)["gates"]) == "FAIL"
    for key, value, gate in (
        ("worst_occupied_k", 20.0, "10B3_tail"),
        ("steps_over_5k", 9999, "10B3_tail"),
        ("policy_ms_mean", 15.1, "10B4_clean_run"),
        ("sensor_failures", 1, "10B4_clean_run"),
    ):
        bad = copy.deepcopy(V9)
        bad[ids[0]][key] = value
        assert s10.gates_10b(V7, bad, ids, GATEWAY)["gates"][gate] is False
    assert s10.gates_10b(V7, V9, ids, {"abs_diff": 1e-6})["gates"][
        "10B4_clean_run"
    ] is False


def test_decision_order() -> None:
    def pick(v9: str, v10: str | None, score: float = 0.9) -> str:
        res = {"V9": {"verdict": v9}}
        if v10 is not None:
            res["V10"] = {"verdict": v10}
        return s10.choose(res, {"V9": 1.0, "V10": score})

    assert pick("PASS", "PASS") == "V10"
    assert pick("PASS", "PASS", 1.1) == "V9"
    assert pick("PASS", "FAIL") == "V9"
    assert pick("PASS", None) == "V9"
    assert pick("FAIL", "PASS") == "V10"
    assert pick("FAIL", "FAIL") == "V7"
    assert pick("FAIL", "INCOMPLETE") == "UNDECIDED"
