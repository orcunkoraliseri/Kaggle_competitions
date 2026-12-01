"""Analyze gathered rollout caches with LOBO CV, worst-3 CVaR20%, and regime breakdown."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from sb_ctrl.io import REPORTS_DIR

CACHE_ROOT = REPORTS_DIR / "rollout_cache"
ROLLOUTS_DIR = REPORTS_DIR / "rollouts"


def _load_episodes(run_id: str) -> list[dict[str, Any]]:
    rp = ROLLOUTS_DIR / f"{run_id}.json"
    if rp.exists():
        data = json.loads(rp.read_text(encoding="utf-8"))
        if data.get("episodes"):
            return list(data["episodes"])
    cdir = CACHE_ROOT / run_id
    if cdir.exists():
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cdir.glob("*.json"))]
    raise FileNotFoundError(f"No episodes found for {run_id}")


def summarize_run(run_id: str) -> dict[str, Any]:
    eps = _load_episodes(run_id)
    df = pd.DataFrame(eps)
    maes = df["mae_vs_zero"].to_numpy(dtype=np.float64)
    k20 = max(1, int(np.ceil(0.20 * len(maes))))
    cvar20 = float(np.mean(np.sort(maes)[-k20:]))
    bldg_means = df.groupby("building")["mae_vs_zero"].mean().to_dict()
    lobo_worst_bldg = max(bldg_means.values()) if bldg_means else float("nan")
    return {
        "run_id": run_id,
        "n": len(df),
        "mean_mae": float(np.mean(maes)),
        "cvar20_mae": cvar20,
        "worst_mae": float(np.max(maes)),
        "mean_p": float(df["mean_p_term"].mean()),
        "mean_ce": float((df["mean_c_term"] + df["mean_e_term"]).mean()),
        "occ_gt5k_pct": float(df["pct_occ_steps_gt5k"].mean()),
        "worst_k": float(df["worst_occ_excursion_k"].max()),
        "pol_mean_ms": float(df["policy_ms_per_step"].mean()),
        "pol_max_ms": float(df["policy_ms_per_step"].max()),
        "bldg_means": bldg_means,
        "lobo_worst_bldg_mae": float(lobo_worst_bldg),
        "df": df,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare gathered rollout runs with LOBO and CVaR20%.")
    ap.add_argument("run_ids", nargs="+", help="Run IDs to compare")
    args = ap.parse_args()

    summaries = [summarize_run(r) for r in args.run_ids]
    print("=== Overall Comparison ===", flush=True)
    for s in summaries:
        b_str = " ".join(f"{k.replace('building_train_', 'b')}={v:.5f}" for k, v in sorted(s["bldg_means"].items()))
        print(
            f"{s['run_id']:24s} n={s['n']:2d} MAE={s['mean_mae']:.6f} CVaR20={s['cvar20_mae']:.6f} "
            f"p={s['mean_p']:.6f} c+e={s['mean_ce']:.6f} >5K={s['occ_gt5k_pct']:.2f}% worstK={s['worst_k']:.2f} "
            f"pol={s['pol_mean_ms']:.2f}/{s['pol_max_ms']:.2f}ms [{b_str}]",
            flush=True,
        )

    if len(summaries) >= 2:
        ref = summaries[0]["df"].set_index("scenario_id")
        print(f"\n=== Delta vs {summaries[0]['run_id']} ===", flush=True)
        for s in summaries[1:]:
            cur = s["df"].set_index("scenario_id")
            common = ref.index.intersection(cur.index)
            diff = cur.loc[common, "mae_vs_zero"] - ref.loc[common, "mae_vs_zero"]
            wins = int((diff < 0).sum())
            worst_gain = float(diff.min())
            worst_loss = float(diff.max())
            print(
                f"{s['run_id']:24s}: wins={wins}/{len(common)} "
                f"mean_delta={diff.mean():+.6f} best={worst_gain:+.6f} ({diff.idxmin()}) "
                f"worst={worst_loss:+.6f} ({diff.idxmax()})",
                flush=True,
            )

        print("\n=== Per-Scenario Common Comparison ===", flush=True)
        common_all = sorted(set.intersection(*(set(s["df"]["scenario_id"]) for s in summaries)))
        for sid in common_all:
            parts = []
            for s in summaries:
                r = s["df"].set_index("scenario_id").loc[sid]
                ce = float(r["mean_c_term"]) + float(r["mean_e_term"])
                parts.append(
                    f"{s['run_id']}=({r['mae_vs_zero']:.5f}, p={r['mean_p_term']:+.5f}, ce={ce:.5f}, wk={r['worst_occ_excursion_k']:.2f})"
                )
            print(f"{sid:28s}: " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
