"""Generate and verify frozen 3-tier CV splits (reports/folds.csv) and seed anchor."""

from __future__ import annotations

from sb_ctrl.cv import FOLDS_PATH, save_folds
from sb_ctrl.experiment import seed_anchor_from_eda


def main() -> None:
    df = save_folds(FOLDS_PATH)
    print(f"Saved frozen folds to {FOLDS_PATH} ({len(df)} total rows):", flush=True)
    print(df.groupby(["tier", "is_locked"])["scenario_id"].count().to_string(), flush=True)
    seed_anchor_from_eda()
    print("Seeded anchor_pid_water into reports/experiment_log.csv.", flush=True)


if __name__ == "__main__":
    main()
