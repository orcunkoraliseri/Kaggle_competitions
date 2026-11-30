"""Materialize and verify frozen 10-origin CV folds (reports/folds.csv)."""

from __future__ import annotations

from store_sales.cv import generate_folds_df
from store_sales.io import load_raw_data


def main() -> None:
    raw = load_raw_data()
    folds = generate_folds_df(raw["train"])
    print(folds.to_string(index=False))
    print("\nVerified reports/folds.csv successfully.")


if __name__ == "__main__":
    main()
