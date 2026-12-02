"""Generate frozen Leave-One-SSP-Out CV fold table reports/folds.csv."""

from pathlib import Path
from climx_emu.cv import write_folds_csv


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = write_folds_csv(root / "reports" / "folds.csv")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
