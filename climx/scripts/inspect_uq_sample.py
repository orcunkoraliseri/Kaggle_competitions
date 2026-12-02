"""Stream-inspect UQ sample_submission.csv inside climx-uq-track.zip without extracting 4 GB CSV."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    zip_path = root / "data" / "raw" / "climx-uq-track.zip"
    out_path = root / "reports" / "uq_schema.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("sample_submission.csv", "r") as raw_f:
            text_f = io.TextIOWrapper(raw_f, encoding="utf-8", newline="")
            reader = csv.reader(text_f)
            header = next(reader)

            n_rows = 0
            first_row_id = None
            last_row_id = None
            times_seen: dict[str, int] = {}
            lat_min = float("inf")
            lat_max = float("-inf")
            lon_min = float("inf")
            lon_max = float("-inf")

            # Track min/max/mean for the 15 median (q=0.5) columns and check quantile monotonicity on a sample
            q50_cols = [i for i, c in enumerate(header) if c.endswith("_0.5")]
            q50_names = [header[i][:-4] for i in q50_cols]
            q50_sum = np.zeros(len(q50_cols), dtype=np.float64)
            q50_min = np.full(len(q50_cols), np.inf, dtype=np.float64)
            q50_max = np.full(len(q50_cols), -np.inf, dtype=np.float64)
            nan_count = 0

            # Also track first year (2015) vs last year (2100) mean for q50 to see if constant baseline
            y2015_sum = np.zeros(len(q50_cols), dtype=np.float64)
            y2015_n = 0
            y2100_sum = np.zeros(len(q50_cols), dtype=np.float64)
            y2100_n = 0

            sample_rows = []
            for row in reader:
                rid = int(row[0])
                if first_row_id is None:
                    first_row_id = rid
                last_row_id = rid
                t_val = row[1]
                times_seen[t_val] = times_seen.get(t_val, 0) + 1
                lat_v = float(row[2])
                lon_v = float(row[3])
                if lat_v < lat_min:
                    lat_min = lat_v
                if lat_v > lat_max:
                    lat_max = lat_v
                if lon_v < lon_min:
                    lon_min = lon_v
                if lon_v > lon_max:
                    lon_max = lon_v

                vals = np.array([float(row[i]) for i in q50_cols], dtype=np.float64)
                if not np.isfinite(vals).all():
                    nan_count += 1
                q50_sum += vals
                q50_min = np.minimum(q50_min, vals)
                q50_max = np.maximum(q50_max, vals)

                if t_val.startswith("2015"):
                    y2015_sum += vals
                    y2015_n += 1
                elif t_val.startswith("2100"):
                    y2100_sum += vals
                    y2100_n += 1

                if n_rows < 3:
                    sample_rows.append(row[:15])
                n_rows += 1

    sorted_times = sorted(times_seen.keys())
    summary = {
        "zip_path": str(zip_path),
        "n_rows": n_rows,
        "n_columns": len(header),
        "columns": header,
        "first_row_id": first_row_id,
        "last_row_id": last_row_id,
        "n_unique_times": len(sorted_times),
        "first_time": sorted_times[0] if sorted_times else None,
        "last_time": sorted_times[-1] if sorted_times else None,
        "rows_per_timestep": list(set(times_seen.values())),
        "lat_min": lat_min,
        "lat_max": lat_max,
        "lon_min": lon_min,
        "lon_max": lon_max,
        "q50_nonfinite_rows": nan_count,
        "q50_stats": {
            name: {
                "min": float(q50_min[i]),
                "max": float(q50_max[i]),
                "mean": float(q50_sum[i] / max(n_rows, 1)),
                "mean_2015": float(y2015_sum[i] / max(y2015_n, 1)),
                "mean_2100": float(y2100_sum[i] / max(y2100_n, 1)),
            }
            for i, name in enumerate(q50_names)
        },
        "sample_rows_first_15_cols": sample_rows,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}: n_rows={n_rows}, n_cols={len(header)}, times={len(sorted_times)}")


if __name__ == "__main__":
    main()
