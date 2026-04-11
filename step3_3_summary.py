import csv
import os
from typing import Dict, List

from helpers import ensure_dir
from step3_common import print_table

# -------------------------
# Constants
# -------------------------
# Input CSV files created by steps 3.1 and 3.2.
STEP3_1_CSV = os.path.join("hw_results", "step3_1_edge", "metrics_edge.csv")
STEP3_2_CSV = os.path.join("hw_results", "step3_2_smoothing", "metrics_smoothing.csv")
# Final summary files for the report.
OUT_DIR = os.path.join("hw_results", "step3_3_summary")
OUT_ALL = os.path.join(OUT_DIR, "metrics_all.csv")
OUT_BY_FILTER = os.path.join(OUT_DIR, "metrics_by_filter.csv")


def read_csv_rows(path: str) -> List[Dict[str, object]]:
    if not os.path.exists(path):
        return []

    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "image": row["image"],
                    "filter": row["filter"],
                    "base_params": row["base_params"],
                    "variant_params": row["variant_params"],
                    "sad": int(row["sad"]),
                    "mean_abs_diff": row["mean_abs_diff"],
                }
            )
    return rows


def save_rows(rows: List[Dict[str, object]], out_path: str) -> None:
    if not rows:
        return

    fieldnames = ["image", "filter", "base_params", "variant_params", "sad", "mean_abs_diff"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_by_filter(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    # This aggregation makes it easy to compare filters at a glance in the report.
    stat: Dict[str, Dict[str, float]] = {}

    for row in rows:
        name = str(row["filter"])
        sad = int(row["sad"])
        mad = float(row["mean_abs_diff"])
        if name not in stat:
            stat[name] = {"sad_sum": 0.0, "mad_sum": 0.0, "count": 0.0}
        stat[name]["sad_sum"] += sad
        stat[name]["mad_sum"] += mad
        stat[name]["count"] += 1.0

    out: List[Dict[str, object]] = []
    for name, data in sorted(stat.items()):
        count = data["count"]
        out.append(
            {
                "filter": name,
                "avg_sad": int(round(data["sad_sum"] / count)),
                "avg_mean_abs_diff": f"{(data['mad_sum'] / count):.4f}",
                "experiments": int(count),
            }
        )
    return out


def save_filter_agg(rows: List[Dict[str, object]], out_path: str) -> None:
    if not rows:
        return

    fieldnames = ["filter", "avg_sad", "avg_mean_abs_diff", "experiments"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_filter_agg(rows: List[Dict[str, object]]) -> None:
    print("\nStep 3.3 - Summary by filter")
    print("-" * 66)
    print(f"{'filter':<14} {'avg_sad':>14} {'avg_mad':>14} {'experiments':>14}")
    print("-" * 66)
    for r in rows:
        print(
            f"{str(r['filter']):<14} {int(r['avg_sad']):>14} "
            f"{str(r['avg_mean_abs_diff']):>14} {int(r['experiments']):>14}"
        )


def main() -> None:
    ensure_dir(OUT_DIR)

    rows_31 = read_csv_rows(STEP3_1_CSV)
    rows_32 = read_csv_rows(STEP3_2_CSV)
    all_rows = rows_31 + rows_32

    if not all_rows:
        print("No input data found. Run step3_1 and step3_2 first.")
        return

    save_rows(all_rows, OUT_ALL)
    print_table(all_rows, "Step 3.3 - Combined table")

    agg = aggregate_by_filter(all_rows)
    save_filter_agg(agg, OUT_BY_FILTER)
    print_filter_agg(agg)

    print("\nSaved outputs to:")
    print(f"- {OUT_ALL}")
    print(f"- {OUT_BY_FILTER}")


if __name__ == "__main__":
    main()
