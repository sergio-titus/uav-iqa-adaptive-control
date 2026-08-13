#!/usr/bin/env python3
"""Combine evaluation CSV files and report mean ± standard deviation by method."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

METRICS = [
    "return", "mean_quality", "fraction_ge80", "mean_abs_error_to_80",
    "mean_altitude_m", "mean_speed_mps", "coverage_fraction", "energy_used",
    "coverage_per_second", "coverage_per_energy", "mission_time_s",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/summary.csv"))
    args = parser.parse_args()
    frames = []
    for path in args.csv:
        if not path.is_file():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    data = pd.concat(frames, ignore_index=True)
    missing = [name for name in ["method", *METRICS] if name not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    rows = []
    for method, group in data.groupby("method", sort=True):
        row = {"method": method, "episodes": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1)
        row["mission_completion_rate"] = group["mission_completed"].astype(float).mean()
        row["early_termination_rate"] = group["ended_early"].astype(float).mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 240):
        print(summary.to_string(index=False))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
