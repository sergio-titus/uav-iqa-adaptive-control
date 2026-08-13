#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize_file(path):
    df = pd.read_csv(path)

    if df.empty:
        raise RuntimeError(
            f"No rows in evaluation file: {path}"
        )

    controller = str(
        df["controller"].iloc[0]
    )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    numeric_columns = [
        "time_s",
        "step",
        "episode",
        "quality",
        "quality_error",
        "quality_age_s",
        "reward",
        "action",
        "altitude_m",
        "commanded_altitude_m",
        "ground_speed_mps",
        "commanded_speed_mps",
        "wind_mps",
        "route_index",
        "route_direction",
        "turnaround_count",
        "distance_to_waypoint_m",
    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    # --------------------------------------------------------
    # Quality
    # --------------------------------------------------------

    quality = df[
        "quality"
    ].dropna()

    mean_quality = float(
        quality.mean()
    )

    min_quality = float(
        quality.min()
    )

    max_quality = float(
        quality.max()
    )

    std_quality = float(
        quality.std(ddof=0)
    )

    fraction_ge_065 = float(
        (
            quality >= 0.65
        ).mean()
    )

    fraction_065_070 = float(
        (
            (quality >= 0.65)
            &
            (quality <= 0.70)
        ).mean()
    )

    fraction_lt_065 = float(
        (
            quality < 0.65
        ).mean()
    )

    mean_quality_deficit = float(
        np.maximum(
            0.65
            - quality.to_numpy(),
            0.0,
        ).mean()
    )

    # --------------------------------------------------------
    # Flight behavior
    # --------------------------------------------------------

    altitude = df[
        "altitude_m"
    ].dropna()

    speed = df[
        "ground_speed_mps"
    ].dropna()

    mean_altitude = float(
        altitude.mean()
    )

    std_altitude = float(
        altitude.std(ddof=0)
    )

    mean_speed = float(
        speed.mean()
    )

    std_speed = float(
        speed.std(ddof=0)
    )

    # --------------------------------------------------------
    # Reward
    # --------------------------------------------------------

    reward = df[
        "reward"
    ].dropna()

    mean_reward = (
        float(reward.mean())
        if len(reward)
        else np.nan
    )

    cumulative_reward = (
        float(reward.sum())
        if len(reward)
        else np.nan
    )

    # --------------------------------------------------------
    # Time
    # --------------------------------------------------------

    elapsed_time_s = float(
        df[
            "time_s"
        ].max()
    )

    # --------------------------------------------------------
    # Route behavior
    # --------------------------------------------------------

    if (
        "turnaround_count"
        in df.columns
        and
        df[
            "turnaround_count"
        ].notna().any()
    ):

        turnaround_count = int(
            df[
                "turnaround_count"
            ].max()
            -
            df[
                "turnaround_count"
            ].min()
        )

    else:

        turnaround_count = 0

    if (
        "route_index"
        in df.columns
        and
        df[
            "route_index"
        ].notna().any()
    ):

        max_route_index = int(
            df[
                "route_index"
            ].max()
        )

    else:

        max_route_index = -1

    # --------------------------------------------------------
    # Wind
    # --------------------------------------------------------

    wind = df[
        "wind_mps"
    ].dropna()

    mean_wind = (
        float(wind.mean())
        if len(wind)
        else np.nan
    )

    burst_fraction = (
        float(
            df[
                "wind_burst"
            ]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                ]
            )
            .mean()
        )
        if "wind_burst"
        in df.columns
        else np.nan
    )

    # --------------------------------------------------------
    # Fresh IQA fraction
    # --------------------------------------------------------

    fresh_fraction = (
        float(
            df[
                "quality_fresh"
            ]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "true",
                    "1",
                ]
            )
            .mean()
        )
        if "quality_fresh"
        in df.columns
        else np.nan
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    return {
        "controller":
            controller,

        "samples":
            int(
                len(df)
            ),

        "elapsed_time_s":
            elapsed_time_s,

        "mean_quality":
            mean_quality,

        "min_quality":
            min_quality,

        "max_quality":
            max_quality,

        "std_quality":
            std_quality,

        "fraction_q_ge_065":
            fraction_ge_065,

        "fraction_q_065_070":
            fraction_065_070,

        "fraction_q_lt_065":
            fraction_lt_065,

        "mean_quality_deficit":
            mean_quality_deficit,

        "mean_altitude_m":
            mean_altitude,

        "std_altitude_m":
            std_altitude,

        "mean_speed_mps":
            mean_speed,

        "std_speed_mps":
            std_speed,

        "mean_reward":
            mean_reward,

        "cumulative_reward":
            cumulative_reward,

        "mean_wind_mps":
            mean_wind,

        "wind_burst_fraction":
            burst_fraction,

        "quality_fresh_fraction":
            fresh_fraction,

        "route_turnarounds":
            turnaround_count,

        "max_route_index":
            max_route_index,
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Summarize Fixed/PID/DDQN/PPO "
            "controller evaluation CSV files."
        )
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "Controller evaluation CSV files."
        ),
    )

    parser.add_argument(
        "--output",
        default=(
            "evaluation/results/"
            "controller_summary.csv"
        ),
    )

    args = parser.parse_args()

    rows = []

    for input_path in args.inputs:

        path = Path(
            input_path
        )

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        print(
            f"[SUMMARY] reading: "
            f"{path}"
        )

        rows.append(
            summarize_file(
                path
            )
        )

    summary = pd.DataFrame(
        rows
    )

    output_path = Path(
        args.output
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        output_path,
        index=False,
    )

    # --------------------------------------------------------
    # Terminal table
    # --------------------------------------------------------

    print()
    print(
        "========================================"
    )
    print(
        " CONTROLLER EVALUATION SUMMARY"
    )
    print(
        "========================================"
    )

    display_columns = [
        "controller",
        "mean_quality",
        "fraction_q_ge_065",
        "fraction_q_065_070",
        "mean_altitude_m",
        "mean_speed_mps",
        "mean_reward",
        "elapsed_time_s",
        "route_turnarounds",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    print()
    print(
        f"Saved: {output_path}"
    )


if __name__ == "__main__":
    main()
