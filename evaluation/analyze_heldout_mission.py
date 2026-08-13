#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# LOAD
# ============================================================

def load_log(path):

    df = pd.read_csv(path)

    if df.empty:
        raise RuntimeError(
            f"Empty held-out mission log: {path}"
        )

    numeric_cols = [
        "time_s",
        "step",
        "quality",
        "quality_error",
        "quality_age_s",
        "reward",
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

    for col in numeric_cols:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    return df


# ============================================================
# SUMMARY
# ============================================================

def summarize(
    name,
    df,
):

    q = df[
        "quality"
    ].dropna()

    altitude = df[
        "altitude_m"
    ].dropna()

    speed = df[
        "ground_speed_mps"
    ].dropna()

    reward = df[
        "reward"
    ].dropna()

    elapsed_time = float(
        df["time_s"].max()
    )

    fraction_ge_065 = float(
        (
            q >= 0.65
        ).mean()
    )

    fraction_065_070 = float(
        (
            (q >= 0.65)
            &
            (q <= 0.70)
        ).mean()
    )

    fraction_lt_065 = float(
        (
            q < 0.65
        ).mean()
    )

    quality_deficit = np.maximum(
        0.65
        - q.to_numpy(),
        0.0,
    )

    return {
        "controller":
            name,

        "mission_time_s":
            elapsed_time,

        "samples":
            int(
                len(df)
            ),

        "mean_quality":
            float(
                q.mean()
            ),

        "min_quality":
            float(
                q.min()
            ),

        "max_quality":
            float(
                q.max()
            ),

        "std_quality":
            float(
                q.std(
                    ddof=0
                )
            ),

        "fraction_q_ge_065":
            fraction_ge_065,

        "fraction_q_065_070":
            fraction_065_070,

        "fraction_q_lt_065":
            fraction_lt_065,

        "mean_quality_deficit":
            float(
                quality_deficit.mean()
            ),

        "mean_altitude_m":
            float(
                altitude.mean()
            ),

        "max_altitude_m":
            float(
                altitude.max()
            ),

        "min_altitude_m":
            float(
                altitude.min()
            ),

        "mean_speed_mps":
            float(
                speed.mean()
            ),

        "max_speed_mps":
            float(
                speed.max()
            ),

        "min_speed_mps":
            float(
                speed.min()
            ),

        "mean_reward":
            float(
                reward.mean()
            )
            if len(reward)
            else np.nan,

        "cumulative_reward":
            float(
                reward.sum()
            )
            if len(reward)
            else np.nan,

        "final_route_index":
            int(
                df[
                    "route_index"
                ].dropna().iloc[-1]
            )
            if (
                "route_index"
                in df.columns
                and
                df[
                    "route_index"
                ].notna().any()
            )
            else -1,
    }


# ============================================================
# TIME-SERIES PLOTS
# ============================================================

def plot_quality(
    datasets,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name, df in datasets.items():

        ax.plot(
            df["time_s"],
            df["quality"],
            label=name,
        )

    ax.axhline(
        0.65,
        linestyle="--",
        linewidth=1.2,
        label="Q = 0.65",
    )

    ax.axhline(
        0.70,
        linestyle=":",
        linewidth=1.2,
        label="Q = 0.70",
    )

    ax.set_xlabel(
        "Mission time (s)"
    )

    ax.set_ylabel(
        "LAR-IQA score"
    )

    ax.set_title(
        "Held-out Mission: Image Quality Over Time"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "01_quality_vs_time.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "01_quality_vs_time.pdf",
    )

    plt.close(fig)


def plot_altitude(
    datasets,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name, df in datasets.items():

        ax.plot(
            df["time_s"],
            df["altitude_m"],
            label=name,
        )

    ax.set_xlabel(
        "Mission time (s)"
    )

    ax.set_ylabel(
        "Altitude (m)"
    )

    ax.set_title(
        "Held-out Mission: Altitude Over Time"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "02_altitude_vs_time.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "02_altitude_vs_time.pdf",
    )

    plt.close(fig)


def plot_speed(
    datasets,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name, df in datasets.items():

        ax.plot(
            df["time_s"],
            df["ground_speed_mps"],
            label=name,
        )

    ax.set_xlabel(
        "Mission time (s)"
    )

    ax.set_ylabel(
        "Ground speed (m/s)"
    )

    ax.set_title(
        "Held-out Mission: Ground Speed Over Time"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "03_speed_vs_time.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "03_speed_vs_time.pdf",
    )

    plt.close(fig)


def plot_route_progress(
    datasets,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name, df in datasets.items():

        ax.step(
            df["time_s"],
            df["route_index"],
            where="post",
            label=name,
        )

    ax.set_xlabel(
        "Mission time (s)"
    )

    ax.set_ylabel(
        "QGC route waypoint index"
    )

    ax.set_title(
        "Held-out Mission: Route Progress"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "04_route_progress_vs_time.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "04_route_progress_vs_time.pdf",
    )

    plt.close(fig)


# ============================================================
# SUMMARY BAR CHARTS
# ============================================================

def bar_plot(
    summary,
    column,
    ylabel,
    title,
    filename,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.bar(
        summary["controller"],
        summary[column],
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_title(
        title
    )

    ax.grid(
        True,
        axis="y",
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{filename}.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / f"{filename}.pdf",
    )

    plt.close(fig)


# ============================================================
# QUALITY-EFFICIENCY SCATTER
# ============================================================

def plot_quality_time_tradeoff(
    summary,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for _, row in summary.iterrows():

        ax.scatter(
            row[
                "mission_time_s"
            ],
            row[
                "mean_quality"
            ],
            s=110,
        )

        ax.annotate(
            row["controller"],
            (
                row[
                    "mission_time_s"
                ],
                row[
                    "mean_quality"
                ],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.axhline(
        0.65,
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(
        "Mission completion time (s)"
    )

    ax.set_ylabel(
        "Mean LAR-IQA score"
    )

    ax.set_title(
        "Held-out Mission Quality-Time Trade-off"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "09_quality_time_tradeoff.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "09_quality_time_tradeoff.pdf",
    )

    plt.close(fig)


def plot_quality_speed_tradeoff(
    summary,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for _, row in summary.iterrows():

        ax.scatter(
            row[
                "mean_speed_mps"
            ],
            row[
                "mean_quality"
            ],
            s=110,
        )

        ax.annotate(
            row["controller"],
            (
                row[
                    "mean_speed_mps"
                ],
                row[
                    "mean_quality"
                ],
            ),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.axhline(
        0.65,
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(
        "Mean ground speed (m/s)"
    )

    ax.set_ylabel(
        "Mean LAR-IQA score"
    )

    ax.set_title(
        "Held-out Mission Quality-Speed Trade-off"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "10_quality_speed_tradeoff.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "10_quality_speed_tradeoff.pdf",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Analyze held-out QGC mission results "
            "for Fixed, PID, DDQN and PPO."
        )
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "Held-out mission CSV files."
        ),
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "evaluation/figures/"
            "heldout_mission"
        ),
    )

    args = parser.parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    datasets = {}

    summaries = []

    for input_path in args.inputs:

        path = Path(
            input_path
        )

        if not path.exists():

            raise FileNotFoundError(
                path
            )

        df = load_log(
            path
        )

        if (
            "controller"
            in df.columns
        ):

            name = str(
                df[
                    "controller"
                ].iloc[0]
            )

            name = name.replace(
                "heldout_",
                "",
            )

        else:

            name = path.stem

        name = name.upper()

        datasets[
            name
        ] = df

        summaries.append(
            summarize(
                name,
                df,
            )
        )

        print(
            f"[MISSION ANALYSIS] "
            f"{name}: {len(df)} samples"
        )

    summary = pd.DataFrame(
        summaries
    )

    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary_path = (
        output_dir
        / "heldout_mission_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # ========================================================
    # TRAJECTORIES
    # ========================================================

    plot_quality(
        datasets,
        output_dir,
    )

    plot_altitude(
        datasets,
        output_dir,
    )

    plot_speed(
        datasets,
        output_dir,
    )

    plot_route_progress(
        datasets,
        output_dir,
    )

    # ========================================================
    # BAR CHARTS
    # ========================================================

    bar_plot(
        summary,
        "mission_time_s",
        "Mission completion time (s)",
        "Mission Completion Time",
        "05_mission_time",
        output_dir,
    )

    bar_plot(
        summary,
        "mean_quality",
        "Mean LAR-IQA score",
        "Mean Image Quality",
        "06_mean_quality",
        output_dir,
    )

    bar_plot(
        summary,
        "fraction_q_ge_065",
        "Fraction",
        "Fraction of Mission with Q ≥ 0.65",
        "07_fraction_ge_065",
        output_dir,
    )

    bar_plot(
        summary,
        "mean_speed_mps",
        "Mean ground speed (m/s)",
        "Mean Ground Speed",
        "08_mean_speed",
        output_dir,
    )

    # ========================================================
    # TRADE-OFFS
    # ========================================================

    plot_quality_time_tradeoff(
        summary,
        output_dir,
    )

    plot_quality_speed_tradeoff(
        summary,
        output_dir,
    )

    # ========================================================
    # TERMINAL TABLE
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        " HELD-OUT MISSION COMPARISON"
    )
    print(
        "========================================"
    )

    columns = [
        "controller",
        "mission_time_s",
        "mean_quality",
        "min_quality",
        "fraction_q_ge_065",
        "fraction_q_065_070",
        "mean_altitude_m",
        "mean_speed_mps",
        "mean_reward",
    ]

    print(
        summary[
            columns
        ].to_string(
            index=False,
            float_format=lambda x: (
                f"{x:.4f}"
            ),
        )
    )

    print()
    print(
        f"Summary : {summary_path}"
    )
    print(
        f"Figures : {output_dir}"
    )


if __name__ == "__main__":
    main()
