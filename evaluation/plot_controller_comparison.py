#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_eval(path):
    df = pd.read_csv(path)

    numeric_cols = [
        "time_s",
        "step",
        "episode",
        "quality",
        "quality_error",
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


def controller_name(df, fallback):
    if (
        "controller" in df.columns
        and len(df) > 0
    ):
        return str(
            df["controller"].iloc[0]
        )

    return fallback


def save_quality_trajectory(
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
        "Time (s)"
    )

    ax.set_ylabel(
        "LAR-IQA score"
    )

    ax.set_title(
        "Image Quality During Controller Evaluation"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "01_quality_trajectory.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "01_quality_trajectory.pdf",
    )

    plt.close(fig)


def save_altitude_trajectory(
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
        "Time (s)"
    )

    ax.set_ylabel(
        "Altitude (m)"
    )

    ax.set_title(
        "UAV Altitude During Controller Evaluation"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "02_altitude_trajectory.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "02_altitude_trajectory.pdf",
    )

    plt.close(fig)


def save_speed_trajectory(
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
        "Time (s)"
    )

    ax.set_ylabel(
        "Ground speed (m/s)"
    )

    ax.set_title(
        "UAV Ground Speed During Controller Evaluation"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "03_speed_trajectory.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "03_speed_trajectory.pdf",
    )

    plt.close(fig)


def save_reward_trajectory(
    datasets,
    output_dir,
):
    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for name, df in datasets.items():
        ax.plot(
            df["time_s"],
            df["reward"],
            label=name,
        )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Reward"
    )

    ax.set_title(
        "Common Evaluation Reward"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "04_reward_trajectory.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "04_reward_trajectory.pdf",
    )

    plt.close(fig)


def build_summary(datasets):
    rows = []

    for name, df in datasets.items():
        q = df["quality"].dropna()

        altitude = (
            df["altitude_m"]
            .dropna()
        )

        speed = (
            df["ground_speed_mps"]
            .dropna()
        )

        reward = (
            df["reward"]
            .dropna()
        )

        rows.append(
            {
                "controller":
                    name,

                "mean_quality":
                    float(
                        q.mean()
                    ),

                "fraction_ge_065":
                    float(
                        (
                            q >= 0.65
                        ).mean()
                    ),

                "fraction_065_070":
                    float(
                        (
                            (q >= 0.65)
                            &
                            (q <= 0.70)
                        ).mean()
                    ),

                "mean_altitude":
                    float(
                        altitude.mean()
                    ),

                "mean_speed":
                    float(
                        speed.mean()
                    ),

                "mean_reward":
                    float(
                        reward.mean()
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def save_bar_chart(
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


def save_quality_efficiency_scatter(
    summary,
    output_dir,
):
    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for _, row in (
        summary.iterrows()
    ):

        ax.scatter(
            row["mean_speed"],
            row["mean_quality"],
            s=100,
        )

        ax.annotate(
            row["controller"],
            (
                row["mean_speed"],
                row["mean_quality"],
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
        "Quality-Speed Trade-off"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "11_quality_speed_tradeoff.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "11_quality_speed_tradeoff.pdf",
    )

    plt.close(fig)


def save_quality_altitude_scatter(
    summary,
    output_dir,
):
    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    for _, row in (
        summary.iterrows()
    ):

        ax.scatter(
            row["mean_altitude"],
            row["mean_quality"],
            s=100,
        )

        ax.annotate(
            row["controller"],
            (
                row["mean_altitude"],
                row["mean_quality"],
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
        "Mean altitude (m)"
    )

    ax.set_ylabel(
        "Mean LAR-IQA score"
    )

    ax.set_title(
        "Quality-Altitude Trade-off"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "12_quality_altitude_tradeoff.png",
        dpi=300,
    )

    fig.savefig(
        output_dir
        / "12_quality_altitude_tradeoff.pdf",
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Plot common Fixed/PID/DDQN/PPO "
            "controller evaluation results."
        )
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "Evaluation CSV files."
        ),
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "evaluation/figures/"
            "controller_comparison"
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

    for input_path in args.inputs:

        path = Path(
            input_path
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        df = load_eval(
            path
        )

        name = controller_name(
            df,
            path.stem,
        )

        datasets[
            name
        ] = df

        print(
            f"[PLOT] loaded "
            f"{name}: {len(df)} rows"
        )

    if not datasets:
        raise RuntimeError(
            "No evaluation datasets loaded."
        )

    # --------------------------------------------------------
    # Trajectories
    # --------------------------------------------------------

    save_quality_trajectory(
        datasets,
        output_dir,
    )

    save_altitude_trajectory(
        datasets,
        output_dir,
    )

    save_speed_trajectory(
        datasets,
        output_dir,
    )

    save_reward_trajectory(
        datasets,
        output_dir,
    )

    # --------------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------------

    summary = build_summary(
        datasets
    )

    summary.to_csv(
        output_dir
        / "controller_plot_summary.csv",
        index=False,
    )

    save_bar_chart(
        summary,
        "mean_quality",
        "Mean LAR-IQA score",
        "Mean Image Quality",
        "05_mean_quality",
        output_dir,
    )

    save_bar_chart(
        summary,
        "fraction_ge_065",
        "Fraction",
        "Fraction of Samples with Q ≥ 0.65",
        "06_fraction_ge_065",
        output_dir,
    )

    save_bar_chart(
        summary,
        "fraction_065_070",
        "Fraction",
        "Fraction of Samples in Q = 0.65–0.70",
        "07_fraction_065_070",
        output_dir,
    )

    save_bar_chart(
        summary,
        "mean_altitude",
        "Altitude (m)",
        "Mean UAV Altitude",
        "08_mean_altitude",
        output_dir,
    )

    save_bar_chart(
        summary,
        "mean_speed",
        "Ground speed (m/s)",
        "Mean UAV Ground Speed",
        "09_mean_speed",
        output_dir,
    )

    save_bar_chart(
        summary,
        "mean_reward",
        "Mean reward",
        "Mean Common Evaluation Reward",
        "10_mean_reward",
        output_dir,
    )

    # --------------------------------------------------------
    # Trade-off plots
    # --------------------------------------------------------

    save_quality_efficiency_scatter(
        summary,
        output_dir,
    )

    save_quality_altitude_scatter(
        summary,
        output_dir,
    )

    print()
    print(
        "========================================"
    )
    print(
        " CONTROLLER PLOTS COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Figures: {output_dir}"
    )


if __name__ == "__main__":
    main()
