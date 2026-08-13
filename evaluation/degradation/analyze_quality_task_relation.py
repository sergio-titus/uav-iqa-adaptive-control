#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# HELPERS
# ============================================================

def safe_corr(x, y):
    """
    Pearson correlation with NaN-safe filtering.
    """

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    mask = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    x = x[mask]
    y = y[mask]

    if (
        len(x) < 2
        or np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):
        return np.nan

    return float(
        np.corrcoef(
            x,
            y,
        )[0, 1]
    )


def load_lar_iqa(path):
    """
    Convert per-image LAR-IQA output into
    condition-level mean/std statistics.
    """

    df = pd.read_csv(
        path
    )

    df["severity"] = (
        pd.to_numeric(
            df["severity"],
            errors="coerce",
        )
    )

    df["lar_iqa_score"] = (
        pd.to_numeric(
            df["lar_iqa_score"],
            errors="coerce",
        )
    )

    grouped = (
        df
        .groupby(
            [
                "distortion",
                "severity",
            ],
            as_index=False,
        )
        .agg(
            mean_lar_iqa=(
                "lar_iqa_score",
                "mean",
            ),
            std_lar_iqa=(
                "lar_iqa_score",
                "std",
            ),
            n_lar_iqa=(
                "lar_iqa_score",
                "count",
            ),
        )
    )

    return grouped


def load_yolo(path):

    df = pd.read_csv(
        path
    )

    df["severity"] = pd.to_numeric(
        df["severity"],
        errors="coerce",
    )

    for col in [
        "precision",
        "recall",
        "map50",
        "map50_95",
    ]:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    return df


def load_cnn(path):

    df = pd.read_csv(
        path
    )

    df["severity"] = pd.to_numeric(
        df["severity"],
        errors="coerce",
    )

    for col in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

    return df


def clean_baseline(df, column):
    """
    Return clean-condition value for a metric.
    """

    clean = df[
        (
            df["distortion"]
            == "clean"
        )
        &
        (
            df["severity"]
            == 0
        )
    ]

    if clean.empty:
        return np.nan

    return float(
        clean.iloc[0][column]
    )


# ============================================================
# PLOTS
# ============================================================

def plot_metric_vs_severity(
    df,
    metric,
    output_dir,
):

    distortions = sorted(
        d
        for d in df[
            "distortion"
        ].dropna().unique()
        if d != "clean"
    )

    if not distortions:
        return

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for distortion in distortions:

        subset = (
            df[
                df["distortion"]
                == distortion
            ]
            .sort_values(
                "severity"
            )
        )

        if metric not in subset.columns:
            continue

        ax.plot(
            subset["severity"],
            subset[metric],
            marker="o",
            label=distortion,
        )

    ax.set_xlabel(
        "Degradation severity"
    )

    ax.set_ylabel(
        metric.replace(
            "_",
            " ",
        )
    )

    ax.set_title(
        f"{metric.replace('_', ' ').title()} vs degradation severity"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend(
        fontsize=8
    )

    fig.tight_layout()

    output_path = (
        output_dir
        / f"{metric}_vs_severity.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
    )

    plt.close(
        fig
    )


def plot_quality_vs_task(
    df,
    task_metric,
    output_dir,
):

    if (
        "mean_lar_iqa"
        not in df.columns
        or task_metric
        not in df.columns
    ):
        return

    subset = df[
        (
            df["distortion"]
            != "clean"
        )
    ].copy()

    subset = subset.dropna(
        subset=[
            "mean_lar_iqa",
            task_metric,
        ]
    )

    if subset.empty:
        return

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    distortions = sorted(
        subset[
            "distortion"
        ].unique()
    )

    for distortion in distortions:

        d = subset[
            subset["distortion"]
            == distortion
        ]

        ax.scatter(
            d["mean_lar_iqa"],
            d[task_metric],
            label=distortion,
            s=45,
        )

    correlation = safe_corr(
        subset["mean_lar_iqa"],
        subset[task_metric],
    )

    ax.set_xlabel(
        "Mean LAR-IQA score"
    )

    ax.set_ylabel(
        task_metric.replace(
            "_",
            " ",
        )
    )

    ax.set_title(
        (
            f"LAR-IQA vs "
            f"{task_metric.replace('_', ' ').title()}\n"
            f"Pearson r = {correlation:.3f}"
            if np.isfinite(
                correlation
            )
            else
            f"LAR-IQA vs "
            f"{task_metric.replace('_', ' ').title()}"
        )
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend(
        fontsize=8
    )

    fig.tight_layout()

    output_path = (
        output_dir
        / (
            f"lar_iqa_vs_"
            f"{task_metric}.png"
        )
    )

    fig.savefig(
        output_path,
        dpi=300,
    )

    plt.close(
        fig
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Combine LAR-IQA, YOLO and CNN "
            "degradation benchmark results."
        )
    )

    parser.add_argument(
        "--lar_csv",
        required=True,
    )

    parser.add_argument(
        "--yolo_csv",
        required=True,
    )

    parser.add_argument(
        "--cnn_csv",
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        required=True,
    )

    args = parser.parse_args()

    lar_path = Path(
        args.lar_csv
    )

    yolo_path = Path(
        args.yolo_csv
    )

    cnn_path = Path(
        args.cnn_csv
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        lar_path,
        yolo_path,
        cnn_path,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )

    # ========================================================
    # LOAD
    # ========================================================

    lar = load_lar_iqa(
        lar_path
    )

    yolo = load_yolo(
        yolo_path
    )

    cnn = load_cnn(
        cnn_path
    )

    # ========================================================
    # MERGE
    # ========================================================

    combined = lar.merge(
        yolo,
        on=[
            "distortion",
            "severity",
        ],
        how="outer",
    )

    combined = combined.merge(
        cnn,
        on=[
            "distortion",
            "severity",
        ],
        how="outer",
        suffixes=(
            "_yolo",
            "_cnn",
        ),
    )

    combined = combined.sort_values(
        [
            "distortion",
            "severity",
        ]
    )

    # ========================================================
    # CLEAN BASELINES
    # ========================================================

    clean_lar = clean_baseline(
        combined,
        "mean_lar_iqa",
    )

    baseline_metrics = {
        "mean_lar_iqa":
            clean_lar,
    }

    for metric in [
        "precision",
        "recall",
        "map50",
        "map50_95",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]:

        if metric in combined.columns:

            baseline_metrics[
                metric
            ] = clean_baseline(
                combined,
                metric,
            )

    # ========================================================
    # RELATIVE DEGRADATION
    # ========================================================

    for metric, baseline in (
        baseline_metrics.items()
    ):

        if (
            metric not in combined.columns
            or not np.isfinite(
                baseline
            )
        ):
            continue

        combined[
            f"{metric}_drop"
        ] = (
            baseline
            - combined[metric]
        )

        if abs(
            baseline
        ) > 1e-12:

            combined[
                f"{metric}_relative_drop"
            ] = (
                (
                    baseline
                    - combined[metric]
                )
                / baseline
            )

    # ========================================================
    # SAVE MASTER TABLE
    # ========================================================

    master_csv = (
        output_dir
        / "degradation_master_table.csv"
    )

    combined.to_csv(
        master_csv,
        index=False,
    )

    # ========================================================
    # CORRELATION TABLE
    # ========================================================

    task_metrics = [
        "precision",
        "recall",
        "map50",
        "map50_95",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
    ]

    correlation_rows = []

    all_nonclean = combined[
        combined["distortion"]
        != "clean"
    ]

    for metric in task_metrics:

        if metric not in combined.columns:
            continue

        correlation_rows.append(
            {
                "scope":
                    "all_distortions",

                "distortion":
                    "all",

                "task_metric":
                    metric,

                "pearson_r":
                    safe_corr(
                        all_nonclean[
                            "mean_lar_iqa"
                        ],
                        all_nonclean[
                            metric
                        ],
                    ),
            }
        )

        for distortion in sorted(
            all_nonclean[
                "distortion"
            ]
            .dropna()
            .unique()
        ):

            subset = all_nonclean[
                all_nonclean[
                    "distortion"
                ]
                == distortion
            ]

            correlation_rows.append(
                {
                    "scope":
                        "single_distortion",

                    "distortion":
                        distortion,

                    "task_metric":
                        metric,

                    "pearson_r":
                        safe_corr(
                            subset[
                                "mean_lar_iqa"
                            ],
                            subset[
                                metric
                            ],
                        ),
                }
            )

    correlation_df = pd.DataFrame(
        correlation_rows
    )

    correlation_csv = (
        output_dir
        / "quality_task_correlations.csv"
    )

    correlation_df.to_csv(
        correlation_csv,
        index=False,
    )

    # ========================================================
    # SUMMARY BY DISTORTION
    # ========================================================

    summary_columns = [
        col
        for col in [
            "mean_lar_iqa",
            "precision",
            "recall",
            "map50",
            "map50_95",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        ]
        if col in combined.columns
    ]

    nonclean = combined[
        combined[
            "distortion"
        ]
        != "clean"
    ]

    distortion_summary = (
        nonclean
        .groupby(
            "distortion"
        )[summary_columns]
        .mean(
            numeric_only=True
        )
        .reset_index()
    )

    distortion_summary.to_csv(
        output_dir
        / "distortion_summary.csv",
        index=False,
    )

    # ========================================================
    # PLOTS
    # ========================================================

    plot_metrics = [
        "mean_lar_iqa",
        "map50",
        "map50_95",
        "recall",
        "accuracy",
        "macro_f1",
    ]

    for metric in plot_metrics:

        if metric in combined.columns:

            plot_metric_vs_severity(
                combined,
                metric,
                output_dir,
            )

    for metric in [
        "map50",
        "map50_95",
        "recall",
        "accuracy",
        "macro_f1",
    ]:

        if metric in combined.columns:

            plot_quality_vs_task(
                combined,
                metric,
                output_dir,
            )

    # ========================================================
    # TERMINAL REPORT
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        " QUALITY-TASK ANALYSIS COMPLETE"
    )
    print(
        "========================================"
    )

    print(
        f"Master table : "
        f"{master_csv}"
    )

    print(
        f"Correlations : "
        f"{correlation_csv}"
    )

    print(
        f"Figures      : "
        f"{output_dir}"
    )

    print()

    print(
        "===== GLOBAL LAR-IQA CORRELATIONS ====="
    )

    global_corr = correlation_df[
        correlation_df[
            "scope"
        ]
        == "all_distortions"
    ]

    for _, row in (
        global_corr.iterrows()
    ):

        value = (
            row["pearson_r"]
        )

        if pd.isna(
            value
        ):

            text = "nan"

        else:

            text = (
                f"{value:.4f}"
            )

        print(
            f"{row['task_metric']:20s}: "
            f"{text}"
        )


if __name__ == "__main__":
    main()
