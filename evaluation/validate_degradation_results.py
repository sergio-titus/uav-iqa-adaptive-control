#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


FIT_FILE = Path(
    "evaluation/detection_benchmark_final/yolo_degradation_fit.csv"
)

METRICS_FILE = Path(
    "evaluation/detection_benchmark_final/"
    "yolo_detection_by_controller.csv"
)

CLEAN_FILE = Path(
    "evaluation/clean_baselines/yolo_clean_metrics.json"
)

OUTPUT_DIR = Path(
    "evaluation/detection_benchmark_final/validation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


DESCRIPTORS = [
    "blur_%",
    "lowres_%",
    "noise_%",
    "under_%",
    "over_%",
    "haze_%",
]


if not FIT_FILE.is_file():
    raise FileNotFoundError(FIT_FILE)

if not METRICS_FILE.is_file():
    raise FileNotFoundError(METRICS_FILE)


fit_df = pd.read_csv(FIT_FILE)
metrics_df = pd.read_csv(METRICS_FILE)

print("Fit rows:", len(fit_df))
print("Controllers:", sorted(fit_df["controller"].unique()))


# ------------------------------------------------------------
# 1. Target versus achieved descriptor statistics
# ------------------------------------------------------------
summary_rows = []

for controller, group in fit_df.groupby("controller"):
    row = {
        "controller": controller,
        "n_images": len(group),
        "mean_total_rmse": group["rmse"].mean(),
        "median_total_rmse": group["rmse"].median(),
    }

    for descriptor in DESCRIPTORS:
        target_col = f"target_{descriptor}"
        achieved_col = f"achieved_{descriptor}"

        if target_col not in group or achieved_col not in group:
            print(
                f"[WARNING] Missing columns for {descriptor}: "
                f"{target_col}, {achieved_col}"
            )
            continue

        error = group[achieved_col] - group[target_col]

        row[f"{descriptor}_target_mean"] = group[target_col].mean()
        row[f"{descriptor}_achieved_mean"] = group[achieved_col].mean()
        row[f"{descriptor}_bias"] = error.mean()
        row[f"{descriptor}_mae"] = error.abs().mean()
        row[f"{descriptor}_rmse"] = np.sqrt(
            np.mean(error.to_numpy() ** 2)
        )

    if "achieved_quality_%" in group:
        row["achieved_quality_mean"] = (
            group["achieved_quality_%"].mean()
        )
        row["achieved_quality_std"] = (
            group["achieved_quality_%"].std()
        )

    if "correct" in group:
        row["image_hit_rate"] = (
            group["correct"]
            .astype(float)
            .mean()
        )

    summary_rows.append(row)


summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "descriptor_fit_summary.csv",
    index=False,
)


# ------------------------------------------------------------
# 2. Compact descriptor error table
# ------------------------------------------------------------
error_rows = []

for controller, group in fit_df.groupby("controller"):
    for descriptor in DESCRIPTORS:
        target_col = f"target_{descriptor}"
        achieved_col = f"achieved_{descriptor}"

        if target_col not in group or achieved_col not in group:
            continue

        error = group[achieved_col] - group[target_col]

        error_rows.append({
            "controller": controller,
            "descriptor": descriptor,
            "target_mean": group[target_col].mean(),
            "achieved_mean": group[achieved_col].mean(),
            "bias": error.mean(),
            "mae": error.abs().mean(),
            "rmse": np.sqrt(
                np.mean(error.to_numpy() ** 2)
            ),
        })


error_df = pd.DataFrame(error_rows)

error_df.to_csv(
    OUTPUT_DIR / "descriptor_error_by_controller.csv",
    index=False,
)


# ------------------------------------------------------------
# 3. Merge achieved quality with YOLO metrics
# ------------------------------------------------------------
quality_summary = (
    fit_df.groupby("controller")
    .agg(
        achieved_quality_mean=(
            "achieved_quality_%",
            "mean",
        ),
        achieved_quality_std=(
            "achieved_quality_%",
            "std",
        ),
        degradation_fit_rmse=(
            "rmse",
            "mean",
        ),
    )
    .reset_index()
)

combined = metrics_df.merge(
    quality_summary,
    on="controller",
    how="left",
)


if CLEAN_FILE.is_file():
    clean = json.loads(CLEAN_FILE.read_text())

    clean_map50 = float(clean["mAP50"])
    clean_map5095 = float(clean["mAP50_95"])
    clean_precision = float(clean["precision"])
    clean_recall = float(clean["recall"])

    combined["mAP50_loss"] = (
        clean_map50 - combined["mAP50"]
    )
    combined["mAP50_retained_%"] = (
        combined["mAP50"] / clean_map50 * 100.0
    )

    combined["mAP50_95_loss"] = (
        clean_map5095 - combined["mAP50_95"]
    )
    combined["mAP50_95_retained_%"] = (
        combined["mAP50_95"]
        / clean_map5095
        * 100.0
    )

    combined["precision_loss"] = (
        clean_precision - combined["precision"]
    )
    combined["recall_loss"] = (
        clean_recall - combined["recall"]
    )


combined = combined.sort_values(
    "mAP50",
    ascending=False,
)

combined.to_csv(
    OUTPUT_DIR / "yolo_quality_detection_comparison.csv",
    index=False,
)


# ------------------------------------------------------------
# 4. Correlations
# ------------------------------------------------------------
correlation_columns = [
    "achieved_quality_mean",
    "mAP50",
    "mAP50_95",
    "precision",
    "recall",
    "degradation_fit_rmse",
]

available = [
    column
    for column in correlation_columns
    if column in combined.columns
]

correlations = combined[available].corr(
    method="spearman"
)

correlations.to_csv(
    OUTPUT_DIR / "spearman_correlations.csv"
)


# ------------------------------------------------------------
# 5. Print results
# ------------------------------------------------------------
print("\n================================================")
print("DESCRIPTOR FIT SUMMARY")
print("================================================")

columns_to_print = [
    "controller",
    "n_images",
    "mean_total_rmse",
    "achieved_quality_mean",
    "image_hit_rate",
]

columns_to_print = [
    column
    for column in columns_to_print
    if column in summary_df.columns
]

print(
    summary_df[columns_to_print]
    .sort_values("mean_total_rmse")
    .round(4)
    .to_string(index=False)
)


print("\n================================================")
print("YOLO QUALITY–DETECTION COMPARISON")
print("================================================")

print_columns = [
    "controller",
    "achieved_quality_mean",
    "mAP50",
    "mAP50_95",
    "precision",
    "recall",
    "mAP50_retained_%",
    "degradation_fit_rmse",
]

print_columns = [
    column
    for column in print_columns
    if column in combined.columns
]

print(
    combined[print_columns]
    .round(4)
    .to_string(index=False)
)


print("\n================================================")
print("DESCRIPTOR RMSE BY CONTROLLER")
print("================================================")

pivot = error_df.pivot(
    index="controller",
    columns="descriptor",
    values="rmse",
)

print(pivot.round(3).to_string())


print("\n================================================")
print("SPEARMAN CORRELATIONS")
print("================================================")

print(correlations.round(3).to_string())


print("\nSaved validation files in:")
print(OUTPUT_DIR.resolve())
