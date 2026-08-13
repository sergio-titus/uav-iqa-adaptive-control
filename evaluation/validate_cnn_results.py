#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, pointbiserialr

FIT_FILE = Path(
    "evaluation/detection_benchmark_final/cnn_degradation_fit.csv"
)
SUMMARY_FILE = Path(
    "evaluation/detection_benchmark_final/"
    "cnn_classification_by_controller.csv"
)
CLEAN_FILE = Path(
    "evaluation/clean_baselines/cnn_clean_metrics.json"
)
OUTPUT_DIR = Path(
    "evaluation/detection_benchmark_final/validation/cnn"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fit = pd.read_csv(FIT_FILE)
summary = pd.read_csv(SUMMARY_FILE)

fit["correct"] = (
    fit["correct"]
    .astype(str)
    .str.lower()
    .map({"true": 1, "false": 0, "1": 1, "0": 0})
)

if fit["correct"].isna().any():
    raise ValueError("Invalid values found in the correct column.")

controller_quality = (
    fit.groupby("controller")
    .agg(
        n_images=("image", "count"),
        achieved_quality_mean=("achieved_quality_%", "mean"),
        achieved_quality_std=("achieved_quality_%", "std"),
        achieved_quality_median=("achieved_quality_%", "median"),
        fit_rmse_mean=("rmse", "mean"),
        fit_rmse_std=("rmse", "std"),
        image_accuracy=("correct", "mean"),
    )
    .reset_index()
)

comparison = summary.merge(
    controller_quality,
    on="controller",
    how="left",
)

if CLEAN_FILE.is_file():
    clean = json.loads(CLEAN_FILE.read_text())
    clean_accuracy = float(clean["accuracy"])
    clean_macro_f1 = float(clean["macro_f1"])

    comparison["accuracy_loss"] = (
        clean_accuracy - comparison["accuracy"]
    )
    comparison["accuracy_retained_%"] = (
        comparison["accuracy"] / clean_accuracy * 100.0
    )
    comparison["macro_f1_loss"] = (
        clean_macro_f1 - comparison["macro_f1"]
    )
    comparison["macro_f1_retained_%"] = (
        comparison["macro_f1"] / clean_macro_f1 * 100.0
    )

comparison.to_csv(
    OUTPUT_DIR / "cnn_quality_classification_comparison.csv",
    index=False,
)

controller_corr_rows = []

for metric in ["accuracy", "macro_f1"]:
    pearson_r, pearson_p = pearsonr(
        comparison["achieved_quality_mean"],
        comparison[metric],
    )
    spearman_r, spearman_p = spearmanr(
        comparison["achieved_quality_mean"],
        comparison[metric],
    )

    controller_corr_rows.append({
        "level": "controller",
        "x": "achieved_quality_mean",
        "y": metric,
        "n": len(comparison),
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p,
    })

image_pearson_r, image_pearson_p = pointbiserialr(
    fit["correct"],
    fit["achieved_quality_%"],
)

image_spearman_r, image_spearman_p = spearmanr(
    fit["achieved_quality_%"],
    fit["correct"],
)

controller_corr_rows.append({
    "level": "image",
    "x": "achieved_quality_%",
    "y": "correct",
    "n": len(fit),
    "pearson_r": image_pearson_r,
    "pearson_p": image_pearson_p,
    "spearman_r": image_spearman_r,
    "spearman_p": image_spearman_p,
})

correlations = pd.DataFrame(controller_corr_rows)
correlations.to_csv(
    OUTPUT_DIR / "cnn_correlations.csv",
    index=False,
)

bins = [0, 60, 65, 70, 75, 80, 85, 90, 95, 101]
labels = [
    "<60",
    "60–65",
    "65–70",
    "70–75",
    "75–80",
    "80–85",
    "85–90",
    "90–95",
    "95–100",
]

fit["quality_bin"] = pd.cut(
    fit["achieved_quality_%"],
    bins=bins,
    labels=labels,
    right=False,
)

quality_bins = (
    fit.groupby("quality_bin", observed=True)
    .agg(
        n_images=("image", "count"),
        mean_quality=("achieved_quality_%", "mean"),
        accuracy=("correct", "mean"),
        mean_fit_rmse=("rmse", "mean"),
    )
    .reset_index()
)

quality_bins.to_csv(
    OUTPUT_DIR / "cnn_accuracy_by_quality_bin.csv",
    index=False,
)

print("\nCNN QUALITY–CLASSIFICATION COMPARISON")
print(
    comparison[
        [
            "controller",
            "achieved_quality_mean",
            "accuracy",
            "macro_f1",
            "accuracy_retained_%",
            "macro_f1_retained_%",
            "fit_rmse_mean",
        ]
    ]
    .sort_values("accuracy", ascending=False)
    .round(4)
    .to_string(index=False)
)

print("\nCORRELATIONS")
print(correlations.round(5).to_string(index=False))

print("\nACCURACY BY QUALITY BIN")
print(quality_bins.round(4).to_string(index=False))

print("\nSaved to:")
print(OUTPUT_DIR.resolve())
