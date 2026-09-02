#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    spearmanr,
    pearsonr,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

CNN_CSV = (
    ROOT
    / "evaluation/downstream_final/results/cnn"
    / "cnn_condition_metrics.csv"
)

YOLO_CSV = (
    ROOT
    / "evaluation/downstream_final/results/yolo"
    / "yolo_condition_metrics.csv"
)

CONTROLLER_ROOT = (
    ROOT
    / "evaluation/results/final_25m"
)

OUT = (
    ROOT
    / "evaluation/downstream_final/analysis"
)

FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DOWNSTREAM RESULTS
# ============================================================

cnn = pd.read_csv(CNN_CSV)
yolo = pd.read_csv(YOLO_CSV)

print("=" * 78)
print(" FINAL DOWNSTREAM / CONTROLLER ANALYSIS")
print("=" * 78)

print(f"CNN conditions : {len(cnn)}")
print(f"YOLO conditions: {len(yolo)}")

if len(cnn) != 41:
    raise RuntimeError(
        f"Expected 41 CNN conditions, found {len(cnn)}"
    )

if len(yolo) != 41:
    raise RuntimeError(
        f"Expected 41 YOLO conditions, found {len(yolo)}"
    )


# ============================================================
# CLEAN REFERENCES
# ============================================================

cnn_clean = cnn[
    (cnn["distortion"] == "clean")
    & (cnn["severity"] == 0)
].iloc[0]

yolo_clean = yolo[
    (yolo["distortion"] == "clean")
    & (yolo["severity"] == 0)
].iloc[0]

CNN_Q0 = float(cnn_clean["glotar_mean_q"])
CNN_F10 = float(cnn_clean["macro_f1"])

YOLO_Q0 = float(yolo_clean["glotar_mean_q"])
YOLO_MAP0 = float(yolo_clean["map50_95"])


# ============================================================
# NORMALIZED RETENTION
# ============================================================

cnn["q_retention"] = (
    cnn["glotar_mean_q"] / CNN_Q0
)

cnn["task_retention"] = (
    cnn["macro_f1"] / CNN_F10
)

yolo["q_retention"] = (
    yolo["glotar_mean_q"] / YOLO_Q0
)

yolo["task_retention"] = (
    yolo["map50_95"] / YOLO_MAP0
)


# ============================================================
# CORRELATIONS
# ============================================================

def corr(x, y):
    sr, sp = spearmanr(x, y)
    pr, pp = pearsonr(x, y)

    return {
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "pearson_r": float(pr),
        "pearson_p": float(pp),
    }


correlation_rows = []

# All 41 conditions, including clean
for name, df, task_col in [
    ("CNN", cnn, "macro_f1"),
    ("YOLO", yolo, "map50_95"),
]:

    c = corr(
        df["glotar_mean_q"],
        df[task_col],
    )

    correlation_rows.append({
        "task": name,
        "analysis": "absolute_Q_all_conditions",
        **c,
    })

    c = corr(
        df["q_retention"],
        df["task_retention"],
    )

    correlation_rows.append({
        "task": name,
        "analysis": "normalized_retention_all_conditions",
        **c,
    })


correlations = pd.DataFrame(correlation_rows)

correlations.to_csv(
    TAB / "glotar_downstream_correlations.csv",
    index=False,
)


# ============================================================
# PER-DISTORTION CORRELATIONS
# ============================================================

per_distortion_rows = []

for task_name, df, task_col in [
    ("CNN", cnn, "macro_f1"),
    ("YOLO", yolo, "map50_95"),
]:

    for distortion in sorted(
        set(df["distortion"]) - {"clean"}
    ):

        d = df[
            df["distortion"] == distortion
        ].sort_values("severity")

        if len(d) != 5:
            continue

        c = corr(
            d["glotar_mean_q"],
            d[task_col],
        )

        per_distortion_rows.append({
            "task": task_name,
            "distortion": distortion,
            **c,
        })


per_distortion = pd.DataFrame(
    per_distortion_rows
)

per_distortion.to_csv(
    TAB / "per_distortion_correlations.csv",
    index=False,
)


# ============================================================
# MERGED CONDITION TABLE
# ============================================================

merged = cnn[
    [
        "distortion",
        "severity",
        "glotar_mean_q",
        "q_retention",
        "accuracy",
        "macro_f1",
        "task_retention",
    ]
].rename(
    columns={
        "glotar_mean_q": "cnn_glotar_q",
        "q_retention": "cnn_q_retention",
        "task_retention": "cnn_f1_retention",
    }
)

yolo_part = yolo[
    [
        "distortion",
        "severity",
        "glotar_mean_q",
        "q_retention",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "task_retention",
    ]
].rename(
    columns={
        "glotar_mean_q": "yolo_glotar_q",
        "q_retention": "yolo_q_retention",
        "task_retention": "yolo_map_retention",
    }
)

merged = merged.merge(
    yolo_part,
    on=["distortion", "severity"],
    how="inner",
)

merged.to_csv(
    TAB / "combined_downstream_conditions.csv",
    index=False,
)


# ============================================================
# CONTROLLER DATA
# ============================================================

controller_files = {
    "Fixed": "fixed.csv",
    "PID": "pid.csv",
    "DDQN seed 0": "ddqn_seed0.csv",
    "DDQN seed 1": "ddqn_seed1.csv",
    "DDQN seed 2": "ddqn_seed2.csv",
    "PPO seed 0": "ppo_seed0.csv",
    "PPO seed 1": "ppo_seed1.csv",
    "PPO seed 2": "ppo_seed2.csv",
}


def find_quality_column(df):

    candidates = [
        "quality",
        "q",
        "quality_score",
        "glotar_q",
        "iqa_score",
    ]

    for c in candidates:
        if c in df.columns:
            return c

    # Last-resort controlled discovery.
    possible = [
        c for c in df.columns
        if (
            "quality" in c.lower()
            or "glotar" in c.lower()
        )
        and "fresh" not in c.lower()
        and "target" not in c.lower()
    ]

    if len(possible) == 1:
        return possible[0]

    raise RuntimeError(
        "Cannot uniquely determine quality column.\n"
        f"Columns: {list(df.columns)}"
    )


controller_rows = []

for controller, filename in controller_files.items():

    path = CONTROLLER_ROOT / filename

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    q_col = find_quality_column(df)

    q = pd.to_numeric(
        df[q_col],
        errors="coerce",
    ).dropna()

    if len(q) == 0:
        raise RuntimeError(
            f"No valid quality values in {path}"
        )

    controller_rows.append({
        "controller": controller,
        "n": len(q),
        "quality_column": q_col,
        "mean_q": q.mean(),
        "median_q": q.median(),
        "std_q": q.std(ddof=1),
        "q10": q.quantile(0.10),
        "q25": q.quantile(0.25),
        "q75": q.quantile(0.75),
        "q90": q.quantile(0.90),
        "fraction_ge_045": (q >= 0.45).mean(),
    })


controllers = pd.DataFrame(
    controller_rows
)


# ============================================================
# CROSS-SEED RL SUMMARY
# ============================================================

summary_rows = []

# Fixed and PID remain individual baselines
for name in ["Fixed", "PID"]:

    d = controllers[
        controllers["controller"] == name
    ].iloc[0]

    summary_rows.append({
        "controller": name,
        "mean_q": d["mean_q"],
        "between_seed_std_q": np.nan,
        "mean_fraction_ge_045":
            d["fraction_ge_045"],
        "between_seed_std_fraction":
            np.nan,
    })


for family in ["DDQN", "PPO"]:

    d = controllers[
        controllers["controller"].str.startswith(
            family
        )
    ]

    summary_rows.append({
        "controller": family,
        "mean_q":
            d["mean_q"].mean(),
        "between_seed_std_q":
            d["mean_q"].std(ddof=1),
        "mean_fraction_ge_045":
            d["fraction_ge_045"].mean(),
        "between_seed_std_fraction":
            d["fraction_ge_045"].std(ddof=1),
    })


controller_summary = pd.DataFrame(
    summary_rows
)

controllers.to_csv(
    TAB / "controller_quality_by_run.csv",
    index=False,
)

controller_summary.to_csv(
    TAB / "controller_quality_summary.csv",
    index=False,
)


# ============================================================
# FIGURE 1 — CNN
# ============================================================

plt.figure(figsize=(7.0, 5.2))

for distortion in sorted(
    cnn["distortion"].unique()
):

    d = cnn[
        cnn["distortion"] == distortion
    ]

    if distortion == "clean":
        plt.scatter(
            d["glotar_mean_q"],
            d["macro_f1"],
            s=90,
            marker="*",
            label="Clean",
        )
    else:
        plt.plot(
            d["glotar_mean_q"],
            d["macro_f1"],
            marker="o",
            label=distortion,
        )

plt.xlabel("GloTAR quality score")
plt.ylabel("CNN Macro-F1")
plt.grid(alpha=0.25)
plt.legend(
    fontsize=7,
    ncol=2,
)
plt.tight_layout()

plt.savefig(
    FIG / "glotar_vs_cnn_macro_f1.png",
    dpi=300,
)

plt.savefig(
    FIG / "glotar_vs_cnn_macro_f1.pdf",
)

plt.close()


# ============================================================
# FIGURE 2 — YOLO
# ============================================================

plt.figure(figsize=(7.0, 5.2))

for distortion in sorted(
    yolo["distortion"].unique()
):

    d = yolo[
        yolo["distortion"] == distortion
    ]

    if distortion == "clean":
        plt.scatter(
            d["glotar_mean_q"],
            d["map50_95"],
            s=90,
            marker="*",
            label="Clean",
        )
    else:
        plt.plot(
            d["glotar_mean_q"],
            d["map50_95"],
            marker="o",
            label=distortion,
        )

plt.xlabel("GloTAR quality score")
plt.ylabel("YOLO mAP@50:95")
plt.grid(alpha=0.25)
plt.legend(
    fontsize=7,
    ncol=2,
)
plt.tight_layout()

plt.savefig(
    FIG / "glotar_vs_yolo_map5095.png",
    dpi=300,
)

plt.savefig(
    FIG / "glotar_vs_yolo_map5095.pdf",
)

plt.close()


# ============================================================
# FIGURE 3 — DOMAIN-NORMALIZED RELATIONSHIP
# ============================================================

plt.figure(figsize=(7.0, 5.2))

plt.scatter(
    cnn["q_retention"],
    cnn["task_retention"],
    label="CNN",
    alpha=0.8,
)

plt.scatter(
    yolo["q_retention"],
    yolo["task_retention"],
    label="YOLO",
    alpha=0.8,
)

plt.axhline(
    1.0,
    linestyle="--",
    linewidth=1,
)

plt.axvline(
    1.0,
    linestyle="--",
    linewidth=1,
)

plt.xlabel(
    "Normalized GloTAR quality "
    "(Q / clean Q)"
)

plt.ylabel(
    "Normalized downstream performance "
    "(metric / clean metric)"
)

plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIG / "normalized_quality_vs_task_retention.png",
    dpi=300,
)

plt.savefig(
    FIG / "normalized_quality_vs_task_retention.pdf",
)

plt.close()


# ============================================================
# FIGURE 4 — CONTROLLER QUALITY DISTRIBUTIONS
# ============================================================

controller_data = []
controller_labels = []

for controller, filename in controller_files.items():

    df = pd.read_csv(
        CONTROLLER_ROOT / filename
    )

    q_col = find_quality_column(df)

    q = pd.to_numeric(
        df[q_col],
        errors="coerce",
    ).dropna()

    controller_data.append(
        q.to_numpy()
    )

    controller_labels.append(
        controller.replace(" seed ", "\nS")
    )


plt.figure(figsize=(9.0, 5.2))

plt.boxplot(
    controller_data,
    labels=controller_labels,
    showfliers=False,
)

plt.axhline(
    0.45,
    linestyle="--",
    linewidth=1.2,
    label="Controller target Q=0.45",
)

plt.ylabel("GloTAR quality score")
plt.xlabel("Controller")
plt.grid(
    axis="y",
    alpha=0.25,
)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIG / "controller_glotar_distributions.png",
    dpi=300,
)

plt.savefig(
    FIG / "controller_glotar_distributions.pdf",
)

plt.close()


# ============================================================
# TEXT / JSON SUMMARY
# ============================================================

summary = {
    "cnn_clean": {
        "glotar_q": CNN_Q0,
        "macro_f1": CNN_F10,
    },

    "yolo_clean": {
        "glotar_q": YOLO_Q0,
        "map50_95": YOLO_MAP0,
    },

    "correlations":
        correlations.to_dict(
            orient="records"
        ),

    "controller_summary":
        controller_summary.to_dict(
            orient="records"
        ),
}

with (
    TAB / "analysis_summary.json"
).open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print()
print("=" * 78)
print(" CLEAN REFERENCES")
print("=" * 78)

print(
    f"CNN : Q={CNN_Q0:.4f} | "
    f"Macro-F1={CNN_F10:.4f}"
)

print(
    f"YOLO: Q={YOLO_Q0:.4f} | "
    f"mAP50:95={YOLO_MAP0:.4f}"
)


print()
print("=" * 78)
print(" GLOTAR -> DOWNSTREAM CORRELATION")
print("=" * 78)

print(
    correlations[
        [
            "task",
            "analysis",
            "spearman_rho",
            "pearson_r",
            "spearman_p",
            "pearson_p",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}",
    )
)


print()
print("=" * 78)
print(" CONTROLLER QUALITY BY RUN")
print("=" * 78)

print(
    controllers[
        [
            "controller",
            "mean_q",
            "std_q",
            "fraction_ge_045",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 78)
print(" CONTROLLER SUMMARY")
print("=" * 78)

print(
    controller_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


print()
print("=" * 78)
print(" OUTPUT")
print("=" * 78)

print("Tables :", TAB)
print("Figures:", FIG)

print()
print("ANALYSIS COMPLETE")
print("=" * 78)
