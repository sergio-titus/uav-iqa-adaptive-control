#!/usr/bin/env python3

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT = Path.cwd()
sys.path.insert(0, str(PROJECT))

from rl.reward import compute_reward

ROOT = PROJECT / "evaluation/results/final_25m"
OUT = ROOT / "reward_sensitivity"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "Fixed": ["fixed.csv"],
    "PID": ["pid.csv"],
    "DDQN": [
        "ddqn_seed0.csv",
        "ddqn_seed1.csv",
        "ddqn_seed2.csv",
    ],
    "PPO": [
        "ppo_seed0.csv",
        "ppo_seed1.csv",
        "ppo_seed2.csv",
    ],
}

# ------------------------------------------------------------
# Frozen reward parameters
# ------------------------------------------------------------
QUALITY_TARGET = 0.45
QUALITY_WEIGHT = 4.0
ALTITUDE_WEIGHT = 0.20
QUALITY_SATURATION = 0.55

ALT_MIN = 10.0
ALT_MAX = 60.0
SPEED_MIN = 1.0
SPEED_MAX = 10.0

# Sensitivity configurations:
# label, low-quality weight, speed-efficiency weight
CONFIGS = [
    ("Low quality penalty", 30.0, 1.50),
    ("Nominal",             40.0, 1.50),
    ("High quality penalty",50.0, 1.50),
    ("Low speed weight",    40.0, 1.00),
    ("High speed weight",   40.0, 2.00),
]


def norm(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def rescore(df, low_quality_weight, speed_weight):
    rewards = []

    for row in df.itertuples(index=False):

        altitude_norm = norm(
            float(row.altitude_m),
            ALT_MIN,
            ALT_MAX,
        )

        speed_norm = norm(
            float(row.ground_speed_mps),
            SPEED_MIN,
            SPEED_MAX,
        )

        r = compute_reward(
            quality=float(row.quality),
            quality_target=QUALITY_TARGET,
            altitude_norm=altitude_norm,
            speed_norm=speed_norm,
            action_change=0.0,
            quality_weight=QUALITY_WEIGHT,
            low_quality_weight=low_quality_weight,
            altitude_weight=ALTITUDE_WEIGHT,
            speed_weight=speed_weight,
            action_change_weight=0.0,
            quality_saturation=QUALITY_SATURATION,
        )

        rewards.append(r)

    return np.asarray(rewards, dtype=float)


# ============================================================
# 1. VALIDATE NOMINAL REWARD RECONSTRUCTION
# ============================================================

print("\n" + "=" * 78)
print("1. NOMINAL REWARD RECONSTRUCTION CHECK")
print("=" * 78)

validation_rows = []

for controller, files in FILES.items():
    for fname in files:

        df = pd.read_csv(ROOT / fname)

        reconstructed = rescore(
            df,
            low_quality_weight=40.0,
            speed_weight=1.50,
        )

        logged = df["reward"].to_numpy(dtype=float)

        diff = reconstructed - logged

        validation_rows.append({
            "controller": controller,
            "file": fname,
            "logged_mean_reward": logged.mean(),
            "recomputed_mean_reward": reconstructed.mean(),
            "mean_abs_error": np.abs(diff).mean(),
            "max_abs_error": np.abs(diff).max(),
        })

validation = pd.DataFrame(validation_rows)
validation.to_csv(
    OUT / "nominal_reward_validation.csv",
    index=False,
)

print(validation.to_string(index=False))

max_error = validation["max_abs_error"].max()

print("\nOverall maximum absolute error:", f"{max_error:.12f}")

if max_error < 1e-6:
    print("STATUS: PASS -- nominal reward reproduced exactly.")
elif max_error < 1e-3:
    print("STATUS: PASS -- only negligible numerical differences.")
else:
    print("STATUS: WARNING -- reward reconstruction does not exactly match logs.")
    print("Do NOT interpret sensitivity results until this discrepancy is checked.")


# ============================================================
# 2. RESCORE EVERY RUN
# ============================================================

print("\n" + "=" * 78)
print("2. REWARD-WEIGHT SENSITIVITY")
print("=" * 78)

individual_rows = []

for config_name, low_w, speed_w in CONFIGS:

    for controller, files in FILES.items():

        for fname in files:

            df = pd.read_csv(ROOT / fname)

            rewards = rescore(
                df,
                low_quality_weight=low_w,
                speed_weight=speed_w,
            )

            individual_rows.append({
                "configuration": config_name,
                "low_quality_weight": low_w,
                "speed_weight": speed_w,
                "controller": controller,
                "run": Path(fname).stem,
                "n_steps": len(df),
                "mean_reward": rewards.mean(),
                "sd_step_reward": rewards.std(ddof=1),
                "cumulative_reward": rewards.sum(),
                "quality_compliance": (
                    df["quality"].to_numpy(dtype=float)
                    >= QUALITY_TARGET
                ).mean(),
                "mean_quality": df["quality"].mean(),
                "mean_altitude_m": df["altitude_m"].mean(),
                "mean_speed_mps": df["ground_speed_mps"].mean(),
            })

individual = pd.DataFrame(individual_rows)

individual.to_csv(
    OUT / "reward_sensitivity_individual_runs.csv",
    index=False,
)


# ============================================================
# 3. CONTROLLER SUMMARY
# ============================================================

summary_rows = []

for config_name, low_w, speed_w in CONFIGS:

    sub_config = individual[
        individual["configuration"] == config_name
    ]

    for controller in FILES:

        sub = sub_config[
            sub_config["controller"] == controller
        ]

        rewards = sub["mean_reward"].to_numpy(dtype=float)

        summary_rows.append({
            "configuration": config_name,
            "low_quality_weight": low_w,
            "speed_weight": speed_w,
            "controller": controller,
            "n_runs": len(rewards),
            "mean_reward": rewards.mean(),
            "sd_across_runs": (
                rewards.std(ddof=1)
                if len(rewards) > 1
                else np.nan
            ),
            "mean_cumulative_reward":
                sub["cumulative_reward"].mean(),
            "mean_quality_compliance":
                sub["quality_compliance"].mean(),
            "mean_quality":
                sub["mean_quality"].mean(),
            "mean_altitude_m":
                sub["mean_altitude_m"].mean(),
            "mean_speed_mps":
                sub["mean_speed_mps"].mean(),
        })

summary = pd.DataFrame(summary_rows)


# Rank: 1 = highest mean reward
summary["reward_rank"] = (
    summary
    .groupby("configuration")["mean_reward"]
    .rank(method="min", ascending=False)
    .astype(int)
)

summary.to_csv(
    OUT / "reward_sensitivity_summary.csv",
    index=False,
)


# ============================================================
# 4. PAPER-STYLE PIVOT TABLE
# ============================================================

pivot = summary.pivot(
    index="controller",
    columns="configuration",
    values="mean_reward",
)

desired_order = [
    "Low quality penalty",
    "Nominal",
    "High quality penalty",
    "Low speed weight",
    "High speed weight",
]

pivot = pivot.reindex(
    index=["Fixed", "PID", "DDQN", "PPO"],
    columns=desired_order,
)

pivot.to_csv(
    OUT / "reward_sensitivity_paper_table.csv"
)


# ============================================================
# 5. PRINT RESULTS
# ============================================================

for config_name, low_w, speed_w in CONFIGS:

    print("\n" + "-" * 78)
    print(
        f"{config_name}: "
        f"w_low={low_w:.1f}, "
        f"w_speed={speed_w:.2f}"
    )
    print("-" * 78)

    sub = summary[
        summary["configuration"] == config_name
    ].sort_values(
        "reward_rank"
    )

    for row in sub.itertuples(index=False):

        if row.n_runs > 1:
            reward_text = (
                f"{row.mean_reward:.4f} "
                f"+/- {row.sd_across_runs:.4f}"
            )
        else:
            reward_text = f"{row.mean_reward:.4f}"

        print(
            f"{row.reward_rank}. "
            f"{row.controller:<6} "
            f"mean reward={reward_text:<20} "
            f"Q={row.mean_quality:.4f}  "
            f"compliance={100*row.mean_quality_compliance:.1f}%  "
            f"speed={row.mean_speed_mps:.3f}"
        )


print("\n" + "=" * 78)
print("PAPER TABLE -- MEAN REWARD")
print("=" * 78)

print(
    pivot.round(4).to_string()
)

print("\nSaved:")
for f in [
    "nominal_reward_validation.csv",
    "reward_sensitivity_individual_runs.csv",
    "reward_sensitivity_summary.csv",
    "reward_sensitivity_paper_table.csv",
]:
    print(" -", OUT / f)
