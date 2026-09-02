#!/usr/bin/env python3

from pathlib import Path
import re
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "final_controller_eval"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "final_controller_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

QUALITY_TARGET = 0.70


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "Fixed": RESULT_DIR / "fixed_evaluation.csv",
    "PID": RESULT_DIR / "pid_evaluation.csv",

    "DDQN seed 0":
        RESULT_DIR / "ddqn_seed0_evaluation.csv",

    "DDQN seed 1":
        RESULT_DIR / "ddqn_seed1_evaluation.csv",

    "DDQN seed 2":
        RESULT_DIR / "ddqn_seed2_evaluation.csv",

    "PPO seed 0":
        RESULT_DIR / "ppo_seed0_evaluation.csv",

    "PPO seed 1":
        RESULT_DIR / "ppo_seed1_evaluation.csv",

    "PPO seed 2":
        RESULT_DIR / "ppo_seed2_evaluation.csv",
}


# ============================================================
# HELPERS
# ============================================================

def numeric(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def safe_mean(series):
    x = numeric(series).dropna()

    if len(x) == 0:
        return np.nan

    return float(x.mean())


def safe_std(series):
    x = numeric(series).dropna()

    if len(x) <= 1:
        return np.nan

    return float(
        x.std(ddof=1)
    )


def safe_min(series):
    x = numeric(series).dropna()

    if len(x) == 0:
        return np.nan

    return float(x.min())


def safe_quantile(
    series,
    q,
):
    x = numeric(series).dropna()

    if len(x) == 0:
        return np.nan

    return float(
        x.quantile(q)
    )


def safe_abs_mean(series):
    x = numeric(series).dropna()

    if len(x) == 0:
        return np.nan

    return float(
        np.abs(x).mean()
    )


def controller_family(name):

    name_upper = name.upper()

    if name_upper.startswith("DDQN"):
        return "DDQN"

    if name_upper.startswith("PPO"):
        return "PPO"

    if name_upper.startswith("PID"):
        return "PID"

    return "Fixed"


def extract_seed(name):

    match = re.search(
        r"seed\s*(\d+)",
        name,
        flags=re.IGNORECASE,
    )

    if match:
        return int(
            match.group(1)
        )

    return np.nan


# ============================================================
# ANALYZE ONE RUN
# ============================================================

def analyze_run(
    label,
    path,
):

    if not path.exists():

        raise FileNotFoundError(
            path
        )

    df = pd.read_csv(path)

    print(
        f"[READ] {label:<12} "
        f"{len(df):>6} rows"
    )

    required = [
        "quality",
        "altitude_m",
        "ground_speed_mps",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:

        raise RuntimeError(
            f"{path.name}: missing columns "
            f"{missing}"
        )

    q = numeric(
        df["quality"]
    )

    alt = numeric(
        df["altitude_m"]
    )

    speed = numeric(
        df["ground_speed_mps"]
    )

    valid_q = q.notna()

    q_valid = q[
        valid_q
    ]

    if len(q_valid) == 0:

        raise RuntimeError(
            f"{path.name}: no valid quality values"
        )

    quality_error = (
        QUALITY_TARGET
        - q_valid
    )

    low_quality_deficit = (
        QUALITY_TARGET
        - q_valid
    ).clip(
        lower=0.0
    )

    # --------------------------------------------------------
    # Quality success
    # --------------------------------------------------------

    fraction_success = float(
        (
            q_valid
            >= QUALITY_TARGET
        ).mean()
    )

    fraction_low = float(
        (
            q_valid
            < QUALITY_TARGET
        ).mean()
    )

    # --------------------------------------------------------
    # Reward
    # --------------------------------------------------------

    mean_reward = np.nan
    total_reward = np.nan

    if "reward" in df.columns:

        reward = numeric(
            df["reward"]
        ).dropna()

        if len(reward) > 0:

            mean_reward = float(
                reward.mean()
            )

            total_reward = float(
                reward.sum()
            )

    # --------------------------------------------------------
    # Commanded state
    # --------------------------------------------------------

    mean_cmd_alt = np.nan
    mean_cmd_speed = np.nan

    if (
        "commanded_altitude_m"
        in df.columns
    ):

        mean_cmd_alt = safe_mean(
            df[
                "commanded_altitude_m"
            ]
        )

    if (
        "commanded_speed_mps"
        in df.columns
    ):

        mean_cmd_speed = safe_mean(
            df[
                "commanded_speed_mps"
            ]
        )

    # --------------------------------------------------------
    # Wind
    # --------------------------------------------------------

    mean_wind = np.nan
    max_wind = np.nan

    if "wind_mps" in df.columns:

        mean_wind = safe_mean(
            df["wind_mps"]
        )

        max_wind = safe_min(
            -numeric(
                df["wind_mps"]
            )
        )

        if not np.isnan(max_wind):
            max_wind = -max_wind

    # --------------------------------------------------------
    # Action changes
    # --------------------------------------------------------

    action_change_fraction = np.nan

    if "action" in df.columns:

        action = numeric(
            df["action"]
        )

        valid_action = (
            action.notna()
        )

        a = action[
            valid_action
        ]

        if len(a) > 1:

            action_change_fraction = float(
                (
                    a.diff()
                    .dropna()
                    != 0
                ).mean()
            )

    # --------------------------------------------------------
    # Route
    # --------------------------------------------------------

    mean_waypoint_distance = np.nan

    if (
        "distance_to_waypoint_m"
        in df.columns
    ):

        mean_waypoint_distance = safe_mean(
            df[
                "distance_to_waypoint_m"
            ]
        )

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    result = {
        "run": label,

        "controller":
            controller_family(
                label
            ),

        "seed":
            extract_seed(
                label
            ),

        "n_rows":
            int(len(df)),

        "mean_quality":
            float(
                q_valid.mean()
            ),

        "std_quality":
            float(
                q_valid.std(
                    ddof=1
                )
            ),

        "median_quality":
            float(
                q_valid.median()
            ),

        "q05":
            float(
                q_valid.quantile(
                    0.05
                )
            ),

        "q25":
            float(
                q_valid.quantile(
                    0.25
                )
            ),

        "q75":
            float(
                q_valid.quantile(
                    0.75
                )
            ),

        "min_quality":
            float(
                q_valid.min()
            ),

        "fraction_q_ge_070":
            fraction_success,

        "fraction_q_lt_070":
            fraction_low,

        "mean_abs_quality_error":
            float(
                np.abs(
                    quality_error
                ).mean()
            ),

        "mean_low_quality_deficit":
            float(
                low_quality_deficit.mean()
            ),

        "mean_altitude_m":
            float(
                alt.mean()
            ),

        "std_altitude_m":
            float(
                alt.std(
                    ddof=1
                )
            ),

        "mean_commanded_altitude_m":
            mean_cmd_alt,

        "mean_speed_mps":
            float(
                speed.mean()
            ),

        "std_speed_mps":
            float(
                speed.std(
                    ddof=1
                )
            ),

        "mean_commanded_speed_mps":
            mean_cmd_speed,

        "mean_reward":
            mean_reward,

        "total_reward":
            total_reward,

        "action_change_fraction":
            action_change_fraction,

        "mean_wind_mps":
            mean_wind,

        "max_wind_mps":
            max_wind,

        "mean_waypoint_distance_m":
            mean_waypoint_distance,
    }

    return result


# ============================================================
# INDIVIDUAL RUN RESULTS
# ============================================================

rows = []

print(
    "=" * 100
)

print(
    "FINAL CONTROLLER EVALUATION ANALYSIS"
)

print(
    "=" * 100
)

for label, path in FILES.items():

    rows.append(
        analyze_run(
            label,
            path,
        )
    )


runs = pd.DataFrame(
    rows
)


# ============================================================
# SAVE INDIVIDUAL RUN RESULTS
# ============================================================

runs_path = (
    OUTPUT_DIR
    / "individual_run_metrics.csv"
)

runs.to_csv(
    runs_path,
    index=False,
)


# ============================================================
# CONTROLLER-LEVEL AGGREGATION
# ============================================================

metrics = [
    "mean_quality",
    "fraction_q_ge_070",
    "mean_abs_quality_error",
    "mean_low_quality_deficit",
    "q05",
    "mean_altitude_m",
    "mean_speed_mps",
    "mean_reward",
    "action_change_fraction",
    "mean_waypoint_distance_m",
]


aggregate_rows = []

controller_order = [
    "Fixed",
    "PID",
    "DDQN",
    "PPO",
]


for controller in controller_order:

    sub = runs[
        runs["controller"]
        == controller
    ]

    row = {
        "controller":
            controller,

        "n_runs":
            len(sub),
    }

    for metric in metrics:

        values = numeric(
            sub[metric]
        ).dropna()

        if len(values) == 0:

            row[
                metric + "_mean"
            ] = np.nan

            row[
                metric + "_std"
            ] = np.nan

            continue

        row[
            metric + "_mean"
        ] = float(
            values.mean()
        )

        if len(values) > 1:

            row[
                metric + "_std"
            ] = float(
                values.std(
                    ddof=1
                )
            )

        else:

            row[
                metric + "_std"
            ] = np.nan

    aggregate_rows.append(
        row
    )


aggregate = pd.DataFrame(
    aggregate_rows
)


aggregate_path = (
    OUTPUT_DIR
    / "controller_aggregate_metrics.csv"
)

aggregate.to_csv(
    aggregate_path,
    index=False,
)


# ============================================================
# PRINT IMPORTANT RESULTS
# ============================================================

pd.set_option(
    "display.max_columns",
    None,
)

pd.set_option(
    "display.width",
    220,
)

pd.set_option(
    "display.float_format",
    lambda x: f"{x:.4f}",
)


print()
print(
    "=" * 120
)

print(
    "INDIVIDUAL RUN METRICS"
)

print(
    "=" * 120
)

display_cols = [
    "run",
    "mean_quality",
    "fraction_q_ge_070",
    "mean_abs_quality_error",
    "q05",
    "mean_altitude_m",
    "mean_speed_mps",
    "mean_reward",
    "action_change_fraction",
]

print(
    runs[
        display_cols
    ].to_string(
        index=False
    )
)


print()
print(
    "=" * 120
)

print(
    "CONTROLLER AGGREGATION"
)

print(
    "=" * 120
)

agg_display = [
    "controller",
    "n_runs",
    "mean_quality_mean",
    "mean_quality_std",
    "fraction_q_ge_070_mean",
    "fraction_q_ge_070_std",
    "mean_abs_quality_error_mean",
    "q05_mean",
    "mean_altitude_m_mean",
    "mean_speed_mps_mean",
    "mean_reward_mean",
]

print(
    aggregate[
        agg_display
    ].to_string(
        index=False
    )
)


print()
print(
    "=" * 120
)

print(
    "FILES SAVED"
)

print(
    "=" * 120
)

print(
    runs_path
)

print(
    aggregate_path
)
