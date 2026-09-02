#!/usr/bin/env python3

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUNS_ROOT = ROOT / "rl" / "runs"

OUT_ROOT = (
    ROOT
    / "evaluation"
    / "training_analysis"
)

PLOT_DIR = OUT_ROOT / "plots"
CSV_DIR = OUT_ROOT / "csv"

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

PLOT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CSV_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# EXPECTED EXPERIMENTS
# ============================================================

ALGORITHMS = [
    "DDQN",
    "PPO",
]

SEEDS = [
    0,
    1,
    2,
]


# ============================================================
# METRIC ALIASES
#
# We first try exact names, then intelligent keyword matching.
# ============================================================

METRIC_ALIASES = {

    "episode_return": [
        "episode/return",
        "train/episode_return",
        "episode_return",
        "train/reward",
        "reward/episode",
        "episode/reward",
    ],

    "mean_quality": [
        "train/mean_quality",
        "mean_quality",
        "quality/mean",
        "episode/mean_quality",
    ],

    "fraction_quality_ok": [
        "episode/fraction_ge_067",
        "train/fraction_ge_target",
        "fraction_ge_target",
        "train/quality_fraction",
        "quality/fraction_ge_target",
        "episode/fraction_ge_target",
    ],

    "mean_altitude": [
        "train/mean_altitude",
        "mean_altitude",
        "altitude/mean",
        "episode/mean_altitude",
    ],

    "mean_speed": [
        "train/mean_speed",
        "mean_speed",
        "speed/mean",
        "episode/mean_speed",
        "train/mean_ground_speed",
    ],

    "ddqn_loss": [
        "train/loss",
        "train/q_loss",
        "ddqn/loss",
        "loss/q",
    ],

    "ppo_policy_loss": [
        "train/policy_loss",
        "ppo/policy_loss",
        "loss/policy",
    ],

    "ppo_value_loss": [
        "train/value_loss",
        "ppo/value_loss",
        "loss/value",
    ],

    "ppo_entropy": [
        "train/entropy",
        "ppo/entropy",
        "entropy",
    ],

    "ppo_approx_kl": [
        "train/approx_kl",
        "ppo/approx_kl",
        "approx_kl",
    ],

    "epsilon": [
        "train/epsilon",
        "epsilon",
        "exploration/epsilon",
    ],
}


# ============================================================
# READ EVENT FILE
# ============================================================

def read_event_file(
    event_file,
    algorithm,
    seed,
    run_name,
):

    accumulator = EventAccumulator(
        str(event_file),
        size_guidance={
            "scalars": 0,
        },
    )

    try:
        accumulator.Reload()

    except Exception as exc:

        print(
            f"[WARN] Could not read "
            f"{event_file}: {exc}"
        )

        return []

    scalar_tags = (
        accumulator.Tags()
        .get(
            "scalars",
            [],
        )
    )

    rows = []

    for tag in scalar_tags:

        try:
            events = (
                accumulator.Scalars(
                    tag
                )
            )

        except Exception as exc:

            print(
                f"[WARN] scalar read failed "
                f"{tag}: {exc}"
            )

            continue

        for event in events:

            rows.append(
                {
                    "algorithm":
                        algorithm,

                    "seed":
                        int(seed),

                    "run_name":
                        run_name,

                    "event_file":
                        str(event_file),

                    "tag":
                        str(tag),

                    "step":
                        int(event.step),

                    "wall_time":
                        float(
                            event.wall_time
                        ),

                    "value":
                        float(
                            event.value
                        ),
                }
            )

    return rows


# ============================================================
# DISCOVER ALL EVENT FILES
# ============================================================

def collect_all_events():

    all_rows = []

    for algorithm in ALGORITHMS:

        for seed in SEEDS:

            seed_dir = (
                RUNS_ROOT
                / algorithm
                / f"seed{seed}"
            )

            if not seed_dir.exists():

                print(
                    f"[WARN] Missing: "
                    f"{seed_dir}"
                )

                continue

            run_dirs = sorted(
                [
                    p
                    for p
                    in seed_dir.iterdir()
                    if p.is_dir()
                ]
            )

            print()
            print(
                "=" * 60
            )
            print(
                f"{algorithm} seed {seed}"
            )
            print(
                "=" * 60
            )

            for run_dir in run_dirs:

                event_files = sorted(
                    run_dir.glob(
                        "**/events.out.tfevents.*"
                    )
                )

                if not event_files:

                    print(
                        f"[WARN] No event file: "
                        f"{run_dir.name}"
                    )

                    continue

                print(
                    f"  {run_dir.name}: "
                    f"{len(event_files)} "
                    f"event file(s)"
                )

                for event_file in event_files:

                    rows = read_event_file(
                        event_file,
                        algorithm,
                        seed,
                        run_dir.name,
                    )

                    all_rows.extend(
                        rows
                    )

    if not all_rows:

        raise RuntimeError(
            "No TensorBoard scalar data found."
        )

    df = pd.DataFrame(
        all_rows
    )

    return df


# ============================================================
# MERGE RESUMED RUNS
# ============================================================

def merge_resumed_runs(df):

    """
    If the same algorithm / seed / tag / step appears in more
    than one TensorBoard segment, keep the newest event.

    This converts e.g.

        DDQN seed2 run A
        DDQN seed2 run B
        DDQN seed2 run C

    into ONE logical DDQN seed2 history.
    """

    before = len(df)

    df = (
        df
        .sort_values(
            [
                "algorithm",
                "seed",
                "tag",
                "step",
                "wall_time",
            ]
        )
        .drop_duplicates(
            subset=[
                "algorithm",
                "seed",
                "tag",
                "step",
            ],
            keep="last",
        )
        .reset_index(
            drop=True
        )
    )

    after = len(df)

    print()
    print(
        "========================================"
    )
    print(
        " RESUME MERGE"
    )
    print(
        "========================================"
    )
    print(
        f"Raw scalar points    : {before}"
    )
    print(
        f"Merged scalar points : {after}"
    )
    print(
        f"Duplicates removed   : "
        f"{before - after}"
    )

    return df


# ============================================================
# TAG DISCOVERY
# ============================================================

def save_tag_report(df):

    tags = sorted(
        df["tag"]
        .unique()
        .tolist()
    )

    report_path = (
        OUT_ROOT
        / "tensorboard_scalar_tags.txt"
    )

    with report_path.open(
        "w"
    ) as f:

        for tag in tags:
            f.write(
                tag + "\n"
            )

    print()
    print(
        "===== AVAILABLE SCALAR TAGS ====="
    )

    for tag in tags:
        print(
            " ",
            tag
        )

    print()
    print(
        "Tag report:",
        report_path,
    )

    return tags


# ============================================================
# METRIC MATCHING
# ============================================================

def find_metric_tag(
    tags,
    metric,
):

    aliases = (
        METRIC_ALIASES[
            metric
        ]
    )

    # Exact match first.
    lower_to_original = {
        x.lower():
            x
        for x in tags
    }

    for alias in aliases:

        if (
            alias.lower()
            in lower_to_original
        ):
            return (
                lower_to_original[
                    alias.lower()
                ]
            )

    # Intelligent keyword fallback.
    patterns = {

        "episode_return":
            [
                "return",
                "reward",
            ],

        "mean_quality":
            [
                "quality",
                "mean",
            ],

        "fraction_quality_ok":
            [
                "fraction",
                "target",
            ],

        "mean_altitude":
            [
                "altitude",
                "mean",
            ],

        "mean_speed":
            [
                "speed",
                "mean",
            ],

        "ddqn_loss":
            [
                "loss",
            ],

        "ppo_policy_loss":
            [
                "policy",
                "loss",
            ],

        "ppo_value_loss":
            [
                "value",
                "loss",
            ],

        "ppo_entropy":
            [
                "entropy",
            ],

        "ppo_approx_kl":
            [
                "kl",
            ],

        "epsilon":
            [
                "epsilon",
            ],
    }

    required = (
        patterns.get(
            metric,
            [],
        )
    )

    candidates = []

    for tag in tags:

        lower = tag.lower()

        if all(
            word in lower
            for word
            in required
        ):
            candidates.append(
                tag
            )

    if len(candidates) == 1:

        return candidates[0]

    if candidates:

        return candidates[0]

    return None


# ============================================================
# ROLLING SMOOTHING
# ============================================================

def rolling_mean(
    values,
    window=30,
):

    return (
        pd.Series(values)
        .rolling(
            window=window,
            min_periods=1,
        )
        .mean()
        .to_numpy()
    )


# ============================================================
# BUILD THREE-SEED MATRIX
# ============================================================

def build_seed_matrix(
    df,
    algorithm,
    tag,
):

    sub = df[
        (
            df["algorithm"]
            == algorithm
        )
        &
        (
            df["tag"]
            == tag
        )
    ].copy()

    if sub.empty:
        return None

    pivot = (
        sub
        .pivot_table(
            index="step",
            columns="seed",
            values="value",
            aggfunc="last",
        )
        .sort_index()
    )

    return pivot


# ============================================================
# PLOTS
# ============================================================

def plot_metric(
    pivot,
    algorithm,
    metric_name,
    tag,
):

    if pivot is None:
        return

    if pivot.empty:
        return

    steps = (
        pivot.index
        .to_numpy()
    )

    # Plot individual seeds lightly.
    plt.figure(
        figsize=(
            9,
            5,
        )
    )

    for seed in pivot.columns:

        vals = (
            pivot[seed]
            .to_numpy(
                dtype=float
            )
        )

        valid = (
            np.isfinite(vals)
        )

        if not valid.any():
            continue

        smooth = rolling_mean(
            vals,
            window=30,
        )

        plt.plot(
            steps,
            smooth,
            linewidth=1.0,
            alpha=0.45,
            label=f"Seed {seed}",
        )

    # --------------------------------------------------------
    # THREE-SEED MEAN ± SD
    # --------------------------------------------------------

    mean = (
        pivot.mean(
            axis=1,
            skipna=True,
        )
        .to_numpy()
    )

    std = (
        pivot.std(
            axis=1,
            skipna=True,
            ddof=1,
        )
        .fillna(0.0)
        .to_numpy()
    )

    mean_smooth = rolling_mean(
        mean,
        window=30,
    )

    std_smooth = rolling_mean(
        std,
        window=30,
    )

    plt.plot(
        steps,
        mean_smooth,
        linewidth=2.2,
        label="3-seed mean",
    )

    plt.fill_between(
        steps,
        mean_smooth - std_smooth,
        mean_smooth + std_smooth,
        alpha=0.20,
        label="±1 SD",
    )

    plt.xlabel(
        "Training episode"
    )

    plt.ylabel(
        metric_name.replace(
            "_",
            " "
        ).title()
    )

    plt.title(
        f"{algorithm}: "
        f"{metric_name.replace('_', ' ').title()}"
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    out = (
        PLOT_DIR
        / (
            f"{algorithm.lower()}_"
            f"{metric_name}.png"
        )
    )

    plt.savefig(
        out,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "[PLOT]",
        out,
    )


# ============================================================
# FINAL-WINDOW STATISTICS
# ============================================================

def final_window_stats(
    pivot,
    algorithm,
    metric,
    last_n=100,
):

    rows = []

    if pivot is None:
        return rows

    for seed in SEEDS:

        if seed not in pivot.columns:
            continue

        series = (
            pivot[seed]
            .dropna()
        )

        if series.empty:
            continue

        final = (
            series.iloc[
                -last_n:
            ]
        )

        rows.append(
            {
                "algorithm":
                    algorithm,

                "metric":
                    metric,

                "seed":
                    seed,

                "n":
                    int(
                        len(final)
                    ),

                "mean_last100":
                    float(
                        final.mean()
                    ),

                "std_last100":
                    float(
                        final.std(
                            ddof=1
                        )
                    )
                    if len(final) > 1
                    else 0.0,

                "min_last100":
                    float(
                        final.min()
                    ),

                "max_last100":
                    float(
                        final.max()
                    ),

                "final_value":
                    float(
                        series.iloc[-1]
                    ),
            }
        )

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "========================================"
    )
    print(
        " RL TRAINING ANALYSIS"
    )
    print(
        "========================================"
    )

    df_raw = (
        collect_all_events()
    )

    raw_path = (
        CSV_DIR
        / "all_scalars_raw.csv"
    )

    df_raw.to_csv(
        raw_path,
        index=False,
    )

    df = merge_resumed_runs(
        df_raw
    )

    merged_path = (
        CSV_DIR
        / "all_scalars_merged.csv"
    )

    df.to_csv(
        merged_path,
        index=False,
    )

    tags = save_tag_report(
        df
    )

    print()
    print(
        "========================================"
    )
    print(
        " METRIC TAG MAPPING"
    )
    print(
        "========================================"
    )

    metric_mapping = {}

    for metric in METRIC_ALIASES:

        tag = find_metric_tag(
            tags,
            metric,
        )

        metric_mapping[
            metric
        ] = tag

        print(
            f"{metric:24s} -> "
            f"{tag}"
        )

    mapping_df = pd.DataFrame(
        [
            {
                "metric":
                    metric,

                "tensorboard_tag":
                    tag,
            }
            for metric, tag
            in metric_mapping.items()
        ]
    )

    mapping_df.to_csv(
        OUT_ROOT
        / "metric_tag_mapping.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PER ALGORITHM / METRIC
    # --------------------------------------------------------

    summary_rows = []

    for algorithm in ALGORITHMS:

        print()
        print(
            "=" * 60
        )
        print(
            algorithm
        )
        print(
            "=" * 60
        )

        for metric, tag in (
            metric_mapping.items()
        ):

            if tag is None:
                continue

            # Algorithm-specific metrics.
            if (
                algorithm == "DDQN"
                and
                metric.startswith(
                    "ppo_"
                )
            ):
                continue

            if (
                algorithm == "PPO"
                and
                metric == "ddqn_loss"
            ):
                continue

            pivot = build_seed_matrix(
                df,
                algorithm,
                tag,
            )

            if (
                pivot is None
                or pivot.empty
            ):
                continue

            csv_path = (
                CSV_DIR
                / (
                    f"{algorithm.lower()}_"
                    f"{metric}_"
                    f"per_seed.csv"
                )
            )

            pivot.to_csv(
                csv_path
            )

            plot_metric(
                pivot,
                algorithm,
                metric,
                tag,
            )

            summary_rows.extend(
                final_window_stats(
                    pivot,
                    algorithm,
                    metric,
                    last_n=100,
                )
            )

    # --------------------------------------------------------
    # FINAL 100-EPISODE SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame(
        summary_rows
    )

    summary_path = (
        OUT_ROOT
        / "final_100_episode_statistics.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # ALGORITHM-LEVEL 3-SEED SUMMARY
    # --------------------------------------------------------

    if not summary.empty:

        algo_summary = (
            summary
            .groupby(
                [
                    "algorithm",
                    "metric",
                ],
                as_index=False,
            )
            .agg(
                seeds=(
                    "seed",
                    "count",
                ),

                mean_across_seeds=(
                    "mean_last100",
                    "mean",
                ),

                sd_across_seeds=(
                    "mean_last100",
                    "std",
                ),

                minimum_seed_mean=(
                    "mean_last100",
                    "min",
                ),

                maximum_seed_mean=(
                    "mean_last100",
                    "max",
                ),
            )
        )

        algo_summary.to_csv(
            OUT_ROOT
            / "three_seed_summary.csv",
            index=False,
        )

        print()
        print(
            "========================================"
        )
        print(
            " FINAL 100-EPISODE 3-SEED SUMMARY"
        )
        print(
            "========================================"
        )

        print(
            algo_summary.to_string(
                index=False
            )
        )

    print()
    print(
        "========================================"
    )
    print(
        " ANALYSIS COMPLETE"
    )
    print(
        "========================================"
    )

    print(
        "Results:",
        OUT_ROOT,
    )

    print(
        "Plots:",
        PLOT_DIR,
    )


if __name__ == "__main__":
    main()
