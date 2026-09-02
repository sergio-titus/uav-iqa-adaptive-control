#!/usr/bin/env python3

import csv
import time
from pathlib import Path

import numpy as np
import rclpy

from rl.uav_iqa_env import UAVIQAEnv


ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = ROOT / "evaluation" / "iqa_characterization"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STAMP = time.strftime("%Y%m%d_%H%M%S")
CSV_PATH = OUT_DIR / f"lightweight_iqa_speed_calibration_{STAMP}.csv"


# ============================================================
# CALIBRATION PARAMETERS
# ============================================================

TARGET_ALTITUDE = 20.0

SPEEDS = [
    2.0,
    4.0,
    6.0,
    8.0,
    10.0,
]

N_SAMPLES = 20

ALT_TOLERANCE = 1.0
SPEED_TOLERANCE = 0.75

# Physical state must remain inside tolerance for this many
# consecutive control steps before recording begins.
STABLE_STEPS_REQUIRED = 3

# Generous safety limit. If a condition cannot physically be
# reached, skip it rather than recording invalid measurements.
MAX_SETTLE_STEPS = 40


def nearest_index(delta):
    if delta < -0.25:
        return 0

    if delta > 0.25:
        return 2

    return 1


def action_for_target(env, target_alt, target_speed):

    alt_delta = (
        target_alt
        - env.commanded_altitude_m
    )

    speed_delta = (
        target_speed
        - env.commanded_speed_mps
    )

    alt_idx = nearest_index(
        alt_delta
    )

    speed_idx = nearest_index(
        speed_delta
    )

    return (
        alt_idx * 3
        + speed_idx
    )


def commands_reached(
    env,
    target_alt,
    target_speed,
):

    alt_ok = (
        abs(
            env.commanded_altitude_m
            - target_alt
        )
        <= env.alt_step * 0.25
    )

    speed_ok = (
        abs(
            env.commanded_speed_mps
            - target_speed
        )
        <= env.speed_step * 0.25
    )

    return (
        alt_ok
        and speed_ok
    )


def physical_state_valid(
    env,
    target_alt,
    target_speed,
):

    alt_error = abs(
        env.altitude_m
        - target_alt
    )

    speed_error = abs(
        env.ground_speed_mps
        - target_speed
    )

    return (
        alt_error <= ALT_TOLERANCE
        and
        speed_error <= SPEED_TOLERANCE
    )


def main():

    if not rclpy.ok():
        rclpy.init()

    env = None

    fields = [
        "wall_time",
        "condition_id",
        "sample_id",
        "quality",
        "altitude_m",
        "ground_speed_mps",
        "commanded_altitude_m",
        "commanded_speed_mps",
        "target_altitude_m",
        "target_speed_mps",
        "altitude_error_m",
        "speed_error_mps",
    ]

    try:

        env = UAVIQAEnv()

        print()
        print(
            "============================================"
        )
        print(
            " LIGHTWEIGHT IQA SPEED CALIBRATION"
        )
        print(
            "============================================"
        )

        print(
            f"Output: {CSV_PATH}"
        )

        print(
            f"Target altitude: "
            f"{TARGET_ALTITUDE:.1f} m"
        )

        print(
            f"Speeds: {SPEEDS}"
        )

        print(
            f"Samples/condition: "
            f"{N_SAMPLES}"
        )

        print(
            f"Tolerance: "
            f"altitude ±{ALT_TOLERANCE:.2f} m | "
            f"speed ±{SPEED_TOLERANCE:.2f} m/s"
        )

        print(
            f"Stable steps required: "
            f"{STABLE_STEPS_REQUIRED}"
        )

        print()

        if not (
            env.min_alt
            <= TARGET_ALTITUDE
            <= env.max_alt
        ):
            raise ValueError(
                "Calibration altitude outside "
                "environment bounds."
            )

        for speed in SPEEDS:

            if not (
                env.min_speed
                <= speed
                <= env.max_speed
            ):
                raise ValueError(
                    f"Speed {speed} outside "
                    "environment bounds."
                )

        print(
            "[FLIGHT] Starting existing environment..."
        )

        env.start_flight()

        print(
            f"[FLIGHT] airborne | "
            f"h={env.altitude_m:.2f} m | "
            f"v={env.ground_speed_mps:.2f} m/s"
        )

        with open(
            CSV_PATH,
            "w",
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
            )

            writer.writeheader()
            f.flush()

            for condition_id, target_speed in enumerate(
                SPEEDS
            ):

                print()
                print(
                    "--------------------------------------------"
                )

                print(
                    f"[CONDITION {condition_id:02d}] "
                    f"h={TARGET_ALTITUDE:.1f} m | "
                    f"v={target_speed:.1f} m/s"
                )

                # ============================================
                # 1. Move command to requested condition
                # ============================================

                transition_steps = 0

                while not commands_reached(
                    env,
                    TARGET_ALTITUDE,
                    target_speed,
                ):

                    action = action_for_target(
                        env,
                        TARGET_ALTITUDE,
                        target_speed,
                    )

                    env.step(
                        action
                    )

                    transition_steps += 1

                    print(
                        f"  transition | "
                        f"cmd_h="
                        f"{env.commanded_altitude_m:.1f} | "
                        f"h={env.altitude_m:.1f} | "
                        f"cmd_v="
                        f"{env.commanded_speed_mps:.1f} | "
                        f"v={env.ground_speed_mps:.1f} | "
                        f"Q={env.quality:.4f}"
                    )

                    if transition_steps > 100:
                        raise RuntimeError(
                            "Too many command "
                            "transition steps."
                        )

                # ============================================
                # 2. Wait for ACTUAL physical state
                # ============================================

                stable_count = 0
                settle_count = 0

                while (
                    stable_count
                    < STABLE_STEPS_REQUIRED
                    and
                    settle_count
                    < MAX_SETTLE_STEPS
                ):

                    env.step(
                        4
                    )

                    settle_count += 1

                    valid = physical_state_valid(
                        env,
                        TARGET_ALTITUDE,
                        target_speed,
                    )

                    if valid:
                        stable_count += 1
                    else:
                        stable_count = 0

                    alt_error = (
                        env.altitude_m
                        - TARGET_ALTITUDE
                    )

                    speed_error = (
                        env.ground_speed_mps
                        - target_speed
                    )

                    print(
                        f"  settling   | "
                        f"h={env.altitude_m:.2f} "
                        f"(err={alt_error:+.2f}) | "
                        f"v={env.ground_speed_mps:.2f} "
                        f"(err={speed_error:+.2f}) | "
                        f"stable={stable_count}/"
                        f"{STABLE_STEPS_REQUIRED} | "
                        f"Q={env.quality:.4f}"
                    )

                if (
                    stable_count
                    < STABLE_STEPS_REQUIRED
                ):

                    print(
                        f"  [SKIP] Physical condition "
                        f"not reached after "
                        f"{MAX_SETTLE_STEPS} steps."
                    )

                    continue

                print(
                    "  [READY] Physical condition stable."
                )

                # ============================================
                # 3. Collect valid samples
                # ============================================

                q_values = []
                accepted = 0
                attempted = 0

                # If route dynamics temporarily move speed
                # outside tolerance, that measurement is not
                # accepted.
                max_attempts = (
                    N_SAMPLES * 5
                )

                while (
                    accepted < N_SAMPLES
                    and
                    attempted < max_attempts
                ):

                    env.step(
                        4
                    )

                    attempted += 1

                    if not physical_state_valid(
                        env,
                        TARGET_ALTITUDE,
                        target_speed,
                    ):

                        print(
                            f"  rejected    | "
                            f"h={env.altitude_m:.2f} | "
                            f"v={env.ground_speed_mps:.2f} | "
                            f"Q={env.quality:.4f}"
                        )

                        continue

                    q = float(
                        env.quality
                    )

                    q_values.append(
                        q
                    )

                    row = {
                        "wall_time":
                            time.time(),

                        "condition_id":
                            condition_id,

                        "sample_id":
                            accepted,

                        "quality":
                            q,

                        "altitude_m":
                            float(
                                env.altitude_m
                            ),

                        "ground_speed_mps":
                            float(
                                env.ground_speed_mps
                            ),

                        "commanded_altitude_m":
                            float(
                                env.commanded_altitude_m
                            ),

                        "commanded_speed_mps":
                            float(
                                env.commanded_speed_mps
                            ),

                        "target_altitude_m":
                            TARGET_ALTITUDE,

                        "target_speed_mps":
                            target_speed,

                        "altitude_error_m":
                            float(
                                env.altitude_m
                                - TARGET_ALTITUDE
                            ),

                        "speed_error_mps":
                            float(
                                env.ground_speed_mps
                                - target_speed
                            ),
                    }

                    writer.writerow(
                        row
                    )

                    f.flush()

                    accepted += 1

                    print(
                        f"  sample "
                        f"{accepted:02d}/"
                        f"{N_SAMPLES:02d} | "
                        f"Q={q:.4f} | "
                        f"h={env.altitude_m:.2f} | "
                        f"v={env.ground_speed_mps:.2f}"
                    )

                if q_values:

                    print()
                    print(
                        f"  Q mean   = "
                        f"{np.mean(q_values):.4f}"
                    )

                    print(
                        f"  Q median = "
                        f"{np.median(q_values):.4f}"
                    )

                    print(
                        f"  Q std    = "
                        f"{np.std(q_values):.4f}"
                    )

                    print(
                        f"  Q p10    = "
                        f"{np.percentile(q_values, 10):.4f}"
                    )

                    print(
                        f"  Q p90    = "
                        f"{np.percentile(q_values, 90):.4f}"
                    )

                    print(
                        f"  Q range  = "
                        f"{np.min(q_values):.4f} - "
                        f"{np.max(q_values):.4f}"
                    )

                    print(
                        f"  accepted = "
                        f"{len(q_values)}/"
                        f"{N_SAMPLES}"
                    )

                else:

                    print(
                        "  [WARN] No valid samples "
                        "for this condition."
                    )

        print()
        print(
            "============================================"
        )

        print(
            " CALIBRATION COMPLETE"
        )

        print(
            "============================================"
        )

        print(
            f"CSV saved to:\n{CSV_PATH}"
        )

    except KeyboardInterrupt:

        print(
            "\n[STOP] Interrupted by user."
        )

    finally:

        if env is not None:

            try:
                env.destroy_node()

            except Exception as exc:
                print(
                    f"[WARN] Environment shutdown: "
                    f"{exc}"
                )

        if rclpy.ok():

            try:
                rclpy.shutdown()

            except Exception:
                pass


if __name__ == "__main__":
    main()
