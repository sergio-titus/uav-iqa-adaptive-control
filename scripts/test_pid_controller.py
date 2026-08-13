#!/usr/bin/env python3

import time
from pathlib import Path

import rclpy

from rl.uav_lar_iqa_env import UAVLARIQAEnv
from controllers.pid_controller import PIDQualityController
from evaluation.flight_logger import FlightLogger


OUTPUT = Path(
    "evaluation/results/pid_test.csv"
)


def main():

    rclpy.init()

    env = UAVLARIQAEnv()

    controller = PIDQualityController(
        quality_target=0.65,

        kp=8.0,
        ki=0.0,
        kd=1.0,

        min_altitude_m=15.0,
        max_altitude_m=60.0,

        min_speed_mps=1.0,
        max_speed_mps=10.0,

        altitude_step_limit_m=2.0,
        integral_limit=0.20,
    )

    logger = FlightLogger(
        controller="pid",
        output_path=OUTPUT,
    )

    print()
    print("========================================")
    print(" PID QUALITY-CONTROL FLIGHT TEST")
    print("========================================")
    print("Q target : 0.65")
    print("Kp       : 8.0")
    print("Ki       : 0.0")
    print("Kd       : 1.0")
    print("Altitude : 15–60 m")
    print("Log      :", OUTPUT)
    print("========================================")
    print()

    print("[TEST] starting flight...")

    env.start_flight()

    controller.reset()

    start = time.monotonic()
    last_pid_update = time.monotonic()

    # Avoid repeatedly reacting to the same slow CPU IQA sample.
    last_quality_time = None

    try:

        while time.monotonic() - start < 60.0:

            rclpy.spin_once(
                env,
                timeout_sec=0.1,
            )

            q = (
                env.quality
                if env.quality is not None
                else env.quality_target
            )

            quality_age = env.quality_age_s()
            quality_fresh = env.quality_is_fresh()

            # ------------------------------------------------
            # PID acts ONLY when a NEW fresh LAR-IQA sample
            # arrives.
            #
            # This prevents the slow CPU from applying the same
            # quality error multiple times.
            # ------------------------------------------------

            new_quality = (
                env.quality_time is not None
                and env.quality_time != last_quality_time
            )

            pid_output = 0.0
            quality_error = (
                env.quality_target - q
            )

            if new_quality and quality_fresh:

                now = time.monotonic()

                dt = max(
                    now - last_pid_update,
                    1e-3,
                )

                command = controller.update(
                    quality=q,
                    altitude_m=env.commanded_altitude_m,
                    speed_mps=env.commanded_speed_mps,
                    dt=dt,
                )

                env.commanded_altitude_m = (
                    command["target_altitude_m"]
                )

                env.commanded_speed_mps = (
                    command["target_speed_mps"]
                )

                pid_output = float(
                    command["pid_output"]
                )

                quality_error = float(
                    command["quality_error"]
                )

                last_pid_update = now
                last_quality_time = env.quality_time

            nav = env.route.command(
                env.north_m,
                env.east_m,
            )

            info = {
                "quality": float(q),

                "quality_age_s":
                    float(quality_age),

                "quality_fresh":
                    bool(quality_fresh),

                "altitude_m":
                    float(env.altitude_m),

                "commanded_altitude_m":
                    float(
                        env.commanded_altitude_m
                    ),

                "ground_speed_mps":
                    float(
                        env.ground_speed_mps
                    ),

                "commanded_speed_mps":
                    float(
                        env.commanded_speed_mps
                    ),

                "wind_mps":
                    float(env.wind_mps),

                "wind_burst":
                    bool(env.wind_burst),

                "route_index":
                    int(nav["route_index"]),

                "distance_to_waypoint_m":
                    float(nav["distance_m"]),
            }

            logger.log(info)

            age_text = (
                f"{quality_age:.2f}"
                if quality_age != float("inf")
                else "inf"
            )

            update_flag = (
                "UPDATE"
                if new_quality and quality_fresh
                else "HOLD"
            )

            print(
                f"Q={q:.4f} | "
                f"e={quality_error:+.4f} | "
                f"{update_flag} | "
                f"age={age_text}s | "
                f"PID={pid_output:+.3f} | "
                f"alt={env.altitude_m:.1f}->"
                f"{env.commanded_altitude_m:.1f} | "
                f"v={env.ground_speed_mps:.1f}->"
                f"{env.commanded_speed_mps:.1f} | "
                f"route={nav['route_index']}/"
                f"{len(env.route_waypoints)-1} | "
                f"d={nav['distance_m']:.1f}m"
            )

            time.sleep(env.step_dt)

    except KeyboardInterrupt:

        print("\n[TEST] interrupted")

    finally:

        logger.close()

        print("[TEST] finished")

        env.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
