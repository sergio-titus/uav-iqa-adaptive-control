#!/usr/bin/env python3

import time
from pathlib import Path

import rclpy

from rl.uav_lar_iqa_env import UAVLARIQAEnv
from controllers.fixed_altitude import FixedAltitudeController
from evaluation.flight_logger import FlightLogger


OUTPUT = Path(
    "evaluation/results/fixed_altitude_test.csv"
)


def main():

    rclpy.init()

    env = UAVLARIQAEnv()

    controller = FixedAltitudeController(
        altitude_m=25.0,
        speed_mps=4.0,
    )

    logger = FlightLogger(
        controller="fixed_altitude",
        output_path=OUTPUT,
    )

    print()
    print("========================================")
    print(" FIXED ALTITUDE FLIGHT TEST")
    print("========================================")
    print("Altitude : 25.0 m")
    print("Speed    : 4.0 m/s")
    print("Q target : 0.65")
    print("Log      :", OUTPUT)
    print("========================================")
    print()

    print("[TEST] starting flight...")

    env.start_flight()

    controller.reset()

    start = time.monotonic()

    try:

        while time.monotonic() - start < 30.0:

            rclpy.spin_once(
                env,
                timeout_sec=0.1,
            )

            q = (
                env.quality
                if env.quality is not None
                else env.quality_target
            )

            command = controller.update(
                quality=q,
                altitude_m=env.altitude_m,
                speed_mps=env.ground_speed_mps,
                dt=env.step_dt,
            )

            env.commanded_altitude_m = (
                command["target_altitude_m"]
            )

            env.commanded_speed_mps = (
                command["target_speed_mps"]
            )

            nav = env.route.command(
                env.north_m,
                env.east_m,
            )

            quality_age = env.quality_age_s()

            info = {
                "quality": float(q),
                "quality_age_s": float(quality_age),
                "quality_fresh": bool(
                    env.quality_is_fresh()
                ),
                "altitude_m": float(
                    env.altitude_m
                ),
                "commanded_altitude_m": float(
                    env.commanded_altitude_m
                ),
                "ground_speed_mps": float(
                    env.ground_speed_mps
                ),
                "commanded_speed_mps": float(
                    env.commanded_speed_mps
                ),
                "wind_mps": float(
                    env.wind_mps
                ),
                "wind_burst": bool(
                    env.wind_burst
                ),
                "route_index": int(
                    nav["route_index"]
                ),
                "distance_to_waypoint_m": float(
                    nav["distance_m"]
                ),
            }

            logger.log(info)

            age_text = (
                f"{quality_age:.2f}"
                if quality_age != float("inf")
                else "inf"
            )

            print(
                f"Q={q:.4f} | "
                f"age={age_text}s | "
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
