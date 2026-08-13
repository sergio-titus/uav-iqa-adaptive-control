#!/usr/bin/env python3

import argparse
import time
from pathlib import Path

import numpy as np
import rclpy
import torch

from controllers.fixed_altitude import FixedAltitudeController
from controllers.pid_controller import PIDQualityController
from evaluation.flight_logger import FlightLogger
from rl.reward import compute_reward
from rl.train_ddqn import QNetwork
from rl.train_ppo import ActorCritic
from rl.uav_lar_iqa_env import UAVLARIQAEnv


ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# WAIT FOR LIVE QUALITY
# ============================================================

def wait_for_quality(env, timeout_s=60.0):

    print("[MISSION] waiting for fresh LAR-IQA...")

    deadline = time.monotonic() + float(timeout_s)

    while time.monotonic() < deadline:

        rclpy.spin_once(
            env,
            timeout_sec=0.1,
        )

        if (
            env.quality is not None
            and env.quality_is_fresh()
        ):
            print(
                f"[MISSION] LAR-IQA ready: "
                f"Q={env.quality:.4f}"
            )
            return

    raise RuntimeError(
        "No fresh LAR-IQA score received."
    )


# ============================================================
# POLICY LOADERS
# ============================================================

def load_ddqn(
    checkpoint,
    obs_dim,
    n_actions,
    device,
):

    checkpoint = Path(checkpoint)

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    data = torch.load(
        checkpoint,
        map_location=device,
    )

    model = QNetwork(
        obs_dim,
        n_actions,
    ).to(device)

    model.load_state_dict(
        data["policy_state_dict"]
    )

    model.eval()

    return model


def load_ppo(
    checkpoint,
    obs_dim,
    n_actions,
    device,
):

    checkpoint = Path(checkpoint)

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    data = torch.load(
        checkpoint,
        map_location=device,
    )

    model = ActorCritic(
        obs_dim,
        n_actions,
    ).to(device)

    model.load_state_dict(
        data["policy_state_dict"]
    )

    model.eval()

    return model


# ============================================================
# COMMON BASELINE REWARD
# ============================================================

def calculate_common_reward(
    env,
    quality,
    previous_altitude_command,
    previous_speed_command,
):

    altitude_norm = np.clip(
        (
            env.altitude_m
            - env.min_alt
        )
        /
        (
            env.max_alt
            - env.min_alt
        ),
        0.0,
        1.0,
    )

    speed_norm = np.clip(
        (
            env.ground_speed_mps
            - env.min_speed
        )
        /
        (
            env.max_speed
            - env.min_speed
        ),
        0.0,
        1.0,
    )

    altitude_change = (
        abs(
            env.commanded_altitude_m
            - previous_altitude_command
        )
        /
        max(
            env.alt_step,
            1e-6,
        )
    )

    speed_change = (
        abs(
            env.commanded_speed_mps
            - previous_speed_command
        )
        /
        max(
            env.speed_step,
            1e-6,
        )
    )

    action_change = (
        altitude_change
        + speed_change
    ) / 2.0

    return compute_reward(
        quality=float(quality),
        quality_target=env.quality_target,
        altitude_norm=float(
            altitude_norm
        ),
        speed_norm=float(
            speed_norm
        ),
        action_change=float(
            action_change
        ),
        quality_weight=(
            env.reward_quality_weight
        ),
        low_quality_weight=(
            env.reward_low_quality_weight
        ),
        altitude_weight=(
            env.reward_altitude_weight
        ),
        speed_weight=(
            env.reward_speed_weight
        ),
        action_change_weight=(
            env.reward_action_change_weight
        ),
    )


# ============================================================
# HELD-OUT ROUTE COMPLETION
# ============================================================

def mission_complete(env):
    """
    Held-out mission ends when the final QGC waypoint
    is reached in single-route mode.
    """

    if env.route is None:
        return False

    nav = env.route.command(
        env.north_m,
        env.east_m,
    )

    return bool(
        nav["route_complete"]
    )

# ============================================================
# LOG INFO
# ============================================================

def build_info(
    env,
    step,
    reward,
    action,
):

    q = (
        env.quality
        if env.quality is not None
        else env.quality_target
    )

    nav = env.route.command(
        env.north_m,
        env.east_m,
    )

    return {
        "episode":
            0,

        "step":
            int(step),

        "quality":
            float(q),

        "quality_target":
            float(
                env.quality_target
            ),

        "quality_age_s":
            float(
                env.quality_age_s()
            ),

        "quality_fresh":
            bool(
                env.quality_is_fresh()
            ),

        "reward":
            float(reward),

        "action":
            (
                int(action)
                if action is not None
                else None
            ),

        "altitude_m":
            float(
                env.altitude_m
            ),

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
            float(
                env.wind_mps
            ),

        "wind_burst":
            bool(
                env.wind_burst
            ),

        "route_index":
            int(
                nav["route_index"]
            ),

        "route_direction":
            int(
                nav["route_direction"]
            ),

        "turnaround_count":
            int(
                nav["turnaround_count"]
            ),

        "distance_to_waypoint_m":
            float(
                nav["distance_m"]
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Held-out QGC mission evaluation "
            "for Fixed, PID, DDQN and PPO."
        )
    )

    parser.add_argument(
        "--controller",
        required=True,
        choices=[
            "fixed",
            "pid",
            "ddqn",
            "ppo",
        ],
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--max_time_s",
        type=float,
        default=1800.0,
        help=(
            "Safety timeout for one mission."
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # DEVICE
    # ========================================================

    if args.device is None:

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    else:

        device = torch.device(
            args.device
        )

    # ========================================================
    # ROS / ENV
    # ========================================================

    rclpy.init()

    env = UAVLARIQAEnv()

    # --------------------------------------------------------
    # IMPORTANT:
    # Disable ping-pong for this held-out mission.
    # --------------------------------------------------------

    if env.route is not None:
        env.route.set_mode("single")
        env.route.reset(
            physical_reset=True
        )

    # ========================================================
    # OUTPUT
    # ========================================================

    if args.output is None:

        output_path = (
            ROOT
            / "evaluation"
            / "results"
            / (
                f"heldout_"
                f"{args.controller}.csv"
            )
        )

    else:

        output_path = Path(
            args.output
        )

    logger = FlightLogger(
        controller=(
            f"heldout_{args.controller}"
        ),
        output_path=output_path,
    )

    # ========================================================
    # CONTROLLER
    # ========================================================

    controller = None
    policy = None

    if args.controller == "fixed":

        controller = (
            FixedAltitudeController(
                altitude_m=25.0,
                speed_mps=4.0,
            )
        )

    elif args.controller == "pid":

        controller = (
            PIDQualityController(
                quality_target=(
                    env.quality_target
                ),
                kp=8.0,
                ki=0.0,
                kd=1.0,
                min_altitude_m=(
                    env.min_alt
                ),
                max_altitude_m=(
                    env.max_alt
                ),
                min_speed_mps=(
                    env.min_speed
                ),
                max_speed_mps=(
                    env.max_speed
                ),
                altitude_step_limit_m=2.0,
                integral_limit=0.20,
            )
        )

    elif args.controller == "ddqn":

        if args.checkpoint is None:
            raise ValueError(
                "--checkpoint required "
                "for DDQN."
            )

        policy = load_ddqn(
            args.checkpoint,
            env.obs_dim,
            env.n_actions,
            device,
        )

    elif args.controller == "ppo":

        if args.checkpoint is None:
            raise ValueError(
                "--checkpoint required "
                "for PPO."
            )

        policy = load_ppo(
            args.checkpoint,
            env.obs_dim,
            env.n_actions,
            device,
        )

    # ========================================================
    # HEADER
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        " HELD-OUT QGC MISSION"
    )
    print(
        "========================================"
    )
    print(
        f"Controller : "
        f"{args.controller.upper()}"
    )
    print(
        f"Waypoints  : "
        f"{len(env.route_waypoints)}"
    )
    print(
        f"Q target   : "
        f"{env.quality_target}"
    )
    print(
        f"Output     : "
        f"{output_path}"
    )
    print(
        "Mission    : first -> last -> STOP"
    )
    print(
        "========================================"
    )
    print()

    # ========================================================
    # START
    # ========================================================

    env.start_flight()

    wait_for_quality(
        env
    )

    if controller is not None:
        controller.reset()

    obs = env.reset()

    start_time = (
        time.monotonic()
    )

    last_quality_time = None
    last_pid_update = (
        time.monotonic()
    )

    step = 0

    # ========================================================
    # MISSION LOOP
    # ========================================================

    try:

        while True:

            elapsed = (
                time.monotonic()
                - start_time
            )

            if elapsed > args.max_time_s:

                print(
                    "[MISSION] safety timeout reached."
                )

                break

            previous_altitude_command = (
                env.commanded_altitude_m
            )

            previous_speed_command = (
                env.commanded_speed_mps
            )

            action = None

            # =================================================
            # FIXED
            # =================================================

            if args.controller == "fixed":

                q = (
                    env.quality
                    if env.quality is not None
                    else env.quality_target
                )

                command = controller.update(
                    quality=q,
                    altitude_m=(
                        env.altitude_m
                    ),
                    speed_mps=(
                        env.ground_speed_mps
                    ),
                    dt=env.step_dt,
                )

                env.commanded_altitude_m = (
                    command[
                        "target_altitude_m"
                    ]
                )

                env.commanded_speed_mps = (
                    command[
                        "target_speed_mps"
                    ]
                )

                time.sleep(
                    env.step_dt
                )

                rclpy.spin_once(
                    env,
                    timeout_sec=0.0,
                )

                reward = (
                    calculate_common_reward(
                        env,
                        q,
                        previous_altitude_command,
                        previous_speed_command,
                    )
                )

                obs = env._observation()

            # =================================================
            # PID
            # =================================================

            elif args.controller == "pid":

                rclpy.spin_once(
                    env,
                    timeout_sec=0.0,
                )

                q = (
                    env.quality
                    if env.quality is not None
                    else env.quality_target
                )

                new_quality = (
                    env.quality_time
                    is not None
                    and
                    env.quality_time
                    != last_quality_time
                )

                if (
                    new_quality
                    and
                    env.quality_is_fresh()
                ):

                    now = (
                        time.monotonic()
                    )

                    dt = max(
                        now
                        - last_pid_update,
                        1e-3,
                    )

                    command = (
                        controller.update(
                            quality=q,
                            altitude_m=(
                                env.commanded_altitude_m
                            ),
                            speed_mps=(
                                env.commanded_speed_mps
                            ),
                            dt=dt,
                        )
                    )

                    env.commanded_altitude_m = (
                        command[
                            "target_altitude_m"
                        ]
                    )

                    env.commanded_speed_mps = (
                        command[
                            "target_speed_mps"
                        ]
                    )

                    last_pid_update = now
                    last_quality_time = (
                        env.quality_time
                    )

                time.sleep(
                    env.step_dt
                )

                rclpy.spin_once(
                    env,
                    timeout_sec=0.0,
                )

                reward = (
                    calculate_common_reward(
                        env,
                        q,
                        previous_altitude_command,
                        previous_speed_command,
                    )
                )

                obs = env._observation()

            # =================================================
            # DDQN
            # =================================================

            elif args.controller == "ddqn":

                obs_tensor = (
                    torch.tensor(
                        obs,
                        dtype=torch.float32,
                        device=device,
                    )
                    .unsqueeze(0)
                )

                with torch.no_grad():

                    q_values = policy(
                        obs_tensor
                    )

                    action = int(
                        torch.argmax(
                            q_values,
                            dim=1,
                        ).item()
                    )

                (
                    obs,
                    reward,
                    _,
                    _,
                ) = env.step(
                    action
                )

            # =================================================
            # PPO
            # =================================================

            elif args.controller == "ppo":

                obs_tensor = (
                    torch.tensor(
                        obs,
                        dtype=torch.float32,
                        device=device,
                    )
                    .unsqueeze(0)
                )

                with torch.no_grad():

                    logits, _ = policy(
                        obs_tensor
                    )

                    action = int(
                        torch.argmax(
                            logits,
                            dim=1,
                        ).item()
                    )

                (
                    obs,
                    reward,
                    _,
                    _,
                ) = env.step(
                    action
                )

            # =================================================
            # LOG
            # =================================================

            info = build_info(
                env,
                step=step,
                reward=reward,
                action=action,
            )

            logger.log(
                info
            )

            print(
                f"t={elapsed:7.1f}s | "
                f"step={step:04d} | "
                f"Q={info['quality']:.4f} | "
                f"h={info['altitude_m']:.1f}m | "
                f"v={info['ground_speed_mps']:.1f}m/s | "
                f"WP={info['route_index']}/"
                f"{len(env.route_waypoints)-1} | "
                f"d={info['distance_to_waypoint_m']:.1f}m"
            )

            # =================================================
            # COMPLETION
            # =================================================

            if mission_complete(
                env
            ):

                print()
                print(
                    "[MISSION] final waypoint reached."
                )

                break

            step += 1

    except KeyboardInterrupt:

        print(
            "\n[MISSION] interrupted."
        )

    finally:

        logger.close()

        env.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    total_time = (
        time.monotonic()
        - start_time
    )

    print()
    print(
        "========================================"
    )
    print(
        " MISSION FINISHED"
    )
    print(
        "========================================"
    )
    print(
        f"Controller   : "
        f"{args.controller.upper()}"
    )
    print(
        f"Mission time : "
        f"{total_time:.2f} s"
    )
    print(
        f"Log          : "
        f"{output_path}"
    )


if __name__ == "__main__":
    main()
