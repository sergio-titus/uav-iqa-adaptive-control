#!/usr/bin/env python3

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import torch
import yaml


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# PROJECT IMPORTS
# ============================================================

from controllers.fixed_altitude import FixedAltitudeController
from controllers.pid_controller import PIDQualityController

from evaluation.flight_logger import FlightLogger

from rl.reward import compute_reward
from rl.train_ddqn import QNetwork
from rl.train_ppo import ActorCritic
from rl.uav_iqa_env import UAVIQAEnv


# ============================================================
# CONTROL CONFIG
# ============================================================

CONTROL_CONFIG = (
    ROOT
    / "configs"
    / "control.yaml"
)


def load_control_config():

    if not CONTROL_CONFIG.exists():

        raise FileNotFoundError(
            f"Control config not found: "
            f"{CONTROL_CONFIG}"
        )

    with open(
        CONTROL_CONFIG,
        "r",
    ) as f:

        cfg = yaml.safe_load(f)

    return cfg


# ============================================================
# WAIT FOR REAL LAR-IQA
# ============================================================

def wait_for_quality(
    env,
    timeout_s=60.0,
):

    print(
        "[EVAL] waiting for fresh LAR-IQA..."
    )

    deadline = (
        time.monotonic()
        + float(timeout_s)
    )

    while (
        time.monotonic()
        < deadline
    ):

        # Environment already has a continuous ROS executor.
        # We simply wait for the asynchronous IQA subscriber.
        if (
            env.quality is not None
            and env.quality_is_fresh()
        ):

            print(
                f"[EVAL] LAR-IQA ready: "
                f"Q={env.quality:.4f}"
            )

            return

        time.sleep(
            0.10
        )

    raise RuntimeError(
        "No fresh LAR-IQA score received."
    )


# ============================================================
# LOAD DDQN
# ============================================================

def load_ddqn(
    checkpoint,
    obs_dim,
    n_actions,
    device,
):

    checkpoint = Path(
        checkpoint
    ).expanduser().resolve()

    if not checkpoint.exists():

        raise FileNotFoundError(
            checkpoint
        )

    data = torch.load(
        checkpoint,
        map_location=device,
    )

    model = QNetwork(
        obs_dim,
        n_actions,
    ).to(device)

    model.load_state_dict(
        data[
            "policy_state_dict"
        ]
    )

    model.eval()

    print(
        "[DDQN] loaded:",
        checkpoint,
    )

    return model


# ============================================================
# LOAD PPO
# ============================================================

def load_ppo(
    checkpoint,
    obs_dim,
    n_actions,
    device,
):

    checkpoint = Path(
        checkpoint
    ).expanduser().resolve()

    if not checkpoint.exists():

        raise FileNotFoundError(
            checkpoint
        )

    data = torch.load(
        checkpoint,
        map_location=device,
    )

    model = ActorCritic(
        obs_dim,
        n_actions,
    ).to(device)

    model.load_state_dict(
        data[
            "policy_state_dict"
        ]
    )

    model.eval()

    print(
        "[PPO] loaded:",
        checkpoint,
    )

    return model


# ============================================================
# COMMON REWARD FOR NON-RL BASELINES
# ============================================================

def calculate_common_reward(
    env,
    quality,
    previous_altitude_command,
    previous_speed_command,
):

    altitude_norm = (
        (
            env.altitude_m
            - env.min_alt
        )
        /
        max(
            env.max_alt
            - env.min_alt,
            1e-6,
        )
    )

    altitude_norm = float(
        np.clip(
            altitude_norm,
            0.0,
            1.0,
        )
    )

    speed_norm = (
        (
            env.ground_speed_mps
            - env.min_speed
        )
        /
        max(
            env.max_speed
            - env.min_speed,
            1e-6,
        )
    )

    speed_norm = float(
        np.clip(
            speed_norm,
            0.0,
            1.0,
        )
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

    reward = compute_reward(
        quality=quality,

        quality_target=(
            env.quality_target
        ),

        altitude_norm=(
            altitude_norm
        ),

        speed_norm=(
            speed_norm
        ),

        action_change=(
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

    return float(
        reward
    )


# ============================================================
# BUILD LOG INFO
# ============================================================

def build_info(
    env,
    episode,
    step,
    reward,
    action=None,
):

    q = (
        env.quality
        if env.quality is not None
        else env.quality_target
    )

    # Logging must never advance the physical route.
    # route.command() is reserved for the navigation heartbeat.
    nav = env.route.status(
        env.north_m,
        env.east_m,
    )

    return {
        "episode":
            int(episode),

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
                nav[
                    "route_index"
                ]
            ),

        "route_direction":
            int(
                nav[
                    "route_direction"
                ]
            ),

        "turnaround_count":
            int(
                nav[
                    "turnaround_count"
                ]
            ),

        "distance_to_waypoint_m":
            float(
                nav[
                    "distance_m"
                ]
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Unified controller evaluation for "
            "Fixed, PID, DDQN and PPO."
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
        "--episodes",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "Required for DDQN/PPO."
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    parser.add_argument(
        "--device",
        default=None,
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
    # LOAD CONTROL CONFIG
    # ========================================================

    control_cfg = (
        load_control_config()
    )

    pid_cfg = (
        control_cfg[
            "pid"
        ]
    )

    # ========================================================
    # ROS + ENVIRONMENT
    # ========================================================

    rclpy.init()

    env = UAVIQAEnv()

    # ========================================================
    # FINAL EVALUATION INITIAL CONDITIONS
    # ========================================================
    #
    # Training starts at 15 m / 4 m/s.
    # Final controller evaluation intentionally starts all
    # controllers from the same 25 m / 4 m/s condition.
    #
    # Keep this override local to evaluation so that the
    # frozen RL training configuration is not modified.
    # ========================================================

    evaluation_start_alt = 25.0
    evaluation_start_speed = 4.0

    env.start_alt = evaluation_start_alt
    env.start_speed = evaluation_start_speed

    # ========================================================
    # OUTPUT
    # ========================================================

    if args.output is None:

        output_path = (
            ROOT
            / "evaluation"
            / "results"
            / (
                f"{args.controller}"
                f"_evaluation.csv"
            )
        )

    else:

        output_path = (
            Path(
                args.output
            )
            .expanduser()
            .resolve()
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = FlightLogger(
        controller=args.controller,
        output_path=output_path,
    )

    # ========================================================
    # CONTROLLER / POLICY
    # ========================================================

    controller = None
    policy = None

    # --------------------------------------------------------
    # FIXED
    # --------------------------------------------------------

    if args.controller == "fixed":

        controller = (
            FixedAltitudeController(
                altitude_m=(
                    env.start_alt
                ),

                speed_mps=(
                    env.start_speed
                ),
            )
        )

    # --------------------------------------------------------
    # PID
    # --------------------------------------------------------

    elif args.controller == "pid":

        controller = (
            PIDQualityController(
                quality_target=(
                    env.quality_target
                ),

                kp=float(
                    pid_cfg[
                        "kp"
                    ]
                ),

                ki=float(
                    pid_cfg[
                        "ki"
                    ]
                ),

                kd=float(
                    pid_cfg[
                        "kd"
                    ]
                ),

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

                # EXACT SAME CONTROL AUTHORITY
                # AS DDQN / PPO
                altitude_step_limit_m=(
                    env.alt_step
                ),

                speed_step_limit_mps=(
                    env.speed_step
                ),

                integral_limit=float(
                    pid_cfg.get(
                        "integral_limit",
                        0.20,
                    )
                ),

                output_limit=1.0,
            )
        )

    # --------------------------------------------------------
    # DDQN
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # PPO
    # --------------------------------------------------------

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
        "=" * 60
    )

    print(
        " FINAL CONTROLLER EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        f"Controller     : "
        f"{args.controller.upper()}"
    )

    print(
        f"Episodes       : "
        f"{args.episodes}"
    )

    print(
        f"Steps/episode  : "
        f"{args.steps}"
    )

    print(
        f"Q target       : "
        f"{env.quality_target}"
    )

    print(
        f"Altitude       : "
        f"{env.min_alt:.0f}-"
        f"{env.max_alt:.0f} m"
    )

    print(
        f"Speed          : "
        f"{env.min_speed:.0f}-"
        f"{env.max_speed:.0f} m/s"
    )

    print(
        f"Initial state  : "
        f"{env.start_alt:.1f} m / "
        f"{env.start_speed:.1f} m/s"
    )

    print(
        f"Altitude step  : "
        f"{env.alt_step:.1f} m"
    )

    print(
        f"Speed step     : "
        f"{env.speed_step:.1f} m/s"
    )

    print(
        f"Device         : "
        f"{device}"
    )

    print(
        f"Output         : "
        f"{output_path}"
    )

    print(
        "Route          : "
        "continuous bidirectional QGC mission"
    )

    if (
        args.controller
        == "pid"
    ):

        print(
            f"PID gains      : "
            f"Kp={pid_cfg['kp']} | "
            f"Ki={pid_cfg['ki']} | "
            f"Kd={pid_cfg['kd']}"
        )

        print(
            f"Integral limit : "
            f"{pid_cfg.get('integral_limit', 0.20)}"
        )

    if (
        args.controller
        in {
            "ddqn",
            "ppo",
        }
    ):

        print(
            f"Checkpoint     : "
            f"{Path(args.checkpoint).expanduser().resolve()}"
        )

        print(
            "Policy mode    : "
            "deterministic"
        )

    print(
        "=" * 60
    )

    print()

    # ========================================================
    # START FLIGHT ONCE
    # ========================================================

    env.start_flight()

    # Explicitly restore the common evaluation
    # starting supervisory command.
    env.commanded_altitude_m = (
        env.start_alt
    )

    env.commanded_speed_mps = (
        env.start_speed
    )

    wait_for_quality(
        env
    )

    if (
        controller is not None
        and hasattr(
            controller,
            "reset",
        )
    ):

        controller.reset()

    last_quality_time = None

    last_pid_update = (
        time.monotonic()
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    try:

        for episode in range(
            int(
                args.episodes
            )
        ):

            print()
            print(
                f"===== EPISODE "
                f"{episode + 1}/"
                f"{args.episodes} ====="
            )

            # -----------------------------------------------
            # Episode boundary only.
            #
            # The world / route remain continuous.
            # Environment conditions naturally vary during
            # the same mission.
            # -----------------------------------------------

            obs = env.reset()

            for step in range(
                int(
                    args.steps
                )
            ):

                previous_altitude_command = (
                    env.commanded_altitude_m
                )

                previous_speed_command = (
                    env.commanded_speed_mps
                )

                action = None

                # ============================================
                # FIXED BASELINE
                # ============================================

                if (
                    args.controller
                    == "fixed"
                ):

                    q = (
                        env.quality
                        if env.quality is not None
                        else env.quality_target
                    )

                    command = (
                        controller.update(
                            quality=q,

                            altitude_m=(
                                env.altitude_m
                            ),

                            speed_mps=(
                                env.ground_speed_mps
                            ),

                            dt=(
                                env.step_dt
                            ),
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

                    time.sleep(
                        env.step_dt
                    )

                    reward = (
                        calculate_common_reward(
                            env,
                            q,

                            previous_altitude_command,
                            previous_speed_command,
                        )
                    )

                    obs = (
                        env._observation()
                    )

                # ============================================
                # PID
                # ============================================

                elif (
                    args.controller
                    == "pid"
                ):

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

                        last_pid_update = (
                            now
                        )

                        last_quality_time = (
                            env.quality_time
                        )

                    time.sleep(
                        env.step_dt
                    )

                    reward = (
                        calculate_common_reward(
                            env,
                            q,

                            previous_altitude_command,
                            previous_speed_command,
                        )
                    )

                    obs = (
                        env._observation()
                    )

                # ============================================
                # DDQN
                # ============================================

                elif (
                    args.controller
                    == "ddqn"
                ):

                    obs_tensor = (
                        torch.tensor(
                            obs,
                            dtype=torch.float32,
                            device=device,
                        )
                        .unsqueeze(0)
                    )

                    with torch.no_grad():

                        q_values = (
                            policy(
                                obs_tensor
                            )
                        )

                        # Deterministic greedy evaluation.
                        # Equivalent to epsilon = 0.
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

                # ============================================
                # PPO
                # ============================================

                elif (
                    args.controller
                    == "ppo"
                ):

                    obs_tensor = (
                        torch.tensor(
                            obs,
                            dtype=torch.float32,
                            device=device,
                        )
                        .unsqueeze(0)
                    )

                    with torch.no_grad():

                        logits, _ = (
                            policy(
                                obs_tensor
                            )
                        )

                        # Deterministic PPO evaluation.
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

                # ============================================
                # COMMON LOGGING
                # ============================================

                info = build_info(
                    env,
                    episode=episode,
                    step=step,
                    reward=reward,
                    action=action,
                )

                logger.log(
                    info
                )

                print(
                    f"Ep={episode:03d} | "
                    f"step={step:02d} | "
                    f"Q={info['quality']:.4f} | "
                    f"h={info['altitude_m']:.1f}m | "
                    f"hcmd={info['commanded_altitude_m']:.1f}m | "
                    f"v={info['ground_speed_mps']:.1f}m/s | "
                    f"vcmd={info['commanded_speed_mps']:.1f}m/s | "
                    f"R={reward:.3f} | "
                    f"route={info['route_index']} | "
                    f"dir={info['route_direction']:+d}"
                )

    except KeyboardInterrupt:

        print()
        print(
            "[EVAL] interrupted."
        )

    finally:

        logger.close()

        env.destroy_node()

        if rclpy.ok():

            rclpy.shutdown()

    print()
    print(
        "[EVAL] complete."
    )


if __name__ == "__main__":
    main()
