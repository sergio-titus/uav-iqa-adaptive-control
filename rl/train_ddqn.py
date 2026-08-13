#!/usr/bin/env python3

import argparse
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from torch.utils.tensorboard import SummaryWriter

from rl.uav_lar_iqa_env import UAVLARIQAEnv


ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# Q NETWORK
# ============================================================

class QNetwork(nn.Module):

    def __init__(
        self,
        obs_dim,
        n_actions,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(
                128,
                n_actions,
            ),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# REPLAY BUFFER
# ============================================================

class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = deque(
            maxlen=int(capacity)
        )

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
    ):
        self.buffer.append(
            (
                np.asarray(
                    obs,
                    dtype=np.float32,
                ),
                int(action),
                float(reward),
                np.asarray(
                    next_obs,
                    dtype=np.float32,
                ),
                float(done),
            )
        )

    def sample(self, batch_size):

        batch = random.sample(
            self.buffer,
            int(batch_size),
        )

        obs, actions, rewards, next_obs, dones = zip(
            *batch
        )

        return (
            np.asarray(
                obs,
                dtype=np.float32,
            ),
            np.asarray(
                actions,
                dtype=np.int64,
            ),
            np.asarray(
                rewards,
                dtype=np.float32,
            ),
            np.asarray(
                next_obs,
                dtype=np.float32,
            ),
            np.asarray(
                dones,
                dtype=np.float32,
            ),
        )

    def __len__(self):
        return len(self.buffer)


# ============================================================
# EPSILON SCHEDULE
# ============================================================

def epsilon_by_step(
    global_step,
    epsilon_start,
    epsilon_end,
    decay_steps,
):

    fraction = min(
        1.0,
        float(global_step)
        / max(
            1.0,
            float(decay_steps),
        ),
    )

    return (
        float(epsilon_start)
        + fraction
        * (
            float(epsilon_end)
            - float(epsilon_start)
        )
    )


# ============================================================
# WAIT FOR LIVE LAR-IQA
# ============================================================

def wait_for_quality(
    env,
    timeout_s=60.0,
):
    """
    Do not start RL training using the neutral Q=0.65
    fallback.

    Training begins only after at least one real LAR-IQA
    score has been received.
    """

    print(
        "[DDQN] waiting for live LAR-IQA..."
    )

    deadline = (
        time.monotonic()
        + float(timeout_s)
    )

    while (
        time.monotonic()
        < deadline
    ):

        rclpy.spin_once(
            env,
            timeout_sec=0.1,
        )

        if (
            env.quality is not None
            and env.quality_is_fresh()
        ):

            print(
                f"[DDQN] LAR-IQA ready: "
                f"Q={env.quality:.4f}"
            )

            return

    raise RuntimeError(
        "No fresh LAR-IQA score received "
        "before DDQN training."
    )


# ============================================================
# TRAIN
# ============================================================

def train(args):

    # --------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------

    config_path = (
        ROOT
        / "configs"
        / "training.yaml"
    )

    with open(
        config_path,
        "r",
    ) as f:

        cfg = yaml.safe_load(f)

    training_cfg = cfg["training"]
    ddqn_cfg = cfg["ddqn"]

    # --------------------------------------------------------
    # REPRODUCIBILITY
    # --------------------------------------------------------

    seed = int(args.seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[DDQN] device: {device}"
    )

    # --------------------------------------------------------
    # ENVIRONMENT
    # --------------------------------------------------------

    rclpy.init()

    env = UAVLARIQAEnv()

    obs_dim = int(
        env.obs_dim
    )

    n_actions = int(
        env.n_actions
    )

    # --------------------------------------------------------
    # TRAINING PARAMETERS
    # --------------------------------------------------------

    episodes = (
        int(args.episodes)
        if args.episodes is not None
        else int(
            training_cfg["episodes"]
        )
    )

    steps_per_episode = int(
        training_cfg[
            "steps_per_episode"
        ]
    )

    gamma = float(
        training_cfg["gamma"]
    )

    learning_rate = float(
        ddqn_cfg["learning_rate"]
    )

    batch_size = int(
        ddqn_cfg["batch_size"]
    )

    replay_size = int(
        ddqn_cfg["replay_size"]
    )

    warmup_steps = int(
        ddqn_cfg["warmup_steps"]
    )

    epsilon_start = float(
        ddqn_cfg["epsilon_start"]
    )

    epsilon_end = float(
        ddqn_cfg["epsilon_end"]
    )

    epsilon_decay_steps = int(
        ddqn_cfg[
            "epsilon_decay_steps"
        ]
    )

    target_update_steps = int(
        ddqn_cfg[
            "target_update_steps"
        ]
    )

    # --------------------------------------------------------
    # NETWORKS
    # --------------------------------------------------------

    policy_net = QNetwork(
        obs_dim,
        n_actions,
    ).to(device)

    target_net = QNetwork(
        obs_dim,
        n_actions,
    ).to(device)

    target_net.load_state_dict(
        policy_net.state_dict()
    )

    target_net.eval()

    optimizer = optim.Adam(
        policy_net.parameters(),
        lr=learning_rate,
    )

    replay = ReplayBuffer(
        replay_size
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------------

    run_root = (
        ROOT
        / training_cfg["output"][
            "runs_dir"
        ]
        / "DDQN"
        / f"seed{seed}"
    )

    checkpoint_dir = (
        ROOT
        / training_cfg["output"][
            "checkpoints_dir"
        ]
        / "DDQN"
        / f"seed{seed}"
    )

    timestamp = time.strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = (
        run_root
        / timestamp
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = SummaryWriter(
        log_dir=str(run_dir)
    )

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print()
    print(
        "========================================"
    )
    print(
        " DDQN LAR-IQA TRAINING"
    )
    print(
        "========================================"
    )
    print(
        f"Seed              : {seed}"
    )
    print(
        f"Episodes          : {episodes}"
    )
    print(
        f"Steps / episode   : "
        f"{steps_per_episode}"
    )
    print(
        f"Observation dim   : {obs_dim}"
    )
    print(
        f"Actions           : {n_actions}"
    )
    print(
        f"Quality threshold : "
        f"{env.quality_target}"
    )
    print(
        f"Run directory     : "
        f"{run_dir}"
    )
    print(
        "Physical reset    : NO"
    )
    print(
        "QGC route         : continuous ping-pong"
    )
    print(
        "========================================"
    )
    print()

    # --------------------------------------------------------
    # START UAV ONCE
    # --------------------------------------------------------

    env.start_flight()

    wait_for_quality(
        env,
        timeout_s=60.0,
    )

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    global_step = 0

    best_return = (
        -float("inf")
    )

    recent_returns = deque(
        maxlen=30
    )

    last_loss = 0.0

    # ========================================================
    # EPISODES
    # ========================================================

    try:

        for episode in range(
            episodes
        ):

            # Learning/statistical reset only.
            # UAV and QGC route remain continuous.
            obs = env.reset()

            episode_return = 0.0

            quality_values = []
            altitude_values = []
            speed_values = []
            wind_values = []
            reward_values = []

            acceptable_count = 0
            efficient_region_count = 0
            fresh_quality_count = 0

            initial_turnaround_count = (
                env.route.turnaround_count
                if env.route is not None
                else 0
            )

            epsilon = (
                epsilon_by_step(
                    global_step,
                    epsilon_start,
                    epsilon_end,
                    epsilon_decay_steps,
                )
            )

            # =================================================
            # 50-STEP EPISODE
            # =================================================

            for step in range(
                steps_per_episode
            ):

                global_step += 1

                epsilon = (
                    epsilon_by_step(
                        global_step,
                        epsilon_start,
                        epsilon_end,
                        epsilon_decay_steps,
                    )
                )

                # ---------------------------------------------
                # EPSILON-GREEDY ACTION
                # ---------------------------------------------

                if (
                    random.random()
                    < epsilon
                ):

                    action = (
                        random.randrange(
                            n_actions
                        )
                    )

                else:

                    with torch.no_grad():

                        obs_tensor = (
                            torch.tensor(
                                obs,
                                dtype=torch.float32,
                                device=device,
                            )
                            .unsqueeze(0)
                        )

                        q_values = (
                            policy_net(
                                obs_tensor
                            )
                        )

                        action = int(
                            torch.argmax(
                                q_values,
                                dim=1,
                            ).item()
                        )

                # ---------------------------------------------
                # ENVIRONMENT STEP
                # ---------------------------------------------

                (
                    next_obs,
                    reward,
                    done,
                    info,
                ) = env.step(
                    action
                )

                # IMPORTANT:
                # Reward comes directly from the shared
                # environment/reward implementation.
                # Do NOT calculate it again here.

                replay.add(
                    obs,
                    action,
                    reward,
                    next_obs,
                    done,
                )

                obs = next_obs

                episode_return += (
                    float(reward)
                )

                # ---------------------------------------------
                # EPISODE STATISTICS
                # ---------------------------------------------

                quality_values.append(
                    float(
                        info["quality"]
                    )
                )

                altitude_values.append(
                    float(
                        info["altitude_m"]
                    )
                )

                speed_values.append(
                    float(
                        info[
                            "ground_speed_mps"
                        ]
                    )
                )

                wind_values.append(
                    float(
                        info["wind_mps"]
                    )
                )

                reward_values.append(
                    float(reward)
                )

                if info[
                    "quality_acceptable"
                ]:
                    acceptable_count += 1

                if info[
                    "quality_efficient_region"
                ]:
                    efficient_region_count += 1

                if info[
                    "quality_fresh"
                ]:
                    fresh_quality_count += 1

                # =============================================
                # DDQN UPDATE
                # =============================================

                if (
                    len(replay)
                    >= max(
                        batch_size,
                        warmup_steps,
                    )
                ):

                    (
                        b_obs,
                        b_action,
                        b_reward,
                        b_next_obs,
                        b_done,
                    ) = replay.sample(
                        batch_size
                    )

                    obs_tensor = (
                        torch.tensor(
                            b_obs,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                    action_tensor = (
                        torch.tensor(
                            b_action,
                            dtype=torch.int64,
                            device=device,
                        )
                    )

                    reward_tensor = (
                        torch.tensor(
                            b_reward,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                    next_obs_tensor = (
                        torch.tensor(
                            b_next_obs,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                    done_tensor = (
                        torch.tensor(
                            b_done,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                    # -----------------------------------------
                    # CURRENT Q
                    # -----------------------------------------

                    current_q = (
                        policy_net(
                            obs_tensor
                        )
                        .gather(
                            1,
                            action_tensor
                            .unsqueeze(1),
                        )
                        .squeeze(1)
                    )

                    # -----------------------------------------
                    # DOUBLE DQN TARGET
                    # -----------------------------------------

                    with torch.no_grad():

                        next_actions = (
                            policy_net(
                                next_obs_tensor
                            )
                            .argmax(
                                dim=1,
                                keepdim=True,
                            )
                        )

                        next_q = (
                            target_net(
                                next_obs_tensor
                            )
                            .gather(
                                1,
                                next_actions,
                            )
                            .squeeze(1)
                        )

                        target_q = (
                            reward_tensor
                            + gamma
                            * (
                                1.0
                                - done_tensor
                            )
                            * next_q
                        )

                    loss = (
                        nn.functional
                        .smooth_l1_loss(
                            current_q,
                            target_q,
                        )
                    )

                    optimizer.zero_grad()

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        policy_net.parameters(),
                        max_norm=10.0,
                    )

                    optimizer.step()

                    last_loss = float(
                        loss.item()
                    )

                    writer.add_scalar(
                        "train/loss",
                        last_loss,
                        global_step,
                    )

                # ---------------------------------------------
                # TARGET NETWORK
                # ---------------------------------------------

                if (
                    global_step
                    % target_update_steps
                    == 0
                ):

                    target_net.load_state_dict(
                        policy_net.state_dict()
                    )

                if done:
                    break

            # =================================================
            # EPISODE METRICS
            # =================================================

            n_steps = max(
                1,
                len(reward_values),
            )

            mean_quality = float(
                np.mean(
                    quality_values
                )
            )

            min_quality = float(
                np.min(
                    quality_values
                )
            )

            mean_altitude = float(
                np.mean(
                    altitude_values
                )
            )

            mean_speed = float(
                np.mean(
                    speed_values
                )
            )

            mean_wind = float(
                np.mean(
                    wind_values
                )
            )

            mean_reward = float(
                np.mean(
                    reward_values
                )
            )

            fraction_ge_target = (
                acceptable_count
                / n_steps
            )

            fraction_065_070 = (
                efficient_region_count
                / n_steps
            )

            fraction_fresh = (
                fresh_quality_count
                / n_steps
            )

            final_turnaround_count = (
                env.route.turnaround_count
                if env.route is not None
                else 0
            )

            episode_turnarounds = (
                final_turnaround_count
                - initial_turnaround_count
            )

            recent_returns.append(
                episode_return
            )

            mean30 = float(
                np.mean(
                    recent_returns
                )
            )

            # =================================================
            # TENSORBOARD
            # =================================================

            writer.add_scalar(
                "episode/return",
                episode_return,
                episode,
            )

            writer.add_scalar(
                "episode/mean_return_30",
                mean30,
                episode,
            )

            writer.add_scalar(
                "episode/mean_quality",
                mean_quality,
                episode,
            )

            writer.add_scalar(
                "episode/min_quality",
                min_quality,
                episode,
            )

            writer.add_scalar(
                "episode/fraction_ge_065",
                fraction_ge_target,
                episode,
            )

            writer.add_scalar(
                "episode/fraction_065_070",
                fraction_065_070,
                episode,
            )

            writer.add_scalar(
                "episode/fraction_fresh_quality",
                fraction_fresh,
                episode,
            )

            writer.add_scalar(
                "episode/mean_altitude",
                mean_altitude,
                episode,
            )

            writer.add_scalar(
                "episode/mean_speed",
                mean_speed,
                episode,
            )

            writer.add_scalar(
                "episode/mean_wind",
                mean_wind,
                episode,
            )

            writer.add_scalar(
                "episode/mean_reward",
                mean_reward,
                episode,
            )

            writer.add_scalar(
                "episode/route_turnarounds",
                episode_turnarounds,
                episode,
            )

            writer.add_scalar(
                "train/epsilon",
                epsilon,
                episode,
            )

            writer.add_scalar(
                "train/replay_size",
                len(replay),
                episode,
            )

            # =================================================
            # TERMINAL SUMMARY
            # =================================================

            print(
                f"Ep {episode:04d} | "
                f"R={episode_return:7.2f} | "
                f"mean30={mean30:7.2f} | "
                f"Q={mean_quality:.3f} | "
                f"Q>=.65={fraction_ge_target:.2f} | "
                f"h={mean_altitude:.1f}m | "
                f"v={mean_speed:.1f}m/s | "
                f"eps={epsilon:.3f} | "
                f"loss={last_loss:.4f}"
            )

            # =================================================
            # BEST CHECKPOINT
            # =================================================

            if (
                episode_return
                > best_return
            ):

                best_return = (
                    episode_return
                )

                torch.save(
                    {
                        "algorithm":
                            "DDQN",

                        "seed":
                            seed,

                        "episode":
                            episode,

                        "global_step":
                            global_step,

                        "obs_dim":
                            obs_dim,

                        "n_actions":
                            n_actions,

                        "best_return":
                            best_return,

                        "policy_state_dict":
                            policy_net.state_dict(),

                        "target_state_dict":
                            target_net.state_dict(),

                        "optimizer_state_dict":
                            optimizer.state_dict(),
                    },
                    checkpoint_dir
                    / "best_policy.pth",
                )

            # Periodic flush.
            writer.flush()

    except KeyboardInterrupt:

        print(
            "\n[DDQN] training interrupted."
        )

    finally:

        # ----------------------------------------------------
        # LAST CHECKPOINT
        # ----------------------------------------------------

        torch.save(
            {
                "algorithm":
                    "DDQN",

                "seed":
                    seed,

                "global_step":
                    global_step,

                "obs_dim":
                    obs_dim,

                "n_actions":
                    n_actions,

                "policy_state_dict":
                    policy_net.state_dict(),

                "target_state_dict":
                    target_net.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),
            },
            checkpoint_dir
            / "last_policy.pth",
        )

        print(
            f"[CKPT] last -> "
            f"{checkpoint_dir / 'last_policy.pth'}"
        )

        writer.flush()
        writer.close()

        env.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "DDQN training for "
            "LAR-IQA-aware UAV control."
        )
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
