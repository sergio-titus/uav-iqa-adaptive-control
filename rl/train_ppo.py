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

from rl.uav_iqa_env import UAVIQAEnv
from rl.resume_checkpoint import (
    RESUME_INTERVAL,
    save_ppo_resume,
    load_ppo_resume,
)


ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# ACTOR-CRITIC NETWORK
# ============================================================

class ActorCritic(nn.Module):

    def __init__(
        self,
        obs_dim,
        n_actions,
    ):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh(),
        )

        self.policy_head = nn.Linear(
            128,
            n_actions,
        )

        self.value_head = nn.Linear(
            128,
            1,
        )

    def forward(self, obs):

        x = self.backbone(obs)

        logits = self.policy_head(x)

        value = (
            self.value_head(x)
            .squeeze(-1)
        )

        return logits, value


# ============================================================
# WAIT FOR LIVE GloTAR
# ============================================================

def wait_for_quality(
    env,
    timeout_s=60.0,
):
    """
    PPO training begins only after a real fresh GloTAR
    measurement has been received.

    This avoids starting training before a real fresh GloTAR
    quality measurement is available.
    """

    print(
        "[PPO] waiting for live GloTAR..."
    )

    deadline = (
        time.monotonic()
        + float(timeout_s)
    )

    while (
        time.monotonic()
        < deadline
    ):

        time.sleep(0.1)

        if (
            env.quality is not None
            and env.quality_is_fresh()
        ):

            print(
                f"[PPO] GloTAR ready: "
                f"Q={env.quality:.4f}"
            )

            return

    raise RuntimeError(
        "No fresh GloTAR score received "
        "before PPO training."
    )


# ============================================================
# GENERALIZED ADVANTAGE ESTIMATION
# ============================================================

def compute_gae(
    rewards,
    values,
    dones,
    last_value,
    gamma,
    gae_lambda,
):
    """
    Compute Generalized Advantage Estimation (GAE).
    """

    n = len(rewards)

    advantages = np.zeros(
        n,
        dtype=np.float32,
    )

    gae = 0.0

    for t in reversed(
        range(n)
    ):

        if t == n - 1:
            next_value = float(
                last_value
            )
        else:
            next_value = float(
                values[t + 1]
            )

        nonterminal = (
            1.0
            - float(dones[t])
        )

        delta = (
            float(rewards[t])
            + float(gamma)
            * next_value
            * nonterminal
            - float(values[t])
        )

        gae = (
            delta
            + float(gamma)
            * float(gae_lambda)
            * nonterminal
            * gae
        )

        advantages[t] = gae

    returns = (
        advantages
        + np.asarray(
            values,
            dtype=np.float32,
        )
    )

    return (
        advantages,
        returns,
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
    ppo_cfg = cfg["ppo"]

    # --------------------------------------------------------
    # REPRODUCIBILITY
    # --------------------------------------------------------

    seed = int(args.seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[PPO] device: {device}"
    )

    # --------------------------------------------------------
    # ENVIRONMENT
    # --------------------------------------------------------

    rclpy.init()

    env = UAVIQAEnv()

    obs_dim = int(
        env.obs_dim
    )

    n_actions = int(
        env.n_actions
    )

    # --------------------------------------------------------
    # PARAMETERS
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
        ppo_cfg["learning_rate"]
    )

    update_epochs = int(
        ppo_cfg["update_epochs"]
    )

    minibatch_size = int(
        ppo_cfg.get(
            "minibatch_size",
            64,
        )
    )

    clip_ratio = float(
        ppo_cfg["clip_ratio"]
    )

    gae_lambda = float(
        ppo_cfg["gae_lambda"]
    )

    entropy_coef = float(
        ppo_cfg["entropy_coef"]
    )

    value_coef = float(
        ppo_cfg["value_coef"]
    )

    rollout_steps = int(
        ppo_cfg.get(
            "rollout_steps",
            steps_per_episode,
        )
    )

    # --------------------------------------------------------
    # NETWORK
    # --------------------------------------------------------

    model = ActorCritic(
        obs_dim,
        n_actions,
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------------

    run_root = (
        ROOT
        / training_cfg["output"][
            "runs_dir"
        ]
        / "PPO"
        / f"seed{seed}"
    )

    checkpoint_dir = (
        ROOT
        / training_cfg["output"][
            "checkpoints_dir"
        ]
        / "PPO"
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
        " PPO GloTAR TRAINING"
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
        f"PPO rollout steps : {rollout_steps}"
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

    best_return = (
        -float("inf")
    )

    recent_returns = deque(
        maxlen=30
    )

    global_step = 0

    # --------------------------------------------------------
    # CRASH-RESUME STATE
    # --------------------------------------------------------

    start_episode = 0
    last_completed_episode = -1

    resume_path = (
        checkpoint_dir
        / "resume_latest.pth"
    )

    if args.resume:

        if not resume_path.exists():
            raise FileNotFoundError(
                "--resume requested but no full resume "
                f"checkpoint exists: {resume_path}"
            )

        state = load_ppo_resume(
            resume_path,
            expected_seed=seed,
            model=model,
            optimizer=optimizer,
        )

        start_episode = int(
            state["start_episode"]
        )

        global_step = int(
            state["global_step"]
        )

        best_return = float(
            state["best_return"]
        )

        recent_returns = (
            state["recent_returns"]
        )

        last_completed_episode = (
            start_episode - 1
        )

        print()
        print(
            "========================================"
        )
        print(
            " PPO FULL RESUME"
        )
        print(
            "========================================"
        )
        print(
            f"Checkpoint     : {resume_path}"
        )
        print(
            f"Next episode   : {start_episode}"
        )
        print(
            f"Global step    : {global_step}"
        )
        print(
            f"Recent returns : "
            f"{len(recent_returns)}"
        )
        print(
            f"Best mean30    : "
            f"{best_return:.4f}"
        )
        print(
            "========================================"
        )
        print()

    last_policy_loss = 0.0
    last_value_loss = 0.0
    last_entropy = 0.0
    last_approx_kl = 0.0
    last_clip_fraction = 0.0

    # ========================================================
    # PERSISTENT PPO ROLLOUT BUFFER
    # ========================================================
    #
    # Statistical episodes remain 50 steps long, but PPO is
    # updated only after rollout_steps transitions have been
    # accumulated across consecutive statistical episodes.
    #
    # The physical UAV flight and QGC route remain continuous.
    # ========================================================

    rollout_obs_buf = []
    rollout_action_buf = []
    rollout_logp_buf = []
    rollout_reward_buf = []
    rollout_value_buf = []
    rollout_done_buf = []

    # ========================================================
    # EPISODES
    # ========================================================

    try:

        for episode in range(
            start_episode,
            episodes
        ):

            # Learning/statistical reset only.
            # Physical UAV and QGC route continue.
            obs = env.reset()

            # ------------------------------------------------
            # PPO ROLLOUT BUFFERS
            # ------------------------------------------------
            #
            # These buffers persist across statistical episodes
            # until rollout_steps transitions are available.
            # ------------------------------------------------

            obs_buf = rollout_obs_buf
            action_buf = rollout_action_buf
            logp_buf = rollout_logp_buf
            reward_buf = rollout_reward_buf
            value_buf = rollout_value_buf
            done_buf = rollout_done_buf

            # ------------------------------------------------
            # EPISODE STATISTICS
            # ------------------------------------------------

            episode_return = 0.0

            quality_values = []
            altitude_values = []
            speed_values = []
            wind_values = []
            reward_values = []

            # =============================================
            # STALL / NAVIGATION DIAGNOSTICS
            # =============================================
            #
            # Diagnostic only.
            # Does not alter PPO states, actions, rewards,
            # rollout data, optimization or vehicle control.
            # =============================================

            commanded_speed_values = []
            commanded_altitude_values = []

            route_index_values = []
            route_direction_values = []

            distance_to_waypoint_values = []
            turnaround_values = []

            acceptable_count = 0
            efficient_region_count = 0
            fresh_quality_count = 0

            initial_turnaround_count = (
                env.route.turnaround_count
                if env.route is not None
                else 0
            )

            # =================================================
            # 50-STEP ROLLOUT
            # =================================================

            for step in range(
                steps_per_episode
            ):

                global_step += 1

                obs_tensor = (
                    torch.tensor(
                        obs,
                        dtype=torch.float32,
                        device=device,
                    )
                    .unsqueeze(0)
                )

                # ---------------------------------------------
                # SAMPLE ACTION
                # ---------------------------------------------

                with torch.no_grad():

                    logits, value = (
                        model(
                            obs_tensor
                        )
                    )

                    distribution = (
                        torch.distributions
                        .Categorical(
                            logits=logits
                        )
                    )

                    action_tensor = (
                        distribution.sample()
                    )

                    log_prob = (
                        distribution.log_prob(
                            action_tensor
                        )
                    )

                action = int(
                    action_tensor.item()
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

                # Reward already comes from the common
                # environment/reward implementation.
                # Do NOT calculate reward again.

                # ---------------------------------------------
                # STORE ROLLOUT
                # ---------------------------------------------

                obs_buf.append(
                    np.asarray(
                        obs,
                        dtype=np.float32,
                    )
                )

                action_buf.append(
                    action
                )

                logp_buf.append(
                    float(
                        log_prob.item()
                    )
                )

                reward_buf.append(
                    float(reward)
                )

                value_buf.append(
                    float(
                        value.item()
                    )
                )

                # The 50-step episode boundary is statistical
                # only. The physical UAV trajectory continues.
                #
                # Preserve a real environment terminal if one
                # occurs before the normal statistical boundary.
                # The ordinary 50-step boundary itself is not
                # inserted as a terminal transition.
                done_buf.append(
                    float(done)
                )

                # ---------------------------------------------
                # STATISTICS
                # ---------------------------------------------

                episode_return += (
                    float(reward)
                )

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

                # =============================================
                # STALL / NAVIGATION DIAGNOSTICS
                # =============================================

                commanded_speed_values.append(
                    float(
                        info[
                            "commanded_speed_mps"
                        ]
                    )
                )

                commanded_altitude_values.append(
                    float(
                        info[
                            "commanded_altitude_m"
                        ]
                    )
                )

                if "route_index" in info:
                    route_index_values.append(
                        int(
                            info[
                                "route_index"
                            ]
                        )
                    )

                if "route_direction" in info:
                    route_direction_values.append(
                        int(
                            info[
                                "route_direction"
                            ]
                        )
                    )

                if "distance_to_waypoint_m" in info:
                    distance_to_waypoint_values.append(
                        float(
                            info[
                                "distance_to_waypoint_m"
                            ]
                        )
                    )

                if "turnaround_count" in info:
                    turnaround_values.append(
                        int(
                            info[
                                "turnaround_count"
                            ]
                        )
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

                obs = next_obs

                if done:
                    break

            # =================================================
            # PPO UPDATE WHEN ROLLOUT IS FULL
            # =================================================

            if len(rollout_obs_buf) >= rollout_steps:

                print(
                    f"[PPO] optimizing on "
                    f"{len(rollout_obs_buf)} transitions "
                    f"at episode {episode}"
                )

                # =================================================
                # BOOTSTRAP VALUE
                # =================================================

                with torch.no_grad():

                    final_obs_tensor = (
                        torch.tensor(
                            obs,
                            dtype=torch.float32,
                            device=device,
                        )
                        .unsqueeze(0)
                    )

                    _, final_value = (
                        model(
                            final_obs_tensor
                        )
                    )

                    final_value = float(
                        final_value.item()
                    )

                # =================================================
                # GAE
                # =================================================

                (
                    advantages,
                    returns,
                ) = compute_gae(
                    rewards=reward_buf,
                    values=value_buf,
                    dones=done_buf,
                    last_value=final_value,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                )

                # =================================================
                # TENSOR CONVERSION
                # =================================================

                obs_tensor = torch.tensor(
                    np.asarray(
                        obs_buf,
                        dtype=np.float32,
                    ),
                    dtype=torch.float32,
                    device=device,
                )

                action_tensor = torch.tensor(
                    action_buf,
                    dtype=torch.int64,
                    device=device,
                )

                old_logp_tensor = (
                    torch.tensor(
                        logp_buf,
                        dtype=torch.float32,
                        device=device,
                    )
                )

                advantage_tensor = (
                    torch.tensor(
                        advantages,
                        dtype=torch.float32,
                        device=device,
                    )
                )

                return_tensor = (
                    torch.tensor(
                        returns,
                        dtype=torch.float32,
                        device=device,
                    )
                )

                # -------------------------------------------------
                # NORMALIZE ADVANTAGES
                # -------------------------------------------------

                if (
                    len(advantage_tensor)
                    > 1
                ):

                    advantage_tensor = (
                        (
                            advantage_tensor
                            - advantage_tensor.mean()
                        )
                        /
                        (
                            advantage_tensor.std()
                            + 1e-8
                        )
                    )

                # =================================================
                # PPO UPDATES
                # =================================================

                rollout_size = len(
                    obs_buf
                )

                indices = np.arange(
                    rollout_size
                )

                policy_losses = []
                value_losses = []
                entropies = []
                approx_kls = []
                clip_fractions = []

                for update_epoch in range(
                    update_epochs
                ):

                    np.random.shuffle(
                        indices
                    )

                    for start in range(
                        0,
                        rollout_size,
                        minibatch_size,
                    ):

                        end = min(
                            start
                            + minibatch_size,
                            rollout_size,
                        )

                        batch_indices = (
                            indices[
                                start:end
                            ]
                        )

                        batch_indices_t = (
                            torch.tensor(
                                batch_indices,
                                dtype=torch.long,
                                device=device,
                            )
                        )

                        batch_obs = (
                            obs_tensor[
                                batch_indices_t
                            ]
                        )

                        batch_actions = (
                            action_tensor[
                                batch_indices_t
                            ]
                        )

                        batch_old_logp = (
                            old_logp_tensor[
                                batch_indices_t
                            ]
                        )

                        batch_advantages = (
                            advantage_tensor[
                                batch_indices_t
                            ]
                        )

                        batch_returns = (
                            return_tensor[
                                batch_indices_t
                            ]
                        )

                        # -----------------------------------------
                        # FORWARD
                        # -----------------------------------------

                        logits, values = (
                            model(
                                batch_obs
                            )
                        )

                        distribution = (
                            torch.distributions
                            .Categorical(
                                logits=logits
                            )
                        )

                        new_logp = (
                            distribution.log_prob(
                                batch_actions
                            )
                        )

                        entropy = (
                            distribution
                            .entropy()
                            .mean()
                        )

                        # -----------------------------------------
                        # RATIO
                        # -----------------------------------------

                        log_ratio = (
                            new_logp
                            - batch_old_logp
                        )

                        ratio = torch.exp(
                            log_ratio
                        )

                        # -----------------------------------------
                        # POLICY LOSS
                        # -----------------------------------------

                        unclipped_objective = (
                            ratio
                            * batch_advantages
                        )

                        clipped_objective = (
                            torch.clamp(
                                ratio,
                                1.0
                                - clip_ratio,
                                1.0
                                + clip_ratio,
                            )
                            * batch_advantages
                        )

                        policy_loss = -(
                            torch.min(
                                unclipped_objective,
                                clipped_objective,
                            )
                            .mean()
                        )

                        # -----------------------------------------
                        # VALUE LOSS
                        # -----------------------------------------

                        value_loss = (
                            nn.functional
                            .mse_loss(
                                values,
                                batch_returns,
                            )
                        )

                        # -----------------------------------------
                        # TOTAL LOSS
                        # -----------------------------------------

                        loss = (
                            policy_loss
                            + value_coef
                            * value_loss
                            - entropy_coef
                            * entropy
                        )

                        optimizer.zero_grad()

                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=0.5,
                        )

                        optimizer.step()

                        # -----------------------------------------
                        # PPO DIAGNOSTICS
                        # -----------------------------------------

                        with torch.no_grad():

                            approx_kl = (
                                (
                                    (
                                        ratio
                                        - 1.0
                                    )
                                    - log_ratio
                                )
                                .mean()
                            )

                            clip_fraction = (
                                (
                                    torch.abs(
                                        ratio
                                        - 1.0
                                    )
                                    > clip_ratio
                                )
                                .float()
                                .mean()
                            )

                        policy_losses.append(
                            float(
                                policy_loss.item()
                            )
                        )

                        value_losses.append(
                            float(
                                value_loss.item()
                            )
                        )

                        entropies.append(
                            float(
                                entropy.item()
                            )
                        )

                        approx_kls.append(
                            float(
                                approx_kl.item()
                            )
                        )

                        clip_fractions.append(
                            float(
                                clip_fraction.item()
                            )
                        )

                # =================================================
                # PPO DIAGNOSTIC MEANS
                # =================================================

                last_policy_loss = float(
                    np.mean(
                        policy_losses
                    )
                )

                last_value_loss = float(
                    np.mean(
                        value_losses
                    )
                )

                last_entropy = float(
                    np.mean(
                        entropies
                    )
                )

                last_approx_kl = float(
                    np.mean(
                        approx_kls
                    )
                )

                last_clip_fraction = float(
                    np.mean(
                        clip_fractions
                    )
                )



                # ---------------------------------------------
                # CLEAR ROLLOUT AFTER PPO UPDATE
                # ---------------------------------------------

                rollout_obs_buf.clear()
                rollout_action_buf.clear()
                rollout_logp_buf.clear()
                rollout_reward_buf.clear()
                rollout_value_buf.clear()
                rollout_done_buf.clear()

            else:

                print(
                    f"[PPO] rollout accumulation: "
                    f"{len(rollout_obs_buf)}/{rollout_steps}"
                )

            # =================================================
            # EPISODE METRICS
            # =================================================

            n_steps = max(
                1,
                len(
                    reward_values
                ),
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

            # =============================================
            # STALL / NAVIGATION DIAGNOSTIC STATISTICS
            # =============================================

            mean_commanded_speed = (
                float(
                    np.mean(
                        commanded_speed_values
                    )
                )
                if commanded_speed_values
                else float("nan")
            )

            min_commanded_speed = (
                float(
                    np.min(
                        commanded_speed_values
                    )
                )
                if commanded_speed_values
                else float("nan")
            )

            max_commanded_speed = (
                float(
                    np.max(
                        commanded_speed_values
                    )
                )
                if commanded_speed_values
                else float("nan")
            )

            mean_commanded_altitude = (
                float(
                    np.mean(
                        commanded_altitude_values
                    )
                )
                if commanded_altitude_values
                else float("nan")
            )

            final_route_index = (
                int(route_index_values[-1])
                if route_index_values
                else -1
            )

            final_route_direction = (
                int(route_direction_values[-1])
                if route_direction_values
                else 0
            )

            mean_distance_to_waypoint = (
                float(
                    np.mean(
                        distance_to_waypoint_values
                    )
                )
                if distance_to_waypoint_values
                else float("nan")
            )

            min_distance_to_waypoint = (
                float(
                    np.min(
                        distance_to_waypoint_values
                    )
                )
                if distance_to_waypoint_values
                else float("nan")
            )

            final_turnaround_diag = (
                int(turnaround_values[-1])
                if turnaround_values
                else -1
            )

            speed_tracking_ratio = (
                mean_speed
                / mean_commanded_speed
                if (
                    np.isfinite(
                        mean_commanded_speed
                    )
                    and
                    mean_commanded_speed > 1e-6
                )
                else float("nan")
            )

            fraction_ge_target = (
                acceptable_count
                / n_steps
            )

            fraction_target_to_sat = (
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
            # TENSORBOARD - COMMON METRICS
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
                "episode/fraction_ge_target",
                fraction_ge_target,
                episode,
            )

            writer.add_scalar(
                "episode/fraction_target_to_sat",
                fraction_target_to_sat,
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

            # =============================================
            # STALL / NAVIGATION DIAGNOSTICS
            # =============================================

            writer.add_scalar(
                "diagnostics/mean_commanded_speed",
                mean_commanded_speed,
                episode,
            )

            writer.add_scalar(
                "diagnostics/min_commanded_speed",
                min_commanded_speed,
                episode,
            )

            writer.add_scalar(
                "diagnostics/max_commanded_speed",
                max_commanded_speed,
                episode,
            )

            writer.add_scalar(
                "diagnostics/speed_tracking_ratio",
                speed_tracking_ratio,
                episode,
            )

            writer.add_scalar(
                "diagnostics/mean_commanded_altitude",
                mean_commanded_altitude,
                episode,
            )

            writer.add_scalar(
                "diagnostics/route_index",
                final_route_index,
                episode,
            )

            writer.add_scalar(
                "diagnostics/route_direction",
                final_route_direction,
                episode,
            )

            writer.add_scalar(
                "diagnostics/mean_distance_to_waypoint",
                mean_distance_to_waypoint,
                episode,
            )

            writer.add_scalar(
                "diagnostics/min_distance_to_waypoint",
                min_distance_to_waypoint,
                episode,
            )

            writer.add_scalar(
                "diagnostics/turnaround_count",
                final_turnaround_diag,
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

            # =================================================
            # TENSORBOARD - PPO METRICS
            # =================================================

            writer.add_scalar(
                "train/policy_loss",
                last_policy_loss,
                episode,
            )

            writer.add_scalar(
                "train/value_loss",
                last_value_loss,
                episode,
            )

            writer.add_scalar(
                "train/entropy",
                last_entropy,
                episode,
            )

            writer.add_scalar(
                "train/approx_kl",
                last_approx_kl,
                episode,
            )

            writer.add_scalar(
                "train/clip_fraction",
                last_clip_fraction,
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
                f"Q>=target={fraction_ge_target:.2f} | "
                f"h={mean_altitude:.1f}m | "
                f"cmd_h={mean_commanded_altitude:.1f}m | "
                f"v={mean_speed:.1f}m/s | "
                f"cmd_v={mean_commanded_speed:.1f}m/s | "
                f"track={speed_tracking_ratio:.2f} | "
                f"wp={final_route_index} | "
                f"dir={final_route_direction:+d} | "
                f"d_wp={mean_distance_to_waypoint:.1f}m | "
                f"turn={final_turnaround_diag} | "
                f"PiLoss={last_policy_loss:.4f} | "
                f"VLoss={last_value_loss:.4f} | "
                f"H={last_entropy:.3f}"
            )

            # =================================================
            # BEST CHECKPOINT
            # =================================================

            if (
                len(recent_returns) == 30
                and
                mean30 > best_return
            ):

                best_return = (
                    mean30
                )

                torch.save(
                    {
                        "algorithm":
                            "PPO",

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
                            model.state_dict(),

                        "optimizer_state_dict":
                            optimizer.state_dict(),
                    },
                    checkpoint_dir
                    / "best_policy.pth",
                )

            # =================================================
            # FULL CRASH-RESUME CHECKPOINT
            # =================================================

            last_completed_episode = (
                episode
            )

            completed_episodes = (
                episode + 1
            )

            if (
                completed_episodes
                % RESUME_INTERVAL
                == 0
            ):

                historical_path = (
                    checkpoint_dir
                    / (
                        f"resume_ep"
                        f"{completed_episodes:04d}.pth"
                    )
                )

                save_ppo_resume(
                    historical_path,
                    seed=seed,
                    episode=episode,
                    global_step=global_step,
                    obs_dim=obs_dim,
                    n_actions=n_actions,
                    model=model,
                    optimizer=optimizer,
                    recent_returns=recent_returns,
                    best_return=best_return,
                )

                save_ppo_resume(
                    checkpoint_dir
                    / "resume_latest.pth",
                    seed=seed,
                    episode=episode,
                    global_step=global_step,
                    obs_dim=obs_dim,
                    n_actions=n_actions,
                    model=model,
                    optimizer=optimizer,
                    recent_returns=recent_returns,
                    best_return=best_return,
                )

            writer.flush()

    except KeyboardInterrupt:

        print(
            "\n[PPO] training interrupted."
        )

    finally:

        # ----------------------------------------------------
        # FULL RESUME CHECKPOINT ON EXIT
        # ----------------------------------------------------

        if last_completed_episode >= 0:

            save_ppo_resume(
                checkpoint_dir
                / "resume_latest.pth",
                seed=seed,
                episode=last_completed_episode,
                global_step=global_step,
                obs_dim=obs_dim,
                n_actions=n_actions,
                model=model,
                optimizer=optimizer,
                recent_returns=recent_returns,
                best_return=best_return,
            )

        # ----------------------------------------------------
        # LAST LIGHTWEIGHT CHECKPOINT
        # ----------------------------------------------------

        torch.save(
            {
                "algorithm":
                    "PPO",

                "seed":
                    seed,

                "global_step":
                    global_step,

                "obs_dim":
                    obs_dim,

                "n_actions":
                    n_actions,

                "policy_state_dict":
                    model.state_dict(),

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
            "PPO training for "
            "GloTAR-aware UAV control."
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

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume this seed from resume_latest.pth, "
            "including optimizer and training state."
        ),
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
