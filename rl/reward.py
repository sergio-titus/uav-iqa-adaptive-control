#!/usr/bin/env python3


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def compute_reward(
    quality,
    quality_target,
    altitude_norm,
    speed_norm,
    action_change=0.0,
    quality_weight=4.0,
    low_quality_weight=20.0,
    altitude_weight=0.75,
    speed_weight=0.75,
    action_change_weight=0.0,
    quality_saturation=0.70,
):
    """
    Common reward for DDQN and PPO.

    Objective
    ---------
    Learn altitude and speed policies that preserve sufficient
    image quality while maximizing acquisition efficiency.

    The reward specifies desirable OUTCOMES only.

    It never tells the agent:
        - ascend
        - descend
        - accelerate
        - decelerate

    DDQN/PPO must discover the relationship between its actions,
    UAV state and LAR-IQA quality through interaction.

    Quality interpretation
    ----------------------
    Q < 0.65:
        undesirable; strong quality-deficit penalty.

    0.65 <= Q <= 0.70:
        useful operating-quality region.

    Q > 0.70:
        still good, but additional perceptual quality has
        diminishing operational value. Quality reward therefore
        saturates at 0.70.

    Efficiency
    ----------
    Higher altitude:
        greater spatial coverage.

    Higher speed:
        faster survey / reduced mission time.
    """

    q = float(quality)

    altitude_norm = clamp(
        float(altitude_norm),
        0.0,
        1.0,
    )

    speed_norm = clamp(
        float(speed_norm),
        0.0,
        1.0,
    )

    # ========================================================
    # QUALITY UTILITY
    # ========================================================

    effective_quality = min(
        q,
        float(quality_saturation),
    )

    quality_term = (
        float(quality_weight)
        * effective_quality
    )

    # Strong penalty below the minimum acceptable quality.
    quality_deficit = max(
        0.0,
        float(quality_target) - q,
    )

    low_quality_penalty = (
        float(low_quality_weight)
        * quality_deficit
    )

    # ========================================================
    # EFFICIENCY
    # ========================================================

    altitude_term = (
        float(altitude_weight)
        * altitude_norm
    )

    speed_term = (
        float(speed_weight)
        * speed_norm
    )

    # No action-change penalty during initial learning.
    # We want the agents to freely explore altitude/speed.
    action_change_penalty = (
        float(action_change_weight)
        * max(0.0, float(action_change))
    )

    # ========================================================
    # TOTAL REWARD
    # ========================================================

    reward = (
        quality_term
        - low_quality_penalty
        + altitude_term
        + speed_term
        - action_change_penalty
    )

    return float(reward)
