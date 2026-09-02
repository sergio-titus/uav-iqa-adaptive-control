#!/usr/bin/env python3


def clamp(
    x,
    lo,
    hi,
):
    return max(
        lo,
        min(
            hi,
            x,
        ),
    )


def compute_reward(
    quality,
    quality_target,
    altitude_norm,
    speed_norm,
    action_change=0.0,

    quality_weight=4.0,
    low_quality_weight=40.0,

    altitude_weight=0.20,
    speed_weight=1.50,

    action_change_weight=0.0,

    quality_saturation=0.55,
):
    """
    Quality-gated multi-objective UAV reward.

    Objectives
    ----------
    1. Maintain task-sufficient image quality.
    2. Increase survey/coverage efficiency through altitude.
    3. Reduce mission time through forward speed.

    Important
    ---------
    Altitude and speed efficiency benefits are gated by
    image quality.

    Therefore the agent should NOT obtain the full efficiency
    reward simply by flying high and fast while image quality
    is unacceptable.

    Q target:
        supplied by the environment configuration

    Quality saturation:
        0.55

    Additional quality above the saturation point provides
    negligible extra operational benefit.
    """

    q = float(
        quality
    )

    target = float(
        quality_target
    )

    saturation = float(
        quality_saturation
    )

    altitude_norm = clamp(
        float(
            altitude_norm
        ),
        0.0,
        1.0,
    )

    speed_norm = clamp(
        float(
            speed_norm
        ),
        0.0,
        1.0,
    )

    # ========================================================
    # 1. QUALITY UTILITY
    # ========================================================

    effective_quality = min(
        q,
        saturation,
    )

    quality_term = (
        float(
            quality_weight
        )
        * effective_quality
    )

    # ========================================================
    # 2. QUALITY DEFICIT PENALTY
    # ========================================================

    deficit = max(
        0.0,
        target - q,
    )

    # Linear + quadratic deficit penalty.
    #
    # The quadratic component makes substantial violations
    # increasingly expensive without excessively punishing
    # tiny fluctuations around the threshold.

    low_quality_penalty = (
        float(
            low_quality_weight
        )
        * deficit
        +
        150.0
        * deficit
        * deficit
    )

    # ========================================================
    # 3. QUALITY GATE
    # ========================================================

    # Efficiency starts losing value when Q approaches the
    # unacceptable region.
    #
    # Q <= target - 0.03:
    #     no efficiency reward
    #
    # Q >= target:
    #     full efficiency reward
    #
    # Between them:
    #     smooth linear transition.

    gate_width = 0.03

    quality_gate = clamp(
        (
            q
            - (
                target
                - gate_width
            )
        )
        / gate_width,
        0.0,
        1.0,
    )

    # ========================================================
    # 4. MISSION EFFICIENCY
    # ========================================================

    altitude_term = (
        float(
            altitude_weight
        )
        * altitude_norm
    )

    speed_term = (
        float(
            speed_weight
        )
        * speed_norm
    )

    efficiency_term = (
        quality_gate
        * (
            altitude_term
            + speed_term
        )
    )

    # ========================================================
    # 5. ACTION REGULARIZATION
    # ========================================================

    action_change_penalty = (
        float(
            action_change_weight
        )
        * max(
            0.0,
            float(
                action_change
            ),
        )
    )

    # ========================================================
    # TOTAL
    # ========================================================

    reward = (
        quality_term
        - low_quality_penalty
        + efficiency_term
        - action_change_penalty
    )

    return float(
        reward
    )
