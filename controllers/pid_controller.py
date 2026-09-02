#!/usr/bin/env python3


def clamp(value, minimum, maximum):
    return max(
        minimum,
        min(maximum, value),
    )


class PIDQualityController:
    """
    Supervisory image-quality PID controller.

    Quality error:

        e = Q_target - Q

    Interpretation:

        Q < Q_target
            -> positive PID output
            -> descend
            -> slow down

        Q > Q_target
            -> negative PID output
            -> ascend
            -> speed up

    The PID does not replace PX4's low-level controller.

    For fair comparison with DDQN/PPO, the PID has the same:
        altitude limits
        speed limits
        altitude command increment
        speed command increment
    """

    def __init__(
        self,
        quality_target=0.70,

        kp=8.0,
        ki=0.0,
        kd=1.0,

        min_altitude_m=10.0,
        max_altitude_m=60.0,

        min_speed_mps=1.0,
        max_speed_mps=10.0,

        altitude_step_limit_m=1.0,
        speed_step_limit_mps=1.0,

        integral_limit=0.20,
        output_limit=1.0,
    ):

        self.quality_target = float(
            quality_target
        )

        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

        self.min_altitude_m = float(
            min_altitude_m
        )

        self.max_altitude_m = float(
            max_altitude_m
        )

        self.min_speed_mps = float(
            min_speed_mps
        )

        self.max_speed_mps = float(
            max_speed_mps
        )

        self.altitude_step_limit_m = float(
            altitude_step_limit_m
        )

        self.speed_step_limit_mps = float(
            speed_step_limit_mps
        )

        self.integral_limit = float(
            integral_limit
        )

        self.output_limit = float(
            output_limit
        )

        self.integral = 0.0
        self.previous_error = None

    # ========================================================
    # RESET
    # ========================================================

    def reset(self):

        self.integral = 0.0
        self.previous_error = None

    # ========================================================
    # PID UPDATE
    # ========================================================

    def update(
        self,
        quality,
        altitude_m,
        speed_mps,
        dt,
    ):

        dt = max(
            float(dt),
            1e-3,
        )

        quality = float(
            quality
        )

        altitude_m = float(
            altitude_m
        )

        speed_mps = float(
            speed_mps
        )

        # ----------------------------------------------------
        # ERROR
        # ----------------------------------------------------

        error = (
            self.quality_target
            - quality
        )

        # ----------------------------------------------------
        # INTEGRAL
        # ----------------------------------------------------

        self.integral += (
            error * dt
        )

        self.integral = clamp(
            self.integral,
            -self.integral_limit,
            self.integral_limit,
        )

        # ----------------------------------------------------
        # DERIVATIVE
        # ----------------------------------------------------

        if self.previous_error is None:

            derivative = 0.0

        else:

            derivative = (
                error
                - self.previous_error
            ) / dt

        self.previous_error = error

        # ----------------------------------------------------
        # PID OUTPUT
        # ----------------------------------------------------

        raw_output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        u = clamp(
            raw_output,
            -self.output_limit,
            self.output_limit,
        )

        # ----------------------------------------------------
        # ALTITUDE COMMAND
        #
        # u > 0 -> quality too low -> descend
        # ----------------------------------------------------

        altitude_change = (
            -u
            * self.altitude_step_limit_m
        )

        target_altitude = clamp(
            altitude_m
            + altitude_change,
            self.min_altitude_m,
            self.max_altitude_m,
        )

        # ----------------------------------------------------
        # SPEED COMMAND
        #
        # u > 0 -> quality too low -> slow down
        # ----------------------------------------------------

        speed_change = (
            -u
            * self.speed_step_limit_mps
        )

        target_speed = clamp(
            speed_mps
            + speed_change,
            self.min_speed_mps,
            self.max_speed_mps,
        )

        return {
            "target_altitude_m":
                float(target_altitude),

            "target_speed_mps":
                float(target_speed),

            "quality_error":
                float(error),

            "pid_raw_output":
                float(raw_output),

            "pid_output":
                float(u),

            "altitude_change_m":
                float(altitude_change),

            "speed_change_mps":
                float(speed_change),

            "integral":
                float(self.integral),

            "derivative":
                float(derivative),
        }
