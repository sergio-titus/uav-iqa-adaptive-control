#!/usr/bin/env python3


def clamp(value, minimum, maximum):
    return max(
        minimum,
        min(maximum, value),
    )


class PIDQualityController:

    def __init__(
        self,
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

        self.integral_limit = float(
            integral_limit
        )

        self.integral = 0.0
        self.previous_error = None

    def reset(self):

        self.integral = 0.0
        self.previous_error = None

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

        quality = float(quality)

        error = (
            self.quality_target
            - quality
        )

        self.integral += (
            error * dt
        )

        self.integral = clamp(
            self.integral,
            -self.integral_limit,
            self.integral_limit,
        )

        if self.previous_error is None:

            derivative = 0.0

        else:

            derivative = (
                error
                - self.previous_error
            ) / dt

        self.previous_error = error

        u = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        # Positive quality error means:
        #
        # Q < target
        #
        # therefore descend.
        altitude_change = -u

        altitude_change = clamp(
            altitude_change,
            -self.altitude_step_limit_m,
            self.altitude_step_limit_m,
        )

        target_altitude = clamp(
            altitude_m
            + altitude_change,
            self.min_altitude_m,
            self.max_altitude_m,
        )

        # For the first PID version, speed remains
        # independent of the PID loop.
        #
        # We will tune speed behaviour separately
        # after confirming altitude control.
        target_speed = clamp(
            speed_mps,
            self.min_speed_mps,
            self.max_speed_mps,
        )

        return {
            "target_altitude_m":
                target_altitude,

            "target_speed_mps":
                target_speed,

            "quality_error":
                error,

            "pid_output":
                u,

            "action":
                "pid",
        }
