#!/usr/bin/env python3


class FixedAltitudeController:

    def __init__(
        self,
        altitude_m=20.0,
        speed_mps=4.0,
    ):
        self.altitude_m = float(
            altitude_m
        )

        self.speed_mps = float(
            speed_mps
        )

    def reset(self):
        pass

    def update(
        self,
        quality,
        altitude_m,
        speed_mps,
        dt,
    ):
        """
        Fixed baseline.

        Quality is observed/logged but does not
        modify altitude or speed.
        """

        return {
            "target_altitude_m":
                self.altitude_m,

            "target_speed_mps":
                self.speed_mps,

            "action":
                "fixed",
        }
