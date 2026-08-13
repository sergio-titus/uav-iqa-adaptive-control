import csv
import time
from pathlib import Path


class FlightLogger:
    """
    Common CSV logger for Fixed, PID, DDQN and PPO evaluation.

    All controllers use exactly the same output structure so
    their performance can be compared directly.
    """

    FIELDS = [
        "time_s",
        "step",
        "episode",
        "controller",

        "quality",
        "quality_error",
        "quality_age_s",
        "quality_fresh",

        "reward",
        "action",

        "altitude_m",
        "commanded_altitude_m",

        "ground_speed_mps",
        "commanded_speed_mps",

        "wind_mps",
        "wind_burst",

        "route_index",
        "route_direction",
        "turnaround_count",
        "distance_to_waypoint_m",
    ]

    def __init__(
        self,
        controller,
        output_path,
    ):

        self.controller = str(
            controller
        )

        self.output_path = Path(
            output_path
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.start_time = (
            time.monotonic()
        )

        self.file = self.output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=self.FIELDS,
        )

        self.writer.writeheader()
        self.file.flush()

        print(
            f"[LOGGER] {self.output_path}"
        )

    def log(self, info):

        quality = info.get(
            "quality"
        )

        quality_target = info.get(
            "quality_target",
            0.65,
        )

        if quality is None:
            quality_error = None
        else:
            quality_error = (
                float(quality_target)
                - float(quality)
            )

        row = {
            "time_s":
                round(
                    time.monotonic()
                    - self.start_time,
                    3,
                ),

            "step":
                info.get(
                    "step"
                ),

            "episode":
                info.get(
                    "episode"
                ),

            "controller":
                self.controller,

            "quality":
                quality,

            "quality_error":
                quality_error,

            "quality_age_s":
                info.get(
                    "quality_age_s"
                ),

            "quality_fresh":
                info.get(
                    "quality_fresh"
                ),

            "reward":
                info.get(
                    "reward"
                ),

            "action":
                info.get(
                    "action"
                ),

            "altitude_m":
                info.get(
                    "altitude_m"
                ),

            "commanded_altitude_m":
                info.get(
                    "commanded_altitude_m"
                ),

            "ground_speed_mps":
                info.get(
                    "ground_speed_mps"
                ),

            "commanded_speed_mps":
                info.get(
                    "commanded_speed_mps"
                ),

            "wind_mps":
                info.get(
                    "wind_mps"
                ),

            "wind_burst":
                info.get(
                    "wind_burst"
                ),

            "route_index":
                info.get(
                    "route_index"
                ),

            "route_direction":
                info.get(
                    "route_direction"
                ),

            "turnaround_count":
                info.get(
                    "turnaround_count"
                ),

            "distance_to_waypoint_m":
                info.get(
                    "distance_to_waypoint_m"
                ),
        }

        self.writer.writerow(
            row
        )

        self.file.flush()

    def close(self):

        if not self.file.closed:

            self.file.flush()
            self.file.close()

            print(
                f"[LOGGER] saved: "
                f"{self.output_path}"
            )
