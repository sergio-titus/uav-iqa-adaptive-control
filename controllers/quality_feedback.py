#!/usr/bin/env python3

import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


QUALITY_TOPIC = "/lar_iqa/score"


class QualityFeedback(Node):
    """
    Common LAR-IQA feedback interface.

    Fixed, PID, DDQN and PPO will all use this same source.
    """

    def __init__(
        self,
        target=0.65,
    ):
        super().__init__(
            "quality_feedback"
        )

        self.target = float(target)

        self.quality = None
        self.last_update_time = None

        self.subscription = (
            self.create_subscription(
                Float32,
                QUALITY_TOPIC,
                self._callback,
                10,
            )
        )

    def _callback(self, msg):

        self.quality = float(
            msg.data
        )

        self.last_update_time = (
            time.monotonic()
        )

    def available(self):
        return self.quality is not None

    def age_s(self):

        if self.last_update_time is None:
            return float("inf")

        return (
            time.monotonic()
            - self.last_update_time
        )

    def is_fresh(
        self,
        max_age_s=5.0,
    ):
        return (
            self.available()
            and
            self.age_s()
            <= float(max_age_s)
        )

    def error(self):

        if self.quality is None:
            return None

        return (
            self.target
            - self.quality
        )

    def good(self):

        if self.quality is None:
            return False

        return (
            self.quality
            >= self.target
        )
