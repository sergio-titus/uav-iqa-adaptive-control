#!/usr/bin/env python3

import time
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from lar_iqa_scorer import LARIQAScorer


class LARIQAROS(Node):

    def __init__(self):
        super().__init__("lar_iqa_test_node")

        self.bridge = CvBridge()
        self.scorer = LARIQAScorer()

        self.latest_frame = None
        self.latest_stamp = 0.0

        self.lock = threading.Lock()
        self.running = True

        self.sub = self.create_subscription(
            Image,
            "/iris/gazebo_distorted_preview/image_raw",
            self.image_callback,
            10,
        )

        self.worker = threading.Thread(
            target=self.inference_loop,
            daemon=True,
        )
        self.worker.start()

        print()
        print("====================================")
        print(" LIVE ROS LAR-IQA TEST")
        print("====================================")
        print(
            "Topic:",
            "/iris/gazebo_distorted_preview/image_raw"
        )
        print("Device: CPU")
        print("Torch threads: 2")
        print()

    def image_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

            with self.lock:
                self.latest_frame = frame
                self.latest_stamp = time.time()

        except Exception as exc:
            self.get_logger().error(
                f"Image conversion error: {exc}"
            )

    def inference_loop(self):

        last_processed_stamp = -1.0

        while self.running:

            frame = None
            stamp = None

            with self.lock:
                if (
                    self.latest_frame is not None
                    and
                    self.latest_stamp != last_processed_stamp
                ):
                    frame = self.latest_frame.copy()
                    stamp = self.latest_stamp

            if frame is None:
                time.sleep(0.02)
                continue

            t0 = time.perf_counter()

            try:
                q = self.scorer.score(frame)

                dt = time.perf_counter() - t0

                print(
                    f"LAR-IQA={q:.4f} | "
                    f"time={dt:.3f}s | "
                    f"FPS={1.0/dt:.2f}"
                )

            except Exception as exc:
                print(
                    f"[ERROR] inference failed: {exc}"
                )

            last_processed_stamp = stamp

    def destroy_node(self):
        self.running = False
        super().destroy_node()


def main():

    rclpy.init()

    node = LARIQAROS()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
