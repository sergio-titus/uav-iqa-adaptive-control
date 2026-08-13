#!/usr/bin/env python3

import time
import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge

from lar_iqa_scorer import LARIQAScorer


CAMERA_TOPIC = "/iris/gazebo_distorted_preview/image_raw"
SCORE_TOPIC = "/lar_iqa/score"

QUALITY_TARGET = 0.65


class LARIQANode(Node):

    def __init__(self):
        super().__init__("lar_iqa_node")

        self.bridge = CvBridge()
        self.scorer = LARIQAScorer()

        self.latest_frame = None
        self.latest_frame_id = 0

        self.lock = threading.Lock()
        self.running = True

        self.publisher = self.create_publisher(
            Float32,
            SCORE_TOPIC,
            10,
        )

        self.subscription = self.create_subscription(
            Image,
            CAMERA_TOPIC,
            self.image_callback,
            5,
        )

        self.worker = threading.Thread(
            target=self.inference_worker,
            daemon=True,
        )
        self.worker.start()

        self.get_logger().info(
            f"Camera       : {CAMERA_TOPIC}"
        )
        self.get_logger().info(
            f"Quality topic: {SCORE_TOPIC}"
        )
        self.get_logger().info(
            f"Q target     : {QUALITY_TARGET:.2f}"
        )

    def image_callback(self, msg):

        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )

            with self.lock:
                # Latest-frame-only buffer.
                #
                # If LAR-IQA is slower than the camera,
                # old frames are discarded automatically.
                self.latest_frame = frame
                self.latest_frame_id += 1

        except Exception as exc:
            self.get_logger().error(
                f"Image conversion failed: {exc}"
            )

    def inference_worker(self):

        last_processed_id = -1

        while self.running:

            frame = None
            frame_id = None

            with self.lock:

                if (
                    self.latest_frame is not None
                    and
                    self.latest_frame_id
                    != last_processed_id
                ):
                    frame = self.latest_frame
                    frame_id = self.latest_frame_id

            if frame is None:
                time.sleep(0.02)
                continue

            start = time.perf_counter()

            try:

                quality = float(
                    self.scorer.score(frame)
                )

                latency = (
                    time.perf_counter()
                    - start
                )

                msg = Float32()
                msg.data = quality

                self.publisher.publish(msg)

                state = (
                    "GOOD"
                    if quality >= QUALITY_TARGET
                    else "LOW"
                )

                self.get_logger().info(
                    f"Q={quality:.4f} "
                    f"[{state}] | "
                    f"inference={latency:.2f}s"
                )

            except Exception as exc:

                self.get_logger().error(
                    f"LAR-IQA inference failed: {exc}"
                )

            last_processed_id = frame_id

    def destroy_node(self):

        self.running = False

        if self.worker.is_alive():
            self.worker.join(timeout=2.0)

        super().destroy_node()


def main():

    rclpy.init()

    node = LARIQANode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
