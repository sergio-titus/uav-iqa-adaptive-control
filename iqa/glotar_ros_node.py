#!/usr/bin/env python3

import sys
import time
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge
from PIL import Image as PILImage


# ============================================================
# CPU configuration
# ============================================================

torch.set_num_threads(1)


# ============================================================
# External GloTAR IQA repository
# ============================================================

MODEL_ROOT = Path(
    "/home/koffi01/ros2_ws/src/lightweight-multidomain-nr-iqa"
)

sys.path.insert(0, str(MODEL_ROOT))

from src.models.global_target_iqa import GlobalTargetIQAModel
from src.saliency import saliency_region_proposals
from src.datasets import default_transform


# ============================================================
# ROS topics
# ============================================================

CAMERA_TOPIC = "/iris/gazebo_distorted_preview/image_raw"

# Keep old topic temporarily so RL environment needs no changes.
SCORE_TOPIC = "/lar_iqa/score"

LATENCY_TOPIC = "/glotar/latency_ms"


class GloTARIQANode(Node):

    def __init__(self):

        super().__init__("glotar_iqa_node")

        self.bridge = CvBridge()

        # ----------------------------------------------------
        # Load model configuration
        # ----------------------------------------------------

        config_path = MODEL_ROOT / "configs/default.yaml"

        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cpu")

        self.get_logger().info(
            "Loading lightweight multi-domain NR-IQA model..."
        )

        t0 = time.perf_counter()

        self.model = GlobalTargetIQAModel(
            self.cfg,
            use_distributional_head=False
        ).to(self.device)

        checkpoint = torch.load(
            MODEL_ROOT / "weights/multidomain_iqa.pt",
            map_location=self.device,
            weights_only=False,
        )

        state = (
            checkpoint["model"]
            if isinstance(checkpoint, dict)
            and "model" in checkpoint
            else checkpoint
        )

        self.model.load_state_dict(state)
        self.model.eval()

        self.get_logger().info(
            f"Model loaded in {time.perf_counter() - t0:.2f} s"
        )

        # ----------------------------------------------------
        # Preprocessing
        # ----------------------------------------------------

        self.global_tf = default_transform(
            tuple(
                self.cfg["preprocessing"]
                ["global_branch_resize"]
            )
        )

        self.target_tf = default_transform(
            tuple(
                self.cfg["preprocessing"]
                ["target_branch_crop"]
            )
        )

        self.max_regions = int(
            self.cfg["preprocessing"]
            ["max_target_regions_per_image"]
        )

        # ----------------------------------------------------
        # ROS interfaces
        # ----------------------------------------------------

        self.score_pub = self.create_publisher(
            Float32,
            SCORE_TOPIC,
            10
        )

        self.latency_pub = self.create_publisher(
            Float32,
            LATENCY_TOPIC,
            10
        )

        self.subscription = self.create_subscription(
            Image,
            CAMERA_TOPIC,
            self.image_callback,
            1
        )

        # ----------------------------------------------------
        # Latest-frame-only buffer
        # ----------------------------------------------------

        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_frame_id = 0

        self.processed_frame_id = -1

        self.running = True

        self.worker = threading.Thread(
            target=self.worker_loop,
            daemon=True
        )

        self.worker.start()

        self.get_logger().info(
            f"Camera topic : {CAMERA_TOPIC}"
        )

        self.get_logger().info(
            f"Score topic  : {SCORE_TOPIC}"
        )

        self.get_logger().info(
            f"Max regions  : {self.max_regions}"
        )

        self.get_logger().info(
            "CPU threads  : 1"
        )

    # ========================================================
    # Camera callback
    # ========================================================

    def image_callback(self, msg):

        try:

            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8"
            )

            with self.lock:

                self.latest_frame = frame
                self.latest_frame_id += 1

        except Exception as exc:

            self.get_logger().error(
                f"Camera conversion failed: {exc}"
            )

    # ========================================================
    # IQA preprocessing
    # ========================================================

    def prepare_inputs(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = PILImage.fromarray(rgb)

        # Global branch
        g = (
            self.global_tf(image)
            .unsqueeze(0)
            .to(self.device)
        )

        # Salient regions
        boxes = saliency_region_proposals(
            np.array(image),
            max_regions=self.max_regions
        )[:self.max_regions]

        crops = []

        for x1, y1, x2, y2 in boxes:

            crop = image.crop(
                (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                )
            )

            crops.append(
                self.target_tf(crop)
            )

        if not crops:

            crops = [
                self.target_tf(image)
            ]

        template = crops[0]

        while len(crops) < self.max_regions:

            crops.append(
                torch.zeros_like(template)
            )

        t = (
            torch.stack(
                crops[:self.max_regions]
            )
            .unsqueeze(0)
            .to(self.device)
        )

        return g, t

    # ========================================================
    # IQA scoring
    # ========================================================

    def score_frame(self, frame):

        start = time.perf_counter()

        g, t = self.prepare_inputs(frame)

        with torch.inference_mode():

            pred, _ = self.model(
                g,
                t
            )

        mos = float(
            pred.squeeze().cpu()
        )

        q = float(
            np.clip(
                (mos - 1.0) / 4.0,
                0.0,
                1.0
            )
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000.0

        return mos, q, latency_ms

    # ========================================================
    # Background worker
    # ========================================================

    def worker_loop(self):

        while self.running:

            frame = None
            frame_id = None

            with self.lock:

                if (
                    self.latest_frame is not None
                    and self.latest_frame_id
                    != self.processed_frame_id
                ):

                    frame = self.latest_frame.copy()
                    frame_id = self.latest_frame_id

            if frame is None:

                time.sleep(0.005)
                continue

            try:

                mos, q, latency_ms = (
                    self.score_frame(frame)
                )

                score_msg = Float32()
                score_msg.data = q

                self.score_pub.publish(
                    score_msg
                )

                latency_msg = Float32()
                latency_msg.data = latency_ms

                self.latency_pub.publish(
                    latency_msg
                )

                self.get_logger().info(
                    f"Q={q:.4f} | "
                    f"MOS={mos:.4f} | "
                    f"latency={latency_ms:.1f} ms"
                )

            except Exception as exc:

                self.get_logger().error(
                    f"IQA inference failed: {exc}"
                )

            self.processed_frame_id = (
                frame_id
            )

    # ========================================================
    # Shutdown
    # ========================================================

    def destroy_node(self):

        self.running = False

        if self.worker.is_alive():

            self.worker.join(
                timeout=2.0
            )

        super().destroy_node()


def main():

    rclpy.init()

    node = GloTARIQANode()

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
