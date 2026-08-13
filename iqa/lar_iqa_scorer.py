#!/usr/bin/env python3

import sys
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


# ============================================================
# CONFIGURATION
# ============================================================

LAR_ROOT = Path(
    os.environ.get(
        "LAR_IQA_ROOT",
        str(
            Path.home()
            / "LAR-IQA"
            / "LAR-IQA-main"
        ),
    )
)

MODEL_PATH = (
    LAR_ROOT
    / "pretrained"
    / "AIM_Training_2branche_KAN-Head.pt"
)

# Best result from CPU benchmark.
torch.set_num_threads(2)

# Make LAR-IQA repository modules importable.
sys.path.insert(
    0,
    str(LAR_ROOT)
)

from models.mobilenet_merged_with_kan import MobileNetMergedWithKAN


class LARIQAScorer:
    """
    Persistent CPU LAR-IQA scorer.

    Model is loaded ONCE.

    Input:
        OpenCV BGR image (numpy array)

    Output:
        scalar quality score, normally in approximately [0, 1]
    """

    def __init__(
        self,
        model_path=MODEL_PATH,
        color_space="RGB",
    ):
        self.device = torch.device("cpu")
        self.color_space = color_space

        print("[LAR-IQA] loading model...")

        self.model = MobileNetMergedWithKAN()

        state = torch.load(
            str(model_path),
            map_location=self.device,
        )

        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.transform_authentic = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.transform_synthetic = transforms.Compose([
            transforms.CenterCrop((1280, 1280)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("[LAR-IQA] model ready")
        print("[LAR-IQA] device: CPU")
        print("[LAR-IQA] torch threads: 2")

    def _prepare(self, frame_bgr):
        if frame_bgr is None:
            raise ValueError("frame_bgr is None")

        # ROS/OpenCV BGR -> RGB
        rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(rgb)

        if self.color_space == "HSV":
            arr = cv2.cvtColor(
                np.asarray(image),
                cv2.COLOR_RGB2HSV,
            )
            image = Image.fromarray(arr)

        elif self.color_space == "LAB":
            arr = cv2.cvtColor(
                np.asarray(image),
                cv2.COLOR_RGB2LAB,
            )
            image = Image.fromarray(arr)

        elif self.color_space == "YUV":
            arr = cv2.cvtColor(
                np.asarray(image),
                cv2.COLOR_RGB2YUV,
            )
            image = Image.fromarray(arr)

        authentic = (
            self.transform_authentic(image)
            .unsqueeze(0)
            .to(self.device)
        )

        synthetic = (
            self.transform_synthetic(image)
            .unsqueeze(0)
            .to(self.device)
        )

        return authentic, synthetic

    @torch.inference_mode()
    def score(self, frame_bgr):
        authentic, synthetic = self._prepare(
            frame_bgr
        )

        output = self.model(
            authentic,
            synthetic,
        )

        return float(output.item())


if __name__ == "__main__":
    # Simple test against repository sample image.
    path = (
        LAR_ROOT
        / "images"
        / "sample_img_demo.png"
    )

    frame = cv2.imread(str(path))

    scorer = LARIQAScorer()

    q = scorer.score(frame)

    print(f"LAR-IQA score: {q:.6f}")
