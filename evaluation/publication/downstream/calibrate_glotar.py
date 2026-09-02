#!/usr/bin/env python3

"""
GloTAR degradation calibration for the final downstream benchmark.

Purpose
-------
1. Select a deterministic subset of the frozen YOLO and CNN test sets.
2. Apply the existing eight degradation families at severities 1..5.
3. Score clean and degraded images using EXACTLY the same GloTAR
   model/preprocessing/normalization as the flight ROS node.
4. Save per-image scores, aggregate statistics, and calibration figures.

This script does NOT run YOLO or CNN inference.
It does NOT modify the frozen input datasets.
"""

import sys
import time
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt

from PIL import Image as PILImage


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "inputs"
)

YOLO_IMAGES = INPUT_ROOT / "yolo" / "images"
CNN_ROOT = INPUT_ROOT / "cnn"

OUT_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "calibration"
)

CSV_DIR = OUT_ROOT / "csv"
FIG_DIR = OUT_ROOT / "figures"
SAMPLE_DIR = OUT_ROOT / "visual_samples"

CSV_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIXED CALIBRATION SETTINGS
# ============================================================

SEED = 20260901

# Keep calibration reasonably small.
# Full benchmark comes later.
N_YOLO = 30
N_CNN_PER_CLASS = 5

SEVERITIES = [1, 2, 3, 4, 5]

DISTORTIONS = [
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "exposure_dark",
    "exposure_bright",
    "contrast_reduction",
    "jpeg",
    "low_resolution",
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


# ============================================================
# REUSE EXISTING DEGRADATION IMPLEMENTATION
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.degradation.generate_degradations import (
    apply_degradation,
)


# ============================================================
# GLOTAR MODEL
# ============================================================

MODEL_ROOT = Path(
    "/home/koffi01/ros2_ws/src/lightweight-multidomain-nr-iqa"
)

if not MODEL_ROOT.exists():
    raise FileNotFoundError(
        f"GloTAR repository not found: {MODEL_ROOT}"
    )

sys.path.insert(0, str(MODEL_ROOT))

from src.models.global_target_iqa import GlobalTargetIQAModel
from src.saliency import saliency_region_proposals
from src.datasets import default_transform


torch.set_num_threads(1)


class GloTARScorer:

    def __init__(self):

        config_path = MODEL_ROOT / "configs" / "default.yaml"
        weights_path = (
            MODEL_ROOT
            / "weights"
            / "multidomain_iqa.pt"
        )

        print("[GloTAR] config :", config_path)
        print("[GloTAR] weights:", weights_path)

        with config_path.open("r") as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cpu")

        start = time.perf_counter()

        self.model = GlobalTargetIQAModel(
            self.cfg,
            use_distributional_head=False,
        ).to(self.device)

        checkpoint = torch.load(
            weights_path,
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

        print(
            f"[GloTAR] loaded in "
            f"{time.perf_counter() - start:.2f} s"
        )

        print(
            f"[GloTAR] max salient regions: "
            f"{self.max_regions}"
        )

    def prepare_inputs(self, frame_bgr):

        rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        image = PILImage.fromarray(rgb)

        # Global branch
        g = (
            self.global_tf(image)
            .unsqueeze(0)
            .to(self.device)
        )

        # Salient target regions
        boxes = saliency_region_proposals(
            np.array(image),
            max_regions=self.max_regions,
        )[:self.max_regions]

        crops = []

        for x1, y1, x2, y2 in boxes:

            crop = image.crop(
                (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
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

        # Exact flight-node zero padding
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

    def score(self, frame_bgr):

        start = time.perf_counter()

        g, t = self.prepare_inputs(
            frame_bgr
        )

        with torch.inference_mode():

            pred, _ = self.model(
                g,
                t,
            )

        mos = float(
            pred.squeeze().cpu()
        )

        # EXACT flight normalization
        q = float(
            np.clip(
                (mos - 1.0) / 4.0,
                0.0,
                1.0,
            )
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000.0

        return mos, q, latency_ms


# ============================================================
# DATASET DISCOVERY
# ============================================================

def is_image(path):

    return (
        path.is_file()
        and path.suffix.lower()
        in IMAGE_EXTENSIONS
    )


def deterministic_select(paths, n, rng):

    paths = sorted(paths)

    if len(paths) <= n:
        return paths

    indices = rng.choice(
        len(paths),
        size=n,
        replace=False,
    )

    indices = sorted(
        int(i) for i in indices
    )

    return [
        paths[i]
        for i in indices
    ]


def select_calibration_images():

    rng = np.random.default_rng(SEED)

    # --------------------------------------------------------
    # YOLO
    # --------------------------------------------------------

    yolo_all = [
        p
        for p in YOLO_IMAGES.iterdir()
        if is_image(p)
    ]

    yolo_selected = deterministic_select(
        yolo_all,
        N_YOLO,
        rng,
    )

    records = []

    for path in yolo_selected:

        records.append(
            {
                "dataset": "YOLO",
                "class_name": "",
                "image_path": path,
            }
        )

    # --------------------------------------------------------
    # CNN: class-balanced subset
    # --------------------------------------------------------

    for class_dir in sorted(CNN_ROOT.iterdir()):

        if not class_dir.is_dir():
            continue

        images = [
            p
            for p in class_dir.iterdir()
            if is_image(p)
        ]

        selected = deterministic_select(
            images,
            N_CNN_PER_CLASS,
            rng,
        )

        for path in selected:

            records.append(
                {
                    "dataset": "CNN",
                    "class_name": class_dir.name,
                    "image_path": path,
                }
            )

    return records


# ============================================================
# VISUAL SAMPLE SAVING
# ============================================================

def save_visual_sample(
    dataset,
    source_path,
    distortion,
    severity,
    image,
):

    # Save only one example per
    # dataset/distortion/severity.
    folder = (
        SAMPLE_DIR
        / dataset.lower()
        / distortion
    )

    folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        folder
        / f"severity_{severity}.jpg"
    )

    if not output.exists():

        cv2.imwrite(
            str(output),
            image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95,
            ],
        )


# ============================================================
# MAIN CALIBRATION
# ============================================================

def main():

    print()
    print("=" * 70)
    print(" GloTAR FINAL DEGRADATION CALIBRATION")
    print("=" * 70)

    print(f"Project       : {PROJECT_ROOT}")
    print(f"YOLO input    : {YOLO_IMAGES}")
    print(f"CNN input     : {CNN_ROOT}")
    print(f"Output        : {OUT_ROOT}")
    print(f"Seed          : {SEED}")
    print()

    records = select_calibration_images()

    yolo_count = sum(
        r["dataset"] == "YOLO"
        for r in records
    )

    cnn_count = sum(
        r["dataset"] == "CNN"
        for r in records
    )

    print(
        f"Calibration originals: "
        f"{len(records)}"
    )

    print(
        f"  YOLO: {yolo_count}"
    )

    print(
        f"  CNN : {cnn_count}"
    )

    expected_per_image = (
        1
        + len(DISTORTIONS)
        * len(SEVERITIES)
    )

    expected_total = (
        len(records)
        * expected_per_image
    )

    print(
        f"Conditions/image: "
        f"{expected_per_image}"
    )

    print(
        f"Expected scores : "
        f"{expected_total}"
    )

    print()

    scorer = GloTARScorer()

    output_csv = (
        CSV_DIR
        / "glotar_calibration_per_image.csv"
    )

    fieldnames = [
        "dataset",
        "class_name",
        "source_image",
        "distortion",
        "severity",
        "is_clean",
        "mos",
        "glotar_q",
        "latency_ms",
    ]

    total_done = 0
    total_latency = 0.0

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for image_index, record in enumerate(
            records
        ):

            image_path = record[
                "image_path"
            ]

            frame = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if frame is None:
                print(
                    "[WARN] could not read:",
                    image_path,
                )
                continue

            # =================================================
            # CLEAN
            # =================================================

            mos, q, latency = scorer.score(
                frame
            )

            writer.writerow(
                {
                    "dataset":
                        record["dataset"],
                    "class_name":
                        record["class_name"],
                    "source_image":
                        str(image_path),
                    "distortion":
                        "clean",
                    "severity":
                        0,
                    "is_clean":
                        True,
                    "mos":
                        f"{mos:.8f}",
                    "glotar_q":
                        f"{q:.8f}",
                    "latency_ms":
                        f"{latency:.3f}",
                }
            )

            total_done += 1
            total_latency += latency

            # =================================================
            # DEGRADED CONDITIONS
            # =================================================

            for distortion_index, distortion in enumerate(
                DISTORTIONS
            ):

                for severity in SEVERITIES:

                    # Deterministic noise generation.
                    local_seed = (
                        SEED
                        + image_index * 1000
                        + distortion_index * 100
                        + severity
                    )

                    local_rng = np.random.default_rng(
                        local_seed
                    )

                    degraded = apply_degradation(
                        distortion=distortion,
                        image=frame.copy(),
                        severity=severity,
                        rng=local_rng,
                    )

                    mos, q, latency = scorer.score(
                        degraded
                    )

                    writer.writerow(
                        {
                            "dataset":
                                record["dataset"],
                            "class_name":
                                record["class_name"],
                            "source_image":
                                str(image_path),
                            "distortion":
                                distortion,
                            "severity":
                                severity,
                            "is_clean":
                                False,
                            "mos":
                                f"{mos:.8f}",
                            "glotar_q":
                                f"{q:.8f}",
                            "latency_ms":
                                f"{latency:.3f}",
                        }
                    )

                    total_done += 1
                    total_latency += latency

                    # Save one representative visual image
                    # for each dataset/distortion/severity.
                    if image_index == (
                        0
                        if record["dataset"] == "YOLO"
                        else yolo_count
                    ):
                        save_visual_sample(
                            record["dataset"],
                            image_path,
                            distortion,
                            severity,
                            degraded,
                        )

            f.flush()

            mean_latency = (
                total_latency
                / max(total_done, 1)
            )

            remaining = (
                expected_total
                - total_done
            )

            eta_min = (
                remaining
                * mean_latency
                / 1000.0
                / 60.0
            )

            print(
                f"[{image_index + 1:03d}/"
                f"{len(records):03d}] "
                f"{record['dataset']:<4} "
                f"{image_path.name:<25} | "
                f"scores={total_done:4d}/"
                f"{expected_total} | "
                f"mean={mean_latency:.1f} ms | "
                f"ETA≈{eta_min:.1f} min"
            )

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    df = pd.read_csv(
        output_csv
    )

    aggregate = (
        df.groupby(
            [
                "dataset",
                "distortion",
                "severity",
            ],
            as_index=False,
        )
        .agg(
            n=("glotar_q", "size"),
            mean_q=("glotar_q", "mean"),
            median_q=("glotar_q", "median"),
            std_q=("glotar_q", "std"),
            min_q=("glotar_q", "min"),
            max_q=("glotar_q", "max"),
            mean_mos=("mos", "mean"),
            mean_latency_ms=(
                "latency_ms",
                "mean",
            ),
        )
    )

    aggregate_csv = (
        CSV_DIR
        / "glotar_calibration_summary.csv"
    )

    aggregate.to_csv(
        aggregate_csv,
        index=False,
    )

    # ========================================================
    # NORMALIZED CHANGE RELATIVE TO CLEAN
    # ========================================================

    clean_means = (
        aggregate[
            aggregate["distortion"]
            == "clean"
        ][
            [
                "dataset",
                "mean_q",
            ]
        ]
        .rename(
            columns={
                "mean_q":
                    "clean_mean_q"
            }
        )
    )

    aggregate = aggregate.merge(
        clean_means,
        on="dataset",
        how="left",
    )

    aggregate["delta_q"] = (
        aggregate["mean_q"]
        - aggregate["clean_mean_q"]
    )

    aggregate[
        "relative_q_change_pct"
    ] = (
        100.0
        * aggregate["delta_q"]
        / aggregate["clean_mean_q"]
    )

    aggregate.to_csv(
        aggregate_csv,
        index=False,
    )

    # ========================================================
    # PAPER-STYLE CALIBRATION FIGURES
    # ========================================================

    for dataset in [
        "YOLO",
        "CNN",
    ]:

        subset = aggregate[
            aggregate["dataset"]
            == dataset
        ]

        clean_row = subset[
            subset["distortion"]
            == "clean"
        ]

        clean_q = float(
            clean_row["mean_q"].iloc[0]
        )

        fig, axes = plt.subplots(
            4,
            2,
            figsize=(10, 13),
            sharex=True,
        )

        axes = axes.flatten()

        for ax, distortion in zip(
            axes,
            DISTORTIONS,
        ):

            d = subset[
                subset["distortion"]
                == distortion
            ].sort_values(
                "severity"
            )

            x = d[
                "severity"
            ].to_numpy()

            y = d[
                "mean_q"
            ].to_numpy()

            sd = (
                d["std_q"]
                .fillna(0.0)
                .to_numpy()
            )

            ax.plot(
                x,
                y,
                marker="o",
                linewidth=1.6,
            )

            ax.fill_between(
                x,
                y - sd,
                y + sd,
                alpha=0.15,
            )

            ax.axhline(
                clean_q,
                linestyle="--",
                linewidth=1.0,
                label="Clean mean",
            )

            # Reference used by controller experiment.
            ax.axhline(
                0.45,
                linestyle=":",
                linewidth=1.0,
                label="Q target = 0.45",
            )

            ax.set_title(
                distortion.replace(
                    "_",
                    " ",
                ).title()
            )

            ax.set_ylabel(
                "GloTAR Q"
            )

            ax.grid(
                alpha=0.25
            )

            ax.set_xticks(
                SEVERITIES
            )

        axes[-2].set_xlabel(
            "Degradation severity"
        )

        axes[-1].set_xlabel(
            "Degradation severity"
        )

        handles, labels = (
            axes[0]
            .get_legend_handles_labels()
        )

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
        )

        fig.suptitle(
            f"GloTAR Degradation Calibration — "
            f"{dataset}",
            y=0.995,
        )

        fig.tight_layout(
            rect=[
                0,
                0,
                1,
                0.975,
            ]
        )

        png_path = (
            FIG_DIR
            / f"{dataset.lower()}_glotar_calibration.png"
        )

        pdf_path = (
            FIG_DIR
            / f"{dataset.lower()}_glotar_calibration.pdf"
        )

        fig.savefig(
            png_path,
            dpi=300,
            bbox_inches="tight",
        )

        fig.savefig(
            pdf_path,
            bbox_inches="tight",
        )

        plt.close(fig)

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print(" CALIBRATION COMPLETE")
    print("=" * 70)

    print(
        f"Per-image CSV : {output_csv}"
    )

    print(
        f"Summary CSV   : {aggregate_csv}"
    )

    print(
        f"Figures       : {FIG_DIR}"
    )

    print(
        f"Visual samples: {SAMPLE_DIR}"
    )

    print()

    for dataset in [
        "YOLO",
        "CNN",
    ]:

        print()
        print(
            f"===== {dataset} ====="
        )

        s = aggregate[
            aggregate["dataset"]
            == dataset
        ]

        clean = s[
            s["distortion"]
            == "clean"
        ]

        print(
            "Clean mean Q:",
            f"{clean['mean_q'].iloc[0]:.4f}",
        )

        for distortion in DISTORTIONS:

            d = s[
                s["distortion"]
                == distortion
            ].sort_values(
                "severity"
            )

            values = " | ".join(
                f"S{int(row.severity)}="
                f"{row.mean_q:.4f}"
                for row
                in d.itertuples()
            )

            print(
                f"{distortion:<20} "
                f"{values}"
            )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
