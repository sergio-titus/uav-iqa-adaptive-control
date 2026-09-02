#!/usr/bin/env python3

"""
Final YOLO downstream degradation benchmark.

Frozen test set:
  evaluation/downstream_final/inputs/yolo/

Model:
  models/yolo/pobed_yolov8n_best.pt

Protocol:
  clean + 8 distortions x 5 severities = 41 conditions
  1076 held-out images per condition.

Each condition is evaluated as a COMPLETE YOLO dataset so that
precision, recall, mAP@50 and mAP@50:95 are dataset-level metrics.

Temporary degraded images are deleted after each condition.
Completed conditions are resumable from the output CSV.
"""

import sys
import time
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from ultralytics import YOLO


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "inputs"
    / "yolo"
)

IMAGES_ROOT = INPUT_ROOT / "images"
LABELS_ROOT = INPUT_ROOT / "labels"

WEIGHTS = (
    PROJECT_ROOT
    / "models"
    / "yolo"
    / "pobed_yolov8n_best.pt"
)

CLASSES_JSON = (
    PROJECT_ROOT
    / "models"
    / "yolo"
    / "pobed_yolo_classes.json"
)

CALIBRATION_CSV = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "calibration"
    / "csv"
    / "glotar_calibration_summary.csv"
)

OUT_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "results"
    / "yolo"
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS_CSV = (
    OUT_ROOT
    / "yolo_condition_metrics.csv"
)

WORK_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "_tmp_yolo"
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 20260901
IMGSZ = 640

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

SEVERITIES = [1, 2, 3, 4, 5]

CONDITIONS = [
    ("clean", 0)
]

for distortion in DISTORTIONS:
    for severity in SEVERITIES:
        CONDITIONS.append(
            (distortion, severity)
        )

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}


# ============================================================
# FROZEN DEGRADATION IMPLEMENTATION
# ============================================================

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

from evaluation.degradation.generate_degradations import (
    apply_degradation,
)


# ============================================================
# DATA
# ============================================================

images = sorted(
    p
    for p in IMAGES_ROOT.iterdir()
    if (
        p.is_file()
        and p.suffix.lower()
        in IMAGE_EXTENSIONS
    )
)

labels = sorted(
    LABELS_ROOT.glob("*.txt")
)

if len(images) != 1076:
    raise RuntimeError(
        f"Expected 1076 YOLO images, "
        f"found {len(images)}"
    )

if len(labels) != 1076:
    raise RuntimeError(
        f"Expected 1076 YOLO labels, "
        f"found {len(labels)}"
    )

for image in images:

    label = (
        LABELS_ROOT
        / image.with_suffix(".txt").name
    )

    if not label.exists():
        raise RuntimeError(
            f"Missing label for {image.name}"
        )


# ============================================================
# GLOTAR CALIBRATION LOOKUP
# ============================================================

calibration = pd.read_csv(
    CALIBRATION_CSV
)

calibration = calibration[
    calibration["dataset"]
    == "YOLO"
].copy()


def get_glotar_stats(
    distortion,
    severity,
):

    row = calibration[
        (
            calibration["distortion"]
            == distortion
        )
        &
        (
            calibration["severity"]
            == severity
        )
    ]

    if len(row) != 1:
        raise RuntimeError(
            "Missing/duplicate GloTAR "
            f"calibration for "
            f"{distortion} S{severity}"
        )

    row = row.iloc[0]

    return (
        float(row["mean_q"]),
        float(row["median_q"]),
        float(row["std_q"]),
    )


# ============================================================
# ULTRALYTICS METRICS
# ============================================================

def extract_metrics(metrics):

    box = getattr(
        metrics,
        "box",
        None,
    )

    if box is None:
        raise RuntimeError(
            "Ultralytics returned no box metrics."
        )

    return {
        "precision":
            float(box.mp),
        "recall":
            float(box.mr),
        "map50":
            float(box.map50),
        "map50_95":
            float(box.map),
    }


# ============================================================
# RESUME
# ============================================================

if METRICS_CSV.exists():

    previous = pd.read_csv(
        METRICS_CSV
    )

    completed = set(
        zip(
            previous["distortion"],
            previous["severity"],
        )
    )

    print(
        f"[RESUME] "
        f"{len(previous)} completed "
        f"condition(s)."
    )

else:

    completed = set()


# ============================================================
# MODEL
# ============================================================

print()
print("=" * 74)
print(" FINAL YOLO DEGRADATION BENCHMARK")
print("=" * 74)
print("Images     :", len(images))
print("Labels     :", len(labels))
print("Conditions :", len(CONDITIONS))
print("Weights    :", WEIGHTS)
print("Image size :", IMGSZ)
print("=" * 74)

model = YOLO(
    str(WEIGHTS)
)


# ============================================================
# TEMPORARY DATASET
# ============================================================

def build_condition_dataset(
    distortion,
    severity,
    condition_index,
):

    if WORK_ROOT.exists():
        shutil.rmtree(
            WORK_ROOT
        )

    temp_images = (
        WORK_ROOT
        / "images"
        / "test"
    )

    temp_labels = (
        WORK_ROOT
        / "labels"
        / "test"
    )

    temp_images.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_labels.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "  Building temporary dataset..."
    )

    build_start = time.perf_counter()

    for image_index, image_path in enumerate(
        images
    ):

        output_image = (
            temp_images
            / image_path.name
        )

        if distortion == "clean":

            # No recompression for clean images.
            # Symlink preserves exact source image.
            output_image.symlink_to(
                image_path
            )

        else:

            frame = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if frame is None:
                raise RuntimeError(
                    f"Could not read "
                    f"{image_path}"
                )

            local_seed = (
                SEED
                + condition_index
                * 100000
                + image_index
            )

            rng = np.random.default_rng(
                local_seed
            )

            degraded = apply_degradation(
                distortion=distortion,
                image=frame.copy(),
                severity=severity,
                rng=rng,
            )

            # PNG avoids adding an uncontrolled
            # second JPEG degradation.
            output_image = (
                temp_images
                / (
                    image_path.stem
                    + ".png"
                )
            )

            ok = cv2.imwrite(
                str(output_image),
                degraded,
            )

            if not ok:
                raise RuntimeError(
                    f"Failed writing "
                    f"{output_image}"
                )

        source_label = (
            LABELS_ROOT
            / image_path.with_suffix(
                ".txt"
            ).name
        )

        target_label = (
            temp_labels
            / (
                output_image.stem
                + ".txt"
            )
        )

        target_label.symlink_to(
            source_label
        )

        if (
            (image_index + 1) % 250
            == 0
            or image_index + 1
            == len(images)
        ):

            print(
                f"    "
                f"{image_index + 1}/"
                f"{len(images)}"
            )

    dataset_yaml = (
        WORK_ROOT
        / "data.yaml"
    )

    data = {
        "path":
            str(WORK_ROOT),
        "train":
            "images/test",
        "val":
            "images/test",
        "test":
            "images/test",
        "names": {
            0: "larvae",
            1: "adult_beetle",
            2: "egg_cluster",
        },
    }

    with dataset_yaml.open(
        "w",
        encoding="utf-8",
    ) as f:

        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
        )

    elapsed = (
        time.perf_counter()
        - build_start
    )

    print(
        f"  Dataset ready in "
        f"{elapsed:.1f} s"
    )

    return dataset_yaml


# ============================================================
# BENCHMARK LOOP
# ============================================================

overall_start = time.perf_counter()

for condition_index, (
    distortion,
    severity,
) in enumerate(
    CONDITIONS
):

    key = (
        distortion,
        severity,
    )

    if key in completed:

        print(
            f"\n[{condition_index + 1:02d}/"
            f"{len(CONDITIONS):02d}] "
            f"SKIP completed: "
            f"{distortion} S{severity}"
        )

        continue

    print()
    print("=" * 74)

    print(
        f"[{condition_index + 1:02d}/"
        f"{len(CONDITIONS):02d}] "
        f"{distortion} "
        f"severity={severity}"
    )

    print("=" * 74)

    condition_start = (
        time.perf_counter()
    )

    data_yaml = (
        build_condition_dataset(
            distortion,
            severity,
            condition_index,
        )
    )

    print(
        "  Running YOLO validation..."
    )

    val_start = (
        time.perf_counter()
    )

    result = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=IMGSZ,
        device="cpu",
        workers=0,
        batch=8,
        plots=False,
        save=False,
        verbose=False,
        project=str(
            OUT_ROOT
            / "_ultralytics"
        ),
        name=(
            f"{distortion}_s"
            f"{severity}"
        ),
        exist_ok=True,
    )

    validation_seconds = (
        time.perf_counter()
        - val_start
    )

    metrics = extract_metrics(
        result
    )

    (
        glotar_mean_q,
        glotar_median_q,
        glotar_std_q,
    ) = get_glotar_stats(
        distortion,
        severity,
    )

    condition_seconds = (
        time.perf_counter()
        - condition_start
    )

    row = pd.DataFrame([
        {
            "distortion":
                distortion,
            "severity":
                severity,
            "n_images":
                len(images),

            "glotar_mean_q":
                glotar_mean_q,
            "glotar_median_q":
                glotar_median_q,
            "glotar_std_q":
                glotar_std_q,

            "precision":
                metrics[
                    "precision"
                ],
            "recall":
                metrics[
                    "recall"
                ],
            "map50":
                metrics[
                    "map50"
                ],
            "map50_95":
                metrics[
                    "map50_95"
                ],

            "validation_seconds":
                validation_seconds,
            "condition_seconds":
                condition_seconds,
        }
    ])

    row.to_csv(
        METRICS_CSV,
        mode="a",
        header=not METRICS_CSV.exists(),
        index=False,
    )

    print()
    print(
        f"  GloTAR Q    : "
        f"{glotar_mean_q:.4f}"
    )

    print(
        f"  Precision   : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"  Recall      : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"  mAP@50      : "
        f"{metrics['map50']:.4f}"
    )

    print(
        f"  mAP@50:95   : "
        f"{metrics['map50_95']:.4f}"
    )

    print(
        f"  Eval time   : "
        f"{validation_seconds:.1f} s"
    )

    # --------------------------------------------------------
    # Delete temporary images after successful checkpoint.
    # --------------------------------------------------------

    if WORK_ROOT.exists():

        shutil.rmtree(
            WORK_ROOT
        )

    elapsed_total = (
        time.perf_counter()
        - overall_start
    )

    finished_now = (
        condition_index + 1
    )

    avg_condition = (
        elapsed_total
        / max(
            1,
            finished_now,
        )
    )

    remaining = (
        len(CONDITIONS)
        - finished_now
    )

    eta_min = (
        remaining
        * avg_condition
        / 60.0
    )

    print(
        f"  ETA ≈ {eta_min:.1f} min"
    )


# ============================================================
# FINAL CHECK / SUMMARY
# ============================================================

if WORK_ROOT.exists():

    shutil.rmtree(
        WORK_ROOT
    )

df = pd.read_csv(
    METRICS_CSV
)

df = (
    df.drop_duplicates(
        subset=[
            "distortion",
            "severity",
        ],
        keep="last",
    )
    .reset_index(
        drop=True
    )
)

# Restore canonical condition order.
order = {
    condition: index
    for index, condition
    in enumerate(CONDITIONS)
}

df["_order"] = [
    order[
        (
            row.distortion,
            int(row.severity),
        )
    ]
    for row in df.itertuples()
]

df = (
    df.sort_values(
        "_order"
    )
    .drop(
        columns="_order"
    )
)

df.to_csv(
    METRICS_CSV,
    index=False,
)

print()
print("=" * 74)
print(" YOLO BENCHMARK COMPLETE")
print("=" * 74)
print("Metrics:", METRICS_CSV)
print()

print(
    df[
        [
            "distortion",
            "severity",
            "glotar_mean_q",
            "precision",
            "recall",
            "map50",
            "map50_95",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print(
    f"Completed conditions: "
    f"{len(df)}/{len(CONDITIONS)}"
)

print("=" * 74)

