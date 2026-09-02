#!/usr/bin/env python3

"""
Final CNN downstream degradation benchmark.

Frozen test set:
    evaluation/downstream_final/inputs/cnn

Frozen model:
    models/cnn/potato_cnn_best.pth

Conditions:
    clean + 8 distortions x 5 severities = 41

Outputs:
    - per-image predictions
    - per-condition metrics
    - confusion matrices (CSV)
    - resumable checkpointing

No GloTAR inference is performed here.
GloTAR condition-level Q comes from the completed calibration.
"""

import sys
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET = (
    PROJECT_ROOT
    / "evaluation"
    / "downstream_final"
    / "inputs"
    / "cnn"
)

WEIGHTS = (
    PROJECT_ROOT
    / "models"
    / "cnn"
    / "potato_cnn_best.pth"
)

CLASSES_JSON = (
    PROJECT_ROOT
    / "models"
    / "cnn"
    / "potato_cnn_classes.json"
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
    / "cnn"
)

OUT_ROOT.mkdir(parents=True, exist_ok=True)

PREDICTIONS_CSV = (
    OUT_ROOT
    / "cnn_predictions.csv"
)

METRICS_CSV = (
    OUT_ROOT
    / "cnn_condition_metrics.csv"
)

CONFUSION_DIR = (
    OUT_ROOT
    / "confusion_matrices"
)

CONFUSION_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 20260901

np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(1)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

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

# ============================================================
# EXISTING FROZEN DEGRADATION IMPLEMENTATION
# ============================================================

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

from evaluation.degradation.generate_degradations import (
    apply_degradation,
)

# ============================================================
# MODEL
# ============================================================

classes = json.loads(
    CLASSES_JSON.read_text()
)

checkpoint = torch.load(
    WEIGHTS,
    map_location="cpu",
    weights_only=False,
)

arch = checkpoint.get(
    "architecture",
    "efficientnet_b0",
)

model = getattr(
    models,
    arch,
)(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(classes),
)

model.load_state_dict(
    checkpoint.get(
        "state_dict",
        checkpoint,
    )
)

model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    ),
])

# ============================================================
# CONDITIONS
# ============================================================

conditions = [
    ("clean", 0)
]

for distortion in DISTORTIONS:
    for severity in SEVERITIES:
        conditions.append(
            (
                distortion,
                severity,
            )
        )

# ============================================================
# IMAGE DISCOVERY
# ============================================================

images = []

for gt in classes:

    folder = DATASET / gt

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing CNN class folder: {folder}"
        )

    for path in sorted(
        folder.iterdir()
    ):

        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ):
            images.append(
                (
                    gt,
                    path,
                )
            )

if len(images) != 462:
    raise RuntimeError(
        f"Expected 462 CNN test images, found {len(images)}"
    )

# ============================================================
# CALIBRATION LOOKUP
# ============================================================

calibration = pd.read_csv(
    CALIBRATION_CSV
)

calibration = calibration[
    calibration["dataset"]
    == "CNN"
].copy()


def calibration_q(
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
            "Missing/duplicate GloTAR calibration "
            f"for {distortion} severity={severity}"
        )

    return {
        "mean_q":
            float(row.iloc[0]["mean_q"]),
        "median_q":
            float(row.iloc[0]["median_q"]),
        "std_q":
            float(row.iloc[0]["std_q"]),
    }


# ============================================================
# RESUME SUPPORT
# ============================================================

if PREDICTIONS_CSV.exists():

    existing = pd.read_csv(
        PREDICTIONS_CSV
    )

    completed = set(
        zip(
            existing["source_image"],
            existing["distortion"],
            existing["severity"],
        )
    )

    print(
        f"[RESUME] Existing predictions: "
        f"{len(existing)}"
    )

else:

    existing = pd.DataFrame()

    completed = set()

# ============================================================
# INFERENCE
# ============================================================

print()
print("=" * 72)
print(" FINAL CNN DEGRADATION BENCHMARK")
print("=" * 72)
print("Images     :", len(images))
print("Conditions :", len(conditions))
print(
    "Expected   :",
    len(images) * len(conditions),
    "predictions",
)
print("Architecture:", arch)
print("Classes    :", classes)
print("=" * 72)
print()

new_rows = []

start_time = time.perf_counter()
processed_now = 0

total_expected = (
    len(images)
    * len(conditions)
)

for condition_index, (
    distortion,
    severity,
) in enumerate(conditions):

    print(
        f"\n[{condition_index + 1:02d}/"
        f"{len(conditions):02d}] "
        f"{distortion} "
        f"severity={severity}"
    )

    for image_index, (
        gt,
        image_path,
    ) in enumerate(images):

        key = (
            str(image_path),
            distortion,
            severity,
        )

        if key in completed:
            continue

        bgr = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if bgr is None:
            raise RuntimeError(
                f"Could not read {image_path}"
            )

        if distortion == "clean":

            processed = bgr

        else:

            # Stable deterministic noise seed.
            # Same image/condition always receives
            # exactly the same degradation.
            local_seed = (
                SEED
                + condition_index * 100000
                + image_index
            )

            rng = np.random.default_rng(
                local_seed
            )

            processed = apply_degradation(
                distortion=distortion,
                image=bgr.copy(),
                severity=severity,
                rng=rng,
            )

        rgb = cv2.cvtColor(
            processed,
            cv2.COLOR_BGR2RGB,
        )

        pil = Image.fromarray(rgb)

        x = (
            transform(pil)
            .unsqueeze(0)
        )

        infer_start = time.perf_counter()

        with torch.inference_mode():

            logits = model(x)

            probs = torch.softmax(
                logits,
                dim=1,
            )[0]

        inference_ms = (
            time.perf_counter()
            - infer_start
        ) * 1000.0

        pred_idx = int(
            torch.argmax(probs)
        )

        pred = classes[
            pred_idx
        ]

        confidence = float(
            probs[pred_idx]
        )

        new_rows.append(
            {
                "source_image":
                    str(image_path),
                "ground_truth":
                    gt,
                "prediction":
                    pred,
                "confidence":
                    confidence,
                "correct":
                    pred == gt,
                "distortion":
                    distortion,
                "severity":
                    severity,
                "inference_ms":
                    inference_ms,
            }
        )

        processed_now += 1

        # Checkpoint every 100 new predictions.
        if len(new_rows) >= 100:

            chunk = pd.DataFrame(
                new_rows
            )

            chunk.to_csv(
                PREDICTIONS_CSV,
                mode="a",
                header=not PREDICTIONS_CSV.exists(),
                index=False,
            )

            new_rows = []

        if (
            (image_index + 1) % 100 == 0
            or image_index + 1
            == len(images)
        ):

            elapsed = (
                time.perf_counter()
                - start_time
            )

            rate = (
                processed_now / elapsed
                if elapsed > 0
                else 0.0
            )

            print(
                f"    {image_index + 1:3d}/"
                f"{len(images)} | "
                f"new={processed_now} | "
                f"{rate:.2f} img/s"
            )

# Flush remainder
if new_rows:

    pd.DataFrame(
        new_rows
    ).to_csv(
        PREDICTIONS_CSV,
        mode="a",
        header=not PREDICTIONS_CSV.exists(),
        index=False,
    )

# ============================================================
# LOAD COMPLETE PREDICTIONS
# ============================================================

df = pd.read_csv(
    PREDICTIONS_CSV
)

# Protect against accidental duplicate rows
df = (
    df.drop_duplicates(
        subset=[
            "source_image",
            "distortion",
            "severity",
        ],
        keep="last",
    )
    .reset_index(drop=True)
)

df.to_csv(
    PREDICTIONS_CSV,
    index=False,
)

if len(df) != total_expected:

    print(
        f"[WARNING] Expected {total_expected} "
        f"rows but found {len(df)}."
    )

# ============================================================
# CONDITION METRICS
# ============================================================

metric_rows = []

for distortion, severity in conditions:

    d = df[
        (
            df["distortion"]
            == distortion
        )
        &
        (
            df["severity"]
            == severity
        )
    ].copy()

    if len(d) == 0:
        continue

    y_true = d[
        "ground_truth"
    ].to_numpy()

    y_pred = d[
        "prediction"
    ].to_numpy()

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=classes,
            average="macro",
            zero_division=0,
        )
    )

    weighted_p, weighted_r, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=classes,
            average="weighted",
            zero_division=0,
        )
    )

    q_stats = calibration_q(
        distortion,
        severity,
    )

    metric_rows.append(
        {
            "distortion":
                distortion,
            "severity":
                severity,
            "n":
                len(d),

            "glotar_mean_q":
                q_stats["mean_q"],
            "glotar_median_q":
                q_stats["median_q"],
            "glotar_std_q":
                q_stats["std_q"],

            "accuracy":
                accuracy,

            "macro_precision":
                macro_p,
            "macro_recall":
                macro_r,
            "macro_f1":
                macro_f1,

            "weighted_precision":
                weighted_p,
            "weighted_recall":
                weighted_r,
            "weighted_f1":
                weighted_f1,

            "mean_confidence":
                d["confidence"].mean(),

            "mean_inference_ms":
                d["inference_ms"].mean(),
        }
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=classes,
    )

    cm_df = pd.DataFrame(
        cm,
        index=classes,
        columns=classes,
    )

    cm_name = (
        f"{distortion}_"
        f"s{severity}.csv"
    )

    cm_df.to_csv(
        CONFUSION_DIR
        / cm_name
    )

metrics = pd.DataFrame(
    metric_rows
)

metrics.to_csv(
    METRICS_CSV,
    index=False,
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 72)
print(" CNN BENCHMARK COMPLETE")
print("=" * 72)

print(
    "Predictions:",
    PREDICTIONS_CSV,
)

print(
    "Metrics    :",
    METRICS_CSV,
)

print()
print(
    metrics[
        [
            "distortion",
            "severity",
            "glotar_mean_q",
            "accuracy",
            "macro_f1",
            "weighted_f1",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print()
print("=" * 72)

