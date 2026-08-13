#!/usr/bin/env python3

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from torchvision import transforms
from torchvision.models import efficientnet_b3


ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# DATASET
# ============================================================

class ManifestDataset(Dataset):
    """
    Dataset for one distortion/severity condition.

    Ground-truth class is inferred from the original source
    image directory name.

    Expected source structure:

        dataset_root/
            Bacteria/
            Fungi/
            Healthy/
            Nematode/
            Pest/
            Phytopthora/
            Virus/
    """

    def __init__(
        self,
        rows,
        class_to_idx,
        transform,
    ):

        self.samples = []

        self.transform = transform
        self.class_to_idx = class_to_idx

        for row in rows:

            image_path = Path(
                row["output_image"]
            )

            source_path = Path(
                row["source_image"]
            )

            # Class name comes from the parent folder
            # of the original image.
            class_name = (
                source_path.parent.name
            )

            if class_name not in class_to_idx:

                raise ValueError(
                    f"Unknown CNN class '{class_name}' "
                    f"for source image: {source_path}"
                )

            label = int(
                class_to_idx[
                    class_name
                ]
            )

            self.samples.append(
                (
                    image_path,
                    label,
                    row,
                )
            )

    def __len__(self):
        return len(
            self.samples
        )

    def __getitem__(self, index):

        (
            image_path,
            label,
            row,
        ) = self.samples[index]

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        image = self.transform(
            image
        )

        return (
            image,
            label,
            str(image_path),
        )


# ============================================================
# MODEL
# ============================================================

def build_model(
    num_classes,
    checkpoint_path,
    device,
):
    """
    Recreate the same EfficientNet-B3 classifier used during
    training and load the saved state_dict.
    """

    model = efficientnet_b3(
        weights=None
    )

    in_features = (
        model.classifier[1]
        .in_features
    )

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes,
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        state_dict
    )

    model = model.to(
        device
    )

    model.eval()

    return model


# ============================================================
# METRICS
# ============================================================

def compute_metrics(
    y_true,
    y_pred,
):

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy":
            float(accuracy),

        "macro_precision":
            float(macro_precision),

        "macro_recall":
            float(macro_recall),

        "macro_f1":
            float(macro_f1),

        "weighted_precision":
            float(weighted_precision),

        "weighted_recall":
            float(weighted_recall),

        "weighted_f1":
            float(weighted_f1),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate EfficientNet-B3 disease classification "
            "under controlled image degradation."
        )
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help=(
            "Path to degradation_manifest.csv"
        ),
    )

    parser.add_argument(
        "--weights",
        required=True,
        help=(
            "Path to CNN best_model.pt"
        ),
    )

    parser.add_argument(
        "--classes",
        default=(
            "models/cnn/"
            "potato_cnn_classes.json"
        ),
    )

    parser.add_argument(
        "--config",
        default="configs/cnn.yaml",
    )

    parser.add_argument(
        "--output_csv",
        required=True,
    )

    parser.add_argument(
        "--predictions_csv",
        default=None,
        help=(
            "Optional per-image prediction CSV."
        ),
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--device",
        default=None,
        help=(
            "Examples: cuda, cuda:0, cpu. "
            "Default = automatic."
        ),
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional row limit for smoke testing."
        ),
    )

    args = parser.parse_args()

    manifest_path = Path(
        args.manifest
    )

    checkpoint_path = Path(
        args.weights
    )

    classes_path = (
        ROOT
        / args.classes
    )

    config_path = (
        ROOT
        / args.config
    )

    output_path = Path(
        args.output_csv
    )

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Manifest not found: "
            f"{manifest_path}"
        )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"CNN checkpoint not found: "
            f"{checkpoint_path}"
        )

    if not classes_path.exists():

        raise FileNotFoundError(
            f"Class file not found: "
            f"{classes_path}"
        )

    if not config_path.exists():

        raise FileNotFoundError(
            f"CNN config not found: "
            f"{config_path}"
        )

    # ========================================================
    # CONFIG
    # ========================================================

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        cfg = yaml.safe_load(
            f
        )["cnn"]

    image_size = int(
        cfg["image_size"]
    )

    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(
            cfg["batch_size"]
        )
    )

    num_workers = (
        int(args.num_workers)
        if args.num_workers is not None
        else int(
            cfg["num_workers"]
        )
    )

    # ========================================================
    # CLASSES
    # ========================================================

    with classes_path.open(
        "r",
        encoding="utf-8",
    ) as f:

        class_names = json.load(
            f
        )

    class_to_idx = {
        class_name: index
        for index, class_name
        in enumerate(
            class_names
        )
    }

    num_classes = len(
        class_names
    )

    # ========================================================
    # DEVICE
    # ========================================================

    if args.device is not None:

        device = torch.device(
            args.device
        )

    else:

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    print()
    print(
        "========================================"
    )
    print(
        " CNN DEGRADATION BENCHMARK"
    )
    print(
        "========================================"
    )
    print(
        f"Device       : {device}"
    )
    print(
        f"Model        : EfficientNet-B3"
    )
    print(
        f"Classes      : {num_classes}"
    )
    print(
        f"Image size   : {image_size}"
    )
    print(
        f"Batch size   : {batch_size}"
    )
    print(
        f"Checkpoint   : {checkpoint_path}"
    )
    print(
        "========================================"
    )
    print()

    # ========================================================
    # VALIDATION TRANSFORM
    # ========================================================
    #
    # Must match the validation/test transform used during
    # original CNN training.
    # ========================================================

    transform = transforms.Compose(
        [
            transforms.Resize(
                int(
                    image_size
                    * 1.15
                )
            ),

            transforms.CenterCrop(
                image_size
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )

    # ========================================================
    # MODEL
    # ========================================================

    print(
        "[CNN] loading model..."
    )

    model = build_model(
        num_classes=num_classes,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(
        "[CNN] model ready"
    )

    # ========================================================
    # MANIFEST
    # ========================================================

    with manifest_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:

        rows = list(
            csv.DictReader(
                f
            )
        )

    if args.limit is not None:

        rows = rows[
            : int(args.limit)
        ]

    if not rows:

        raise RuntimeError(
            "Manifest contains no rows."
        )

    # ========================================================
    # GROUP BY DISTORTION + SEVERITY
    # ========================================================

    groups = defaultdict(
        list
    )

    for row in rows:

        condition = (
            row["distortion"],
            int(
                row["severity"]
            ),
        )

        groups[
            condition
        ].append(
            row
        )

    conditions = sorted(
        groups.keys(),
        key=lambda x: (
            x[0] != "clean",
            x[0],
            x[1],
        ),
    )

    print(
        f"[CNN] conditions: "
        f"{len(conditions)}"
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metric_rows = []

    prediction_rows = []

    # ========================================================
    # CONDITION LOOP
    # ========================================================

    for condition_index, (
        distortion,
        severity,
    ) in enumerate(
        conditions,
        start=1,
    ):

        condition_rows = (
            groups[
                (
                    distortion,
                    severity,
                )
            ]
        )

        print()
        print(
            "----------------------------------------"
        )
        print(
            f"[CNN] condition "
            f"{condition_index}/"
            f"{len(conditions)}"
        )
        print(
            f"Distortion : {distortion}"
        )
        print(
            f"Severity   : {severity}"
        )
        print(
            f"Images     : "
            f"{len(condition_rows)}"
        )

        dataset = ManifestDataset(
            rows=condition_rows,
            class_to_idx=class_to_idx,
            transform=transform,
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(
                device.type
                == "cuda"
            ),
        )

        y_true = []
        y_pred = []

        # ====================================================
        # INFERENCE
        # ====================================================

        with torch.no_grad():

            for (
                images,
                labels,
                image_paths,
            ) in loader:

                images = images.to(
                    device,
                    non_blocking=True,
                )

                logits = model(
                    images
                )

                probabilities = (
                    torch.softmax(
                        logits,
                        dim=1,
                    )
                )

                confidences, predictions = (
                    probabilities.max(
                        dim=1
                    )
                )

                labels_np = (
                    labels
                    .cpu()
                    .numpy()
                )

                predictions_np = (
                    predictions
                    .cpu()
                    .numpy()
                )

                confidences_np = (
                    confidences
                    .cpu()
                    .numpy()
                )

                y_true.extend(
                    labels_np.tolist()
                )

                y_pred.extend(
                    predictions_np.tolist()
                )

                # ============================================
                # PER-IMAGE RESULTS
                # ============================================

                for (
                    image_path,
                    true_idx,
                    pred_idx,
                    confidence,
                ) in zip(
                    image_paths,
                    labels_np,
                    predictions_np,
                    confidences_np,
                ):

                    prediction_rows.append(
                        {
                            "output_image":
                                image_path,

                            "distortion":
                                distortion,

                            "severity":
                                severity,

                            "true_class_id":
                                int(
                                    true_idx
                                ),

                            "true_class":
                                class_names[
                                    int(
                                        true_idx
                                    )
                                ],

                            "predicted_class_id":
                                int(
                                    pred_idx
                                ),

                            "predicted_class":
                                class_names[
                                    int(
                                        pred_idx
                                    )
                                ],

                            "confidence":
                                float(
                                    confidence
                                ),

                            "correct":
                                int(
                                    true_idx
                                    == pred_idx
                                ),
                        }
                    )

        # ====================================================
        # METRICS
        # ====================================================

        metrics = compute_metrics(
            y_true,
            y_pred,
        )

        metric_row = {
            "distortion":
                distortion,

            "severity":
                severity,

            "num_images":
                len(
                    y_true
                ),

            **metrics,
        }

        metric_rows.append(
            metric_row
        )

        print(
            f"Accuracy        : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f"Macro Precision : "
            f"{metrics['macro_precision']:.4f}"
        )

        print(
            f"Macro Recall    : "
            f"{metrics['macro_recall']:.4f}"
        )

        print(
            f"Macro F1        : "
            f"{metrics['macro_f1']:.4f}"
        )

        # ====================================================
        # SAVE INCREMENTALLY
        # ====================================================

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            fieldnames = [
                "distortion",
                "severity",
                "num_images",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_precision",
                "weighted_recall",
                "weighted_f1",
            ]

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                metric_rows
            )

    # ========================================================
    # PER-IMAGE PREDICTIONS
    # ========================================================

    if (
        args.predictions_csv
        is not None
    ):

        predictions_path = Path(
            args.predictions_csv
        )

        predictions_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with predictions_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            fieldnames = [
                "output_image",
                "distortion",
                "severity",
                "true_class_id",
                "true_class",
                "predicted_class_id",
                "predicted_class",
                "confidence",
                "correct",
            ]

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                prediction_rows
            )

    print()
    print(
        "========================================"
    )
    print(
        " CNN BENCHMARK COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Conditions : "
        f"{len(metric_rows)}"
    )
    print(
        f"Metrics    : "
        f"{output_path}"
    )

    if (
        args.predictions_csv
        is not None
    ):

        print(
            f"Predictions: "
            f"{args.predictions_csv}"
        )


if __name__ == "__main__":
    main()
