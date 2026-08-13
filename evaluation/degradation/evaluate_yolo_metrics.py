#!/usr/bin/env python3

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from evaluation.degradation.generate_degradations import (
    DEGRADATION_FUNCTIONS,
)


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}


def list_images(root):
    root = Path(root)

    images = []

    for path in root.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ):
            images.append(path)

    return sorted(images)


def find_label(
    image_path,
    images_root,
    labels_root,
):
    relative = image_path.relative_to(
        images_root
    )

    label_path = (
        labels_root
        / relative.with_suffix(".txt")
    )

    return label_path


def write_dataset_yaml(
    path,
    images_dir,
    class_names,
):
    data = {
        "path": str(
            images_dir.parent
        ),
        "val": str(
            images_dir.name
        ),
        "names": class_names,
    }

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
        )


def extract_metrics(metrics):
    """
    Ultralytics compatibility helper.
    """

    result = {
        "precision": None,
        "recall": None,
        "map50": None,
        "map50_95": None,
    }

    box = getattr(
        metrics,
        "box",
        None,
    )

    if box is None:
        return result

    try:
        result["precision"] = float(
            box.mp
        )
    except Exception:
        pass

    try:
        result["recall"] = float(
            box.mr
        )
    except Exception:
        pass

    try:
        result["map50"] = float(
            box.map50
        )
    except Exception:
        pass

    try:
        result["map50_95"] = float(
            box.map
        )
    except Exception:
        pass

    return result


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate YOLO mAP/precision/recall "
            "under controlled image degradation."
        )
    )

    parser.add_argument(
        "--images_dir",
        required=True,
        help="Original YOLO validation/test images directory",
    )

    parser.add_argument(
        "--labels_dir",
        required=True,
        help="Matching YOLO labels directory",
    )

    parser.add_argument(
        "--data_yaml",
        required=True,
        help="Original YOLO dataset YAML",
    )

    parser.add_argument(
        "--weights",
        required=True,
    )

    parser.add_argument(
        "--work_dir",
        required=True,
        help="Temporary degraded YOLO dataset root",
    )

    parser.add_argument(
        "--output_csv",
        required=True,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    images_root = Path(
        args.images_dir
    )

    labels_root = Path(
        args.labels_dir
    )

    original_yaml = Path(
        args.data_yaml
    )

    weights = Path(
        args.weights
    )

    work_dir = Path(
        args.work_dir
    )

    output_csv = Path(
        args.output_csv
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    work_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not images_root.exists():
        raise FileNotFoundError(
            images_root
        )

    if not labels_root.exists():
        raise FileNotFoundError(
            labels_root
        )

    if not original_yaml.exists():
        raise FileNotFoundError(
            original_yaml
        )

    if not weights.exists():
        raise FileNotFoundError(
            weights
        )

    with original_yaml.open(
        "r",
        encoding="utf-8",
    ) as f:
        original_data = yaml.safe_load(f)

    class_names = original_data[
        "names"
    ]

    images = list_images(
        images_root
    )

    if args.max_images is not None:
        images = images[
            : int(args.max_images)
        ]

    if not images:
        raise RuntimeError(
            "No YOLO images found."
        )

    model = YOLO(
        str(weights)
    )

    rows = []

    # ========================================================
    # BENCHMARK CONDITIONS
    # ========================================================

    conditions = [
        ("clean", 0),
    ]

    for distortion in (
        DEGRADATION_FUNCTIONS.keys()
    ):
        for severity in range(
            1,
            6,
        ):
            conditions.append(
                (
                    distortion,
                    severity,
                )
            )

    # ========================================================
    # BUILD + VALIDATE EACH SUBSET
    # ========================================================

    for condition_index, (
        distortion,
        severity,
    ) in enumerate(
        conditions,
        start=1,
    ):

        print()
        print(
            "========================================"
        )
        print(
            f" YOLO CONDITION "
            f"{condition_index}/{len(conditions)}"
        )
        print(
            "========================================"
        )
        print(
            f"Distortion : {distortion}"
        )
        print(
            f"Severity   : {severity}"
        )

        subset_root = (
            work_dir
            / distortion
            / f"severity_{severity}"
        )

        subset_images = (
            subset_root
            / "images"
        )

        subset_labels = (
            subset_root
            / "labels"
        )

        if subset_root.exists():
            shutil.rmtree(
                subset_root
            )

        subset_images.mkdir(
            parents=True,
            exist_ok=True,
        )

        subset_labels.mkdir(
            parents=True,
            exist_ok=True,
        )

        import numpy as np

        rng = np.random.default_rng(
            int(args.seed)
        )

        copied = 0
        missing_labels = 0

        for image_path in images:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if image is None:
                continue

            relative = image_path.relative_to(
                images_root
            )

            output_image = (
                subset_images
                / relative
            )

            output_image.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if distortion == "clean":

                degraded = image

            else:

                function = (
                    DEGRADATION_FUNCTIONS[
                        distortion
                    ]
                )

                if distortion == (
                    "gaussian_noise"
                ):

                    degraded = function(
                        image,
                        severity,
                        rng,
                    )

                else:

                    degraded = function(
                        image,
                        severity,
                    )

            cv2.imwrite(
                str(output_image),
                degraded,
            )

            original_label = find_label(
                image_path,
                images_root,
                labels_root,
            )

            output_label = (
                subset_labels
                / relative.with_suffix(
                    ".txt"
                )
            )

            output_label.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if original_label.exists():

                shutil.copy2(
                    original_label,
                    output_label,
                )

            else:

                # Empty label = legitimate no-object image.
                output_label.write_text(
                    "",
                    encoding="utf-8",
                )

                missing_labels += 1

            copied += 1

        dataset_yaml = (
            subset_root
            / "data.yaml"
        )

        # Ultralytics expects labels in sibling
        # images/ and labels/ folders.
        data = {
            "path":
                str(subset_root),

            "val":
                "images",

            "names":
                class_names,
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

        val_kwargs = {
            "data":
                str(dataset_yaml),

            "imgsz":
                int(args.imgsz),

            "split":
                "val",

            "verbose":
                False,

            "plots":
                False,

            "save_json":
                False,
        }

        if args.device is not None:
            val_kwargs["device"] = (
                args.device
            )

        metrics = model.val(
            **val_kwargs
        )

        extracted = extract_metrics(
            metrics
        )

        row = {
            "distortion":
                distortion,

            "severity":
                severity,

            "num_images":
                copied,

            "missing_labels":
                missing_labels,

            "precision":
                extracted[
                    "precision"
                ],

            "recall":
                extracted[
                    "recall"
                ],

            "map50":
                extracted[
                    "map50"
                ],

            "map50_95":
                extracted[
                    "map50_95"
                ],
        }

        rows.append(
            row
        )

        print(
            f"Images     : {copied}"
        )
        print(
            f"Precision  : "
            f"{row['precision']}"
        )
        print(
            f"Recall     : "
            f"{row['recall']}"
        )
        print(
            f"mAP50      : "
            f"{row['map50']}"
        )
        print(
            f"mAP50-95   : "
            f"{row['map50_95']}"
        )

        # Save incrementally after every condition.
        with output_csv.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            fieldnames = [
                "distortion",
                "severity",
                "num_images",
                "missing_labels",
                "precision",
                "recall",
                "map50",
                "map50_95",
            ]

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(
                rows
            )

    print()
    print(
        "========================================"
    )
    print(
        " YOLO METRIC BENCHMARK COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Results: {output_csv}"
    )


if __name__ == "__main__":
    main()
