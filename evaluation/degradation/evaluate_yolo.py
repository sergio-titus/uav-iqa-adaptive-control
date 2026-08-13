#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate YOLO detections on the "
            "degradation benchmark."
        )
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to degradation_manifest.csv",
    )

    parser.add_argument(
        "--weights",
        required=True,
        help="Path to YOLO weights (.pt or supported model)",
    )

    parser.add_argument(
        "--output_csv",
        required=True,
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Example: 0, cpu",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    manifest_path = Path(
        args.manifest
    )

    weights_path = Path(
        args.weights
    )

    output_path = Path(
        args.output_csv
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: "
            f"{manifest_path}"
        )

    if not weights_path.exists():
        raise FileNotFoundError(
            f"YOLO weights not found: "
            f"{weights_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOAD MANIFEST
    # ========================================================

    with manifest_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:

        rows = list(
            csv.DictReader(f)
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
    # MODEL
    # ========================================================

    print()
    print(
        "========================================"
    )
    print(
        " YOLO DEGRADATION BENCHMARK"
    )
    print(
        "========================================"
    )
    print(
        f"Samples : {len(rows)}"
    )
    print(
        f"Weights : {weights_path}"
    )
    print(
        f"Output  : {output_path}"
    )
    print(
        "========================================"
    )
    print()

    model = YOLO(
        str(weights_path)
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    fieldnames = [
        "source_image",
        "output_image",
        "distortion",
        "severity",
        "is_clean",

        "num_detections",
        "mean_confidence",
        "max_confidence",

        "class_ids",
        "confidences",
    ]

    successful = 0
    failed = 0

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for index, row in enumerate(
            rows,
            start=1,
        ):

            image_path = Path(
                row["output_image"]
            )

            num_detections = 0
            mean_confidence = 0.0
            max_confidence = 0.0

            class_ids = []
            confidences = []

            try:

                if not image_path.exists():
                    raise FileNotFoundError(
                        str(image_path)
                    )

                predict_kwargs = {
                    "source":
                        str(image_path),

                    "conf":
                        float(args.conf),

                    "iou":
                        float(args.iou),

                    "imgsz":
                        int(args.imgsz),

                    "verbose":
                        False,
                }

                if args.device is not None:
                    predict_kwargs[
                        "device"
                    ] = args.device

                results = model.predict(
                    **predict_kwargs
                )

                result = results[0]

                boxes = result.boxes

                if boxes is not None:

                    conf = (
                        boxes.conf
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    cls = (
                        boxes.cls
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    confidences = [
                        float(x)
                        for x in conf
                    ]

                    class_ids = [
                        int(x)
                        for x in cls
                    ]

                    num_detections = len(
                        confidences
                    )

                    if num_detections > 0:

                        mean_confidence = (
                            sum(confidences)
                            / num_detections
                        )

                        max_confidence = max(
                            confidences
                        )

                successful += 1

            except Exception as exc:

                print(
                    f"[WARN] YOLO failed: "
                    f"{image_path} | "
                    f"{exc}"
                )

                failed += 1

            writer.writerow(
                {
                    "source_image":
                        row["source_image"],

                    "output_image":
                        row["output_image"],

                    "distortion":
                        row["distortion"],

                    "severity":
                        row["severity"],

                    "is_clean":
                        row["is_clean"],

                    "num_detections":
                        num_detections,

                    "mean_confidence":
                        f"{mean_confidence:.8f}",

                    "max_confidence":
                        f"{max_confidence:.8f}",

                    "class_ids":
                        json.dumps(
                            class_ids
                        ),

                    "confidences":
                        json.dumps(
                            confidences
                        ),
                }
            )

            csv_file.flush()

            if (
                index % 50 == 0
                or index == len(rows)
            ):

                print(
                    f"[YOLO] "
                    f"{index}/{len(rows)} | "
                    f"ok={successful} | "
                    f"failed={failed}"
                )

    print()
    print(
        "========================================"
    )
    print(
        " YOLO BENCHMARK COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Successful : {successful}"
    )
    print(
        f"Failed     : {failed}"
    )
    print(
        f"Results    : {output_path}"
    )


if __name__ == "__main__":
    main()
