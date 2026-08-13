#!/usr/bin/env python3
import cv2
import argparse
import csv
import time
from pathlib import Path

from iqa.lar_iqa_scorer import LARIQAScorer


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Score degradation benchmark images "
            "with LAR-IQA."
        )
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to degradation_manifest.csv",
    )

    parser.add_argument(
        "--output_csv",
        required=True,
        help="Output CSV containing LAR-IQA scores",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of rows for smoke testing",
    )

    args = parser.parse_args()

    manifest_path = Path(
        args.manifest
    )

    output_path = Path(
        args.output_csv
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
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

    print()
    print(
        "========================================"
    )
    print(
        " LAR-IQA DEGRADATION BENCHMARK"
    )
    print(
        "========================================"
    )
    print(
        f"Manifest : {manifest_path}"
    )
    print(
        f"Samples  : {len(rows)}"
    )
    print(
        f"Output   : {output_path}"
    )
    print(
        "========================================"
    )
    print()

    # ========================================================
    # MODEL
    # ========================================================

    scorer = LARIQAScorer()

    # ========================================================
    # OUTPUT
    # ========================================================

    fieldnames = [
        "source_image",
        "output_image",
        "distortion",
        "severity",
        "is_clean",
        "lar_iqa_score",
        "inference_time_s",
    ]

    total_time = 0.0
    success = 0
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

            score = ""
            inference_time = ""

            if not image_path.exists():

                print(
                    f"[WARN] missing image: "
                    f"{image_path}"
                )

                failed += 1

            else:

                try:

                    frame_bgr = cv2.imread(
                      str(image_path),
                      cv2.IMREAD_COLOR,
                    )

                    if frame_bgr is None:
                       raise RuntimeError(
                          f"Could not read image: "
                          f"{image_path}"
                        )

                    t0 = time.perf_counter()

                    score = scorer.score(
                        frame_bgr
                    )  
                    dt = (
                        time.perf_counter()
                        - t0
                    )

                    inference_time = dt

                    total_time += dt
                    success += 1

                except Exception as exc:

                    print(
                        f"[WARN] scoring failed: "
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

                    "lar_iqa_score":
                        (
                            f"{float(score):.8f}"
                            if score != ""
                            else ""
                        ),

                    "inference_time_s":
                        (
                            f"{float(inference_time):.6f}"
                            if inference_time != ""
                            else ""
                        ),
                }
            )

            csv_file.flush()

            if (
                index % 25 == 0
                or index == len(rows)
            ):

                mean_time = (
                    total_time
                    / max(
                        success,
                        1,
                    )
                )

                fps = (
                    1.0 / mean_time
                    if mean_time > 0.0
                    else 0.0
                )

                print(
                    f"[LAR-IQA] "
                    f"{index}/{len(rows)} | "
                    f"ok={success} | "
                    f"failed={failed} | "
                    f"mean={mean_time:.3f}s | "
                    f"FPS={fps:.2f}"
                )

    print()
    print(
        "========================================"
    )
    print(
        " LAR-IQA SCORING COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Successful : {success}"
    )
    print(
        f"Failed     : {failed}"
    )

    if success > 0:

        mean_time = (
            total_time
            / success
        )

        print(
            f"Mean time  : "
            f"{mean_time:.3f} s/image"
        )

        print(
            f"Approx FPS : "
            f"{1.0 / mean_time:.2f}"
        )

    print(
        f"Results    : {output_path}"
    )


if __name__ == "__main__":
    main()
