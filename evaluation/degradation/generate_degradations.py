#!/usr/bin/env python3

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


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


def ensure_uint8(image):

    return np.clip(
        image,
        0,
        255,
    ).astype(np.uint8)


# ============================================================
# DEGRADATIONS
# ============================================================

def gaussian_blur(
    image,
    severity,
):

    kernels = {
        1: 3,
        2: 5,
        3: 9,
        4: 13,
        5: 19,
    }

    k = kernels[int(severity)]

    return cv2.GaussianBlur(
        image,
        (k, k),
        0,
    )


def motion_blur(
    image,
    severity,
):

    lengths = {
        1: 3,
        2: 5,
        3: 9,
        4: 13,
        5: 19,
    }

    k = lengths[int(severity)]

    kernel = np.zeros(
        (k, k),
        dtype=np.float32,
    )

    kernel[
        k // 2,
        :
    ] = 1.0

    kernel /= float(k)

    return cv2.filter2D(
        image,
        -1,
        kernel,
    )


def gaussian_noise(
    image,
    severity,
    rng,
):

    sigmas = {
        1: 5.0,
        2: 10.0,
        3: 20.0,
        4: 30.0,
        5: 45.0,
    }

    sigma = sigmas[
        int(severity)
    ]

    noise = rng.normal(
        0.0,
        sigma,
        image.shape,
    )

    degraded = (
        image.astype(
            np.float32
        )
        + noise
    )

    return ensure_uint8(
        degraded
    )


def exposure_dark(
    image,
    severity,
):

    factors = {
        1: 0.85,
        2: 0.70,
        3: 0.55,
        4: 0.40,
        5: 0.25,
    }

    factor = factors[
        int(severity)
    ]

    degraded = (
        image.astype(
            np.float32
        )
        * factor
    )

    return ensure_uint8(
        degraded
    )


def exposure_bright(
    image,
    severity,
):

    gains = {
        1: 1.10,
        2: 1.25,
        3: 1.45,
        4: 1.70,
        5: 2.00,
    }

    gain = gains[
        int(severity)
    ]

    degraded = (
        image.astype(
            np.float32
        )
        * gain
    )

    return ensure_uint8(
        degraded
    )


def contrast_reduction(
    image,
    severity,
):

    alphas = {
        1: 0.85,
        2: 0.70,
        3: 0.55,
        4: 0.40,
        5: 0.25,
    }

    alpha = alphas[
        int(severity)
    ]

    mean = np.mean(
        image,
        axis=(0, 1),
        keepdims=True,
    )

    degraded = (
        mean
        + alpha
        * (
            image.astype(
                np.float32
            )
            - mean
        )
    )

    return ensure_uint8(
        degraded
    )


def jpeg_compression(
    image,
    severity,
):

    qualities = {
        1: 80,
        2: 60,
        3: 40,
        4: 25,
        5: 10,
    }

    quality = qualities[
        int(severity)
    ]

    ok, encoded = (
        cv2.imencode(
            ".jpg",
            image,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                quality,
            ],
        )
    )

    if not ok:
        raise RuntimeError(
            "JPEG encoding failed."
        )

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    return decoded


DEGRADATION_FUNCTIONS = {
    "gaussian_blur":
        gaussian_blur,

    "motion_blur":
        motion_blur,

    "gaussian_noise":
        gaussian_noise,

    "exposure_dark":
        exposure_dark,

    "exposure_bright":
        exposure_bright,

    "contrast_reduction":
        contrast_reduction,

    "jpeg":
        jpeg_compression,
}


# ============================================================
# GENERATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate controlled image "
            "degradation benchmark."
        )
    )

    parser.add_argument(
        "--input_dir",
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    input_dir = Path(
        args.input_dir
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    images = list_images(
        input_dir
    )

    if args.max_images is not None:

        images = images[
            : int(
                args.max_images
            )
        ]

    if not images:

        raise RuntimeError(
            f"No images found in "
            f"{input_dir}"
        )

    rng = np.random.default_rng(
        int(args.seed)
    )

    manifest_path = (
        output_dir
        / "degradation_manifest.csv"
    )

    fieldnames = [
        "source_image",
        "output_image",
        "distortion",
        "severity",
        "is_clean",
    ]

    total_written = 0

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for index, image_path in enumerate(
            images
        ):

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR,
            )

            if image is None:

                print(
                    f"[WARN] cannot read: "
                    f"{image_path}"
                )

                continue

            relative = image_path.relative_to(
                input_dir
            )

            stem = (
                relative.stem
            )

            suffix = ".png"

            # ------------------------------------------------
            # CLEAN REFERENCE
            # ------------------------------------------------

            clean_dir = (
                output_dir
                / "clean"
                / relative.parent
            )

            clean_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            clean_path = (
                clean_dir
                / f"{stem}{suffix}"
            )

            cv2.imwrite(
                str(clean_path),
                image,
            )

            writer.writerow(
                {
                    "source_image":
                        str(image_path),

                    "output_image":
                        str(clean_path),

                    "distortion":
                        "clean",

                    "severity":
                        0,

                    "is_clean":
                        1,
                }
            )

            total_written += 1

            # ------------------------------------------------
            # DISTORTIONS
            # ------------------------------------------------

            for distortion_name, function in (
                DEGRADATION_FUNCTIONS.items()
            ):

                for severity in range(
                    1,
                    6,
                ):

                    if distortion_name == (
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

                    distortion_dir = (
                        output_dir
                        / distortion_name
                        / f"severity_{severity}"
                        / relative.parent
                    )

                    distortion_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    output_path = (
                        distortion_dir
                        / f"{stem}{suffix}"
                    )

                    cv2.imwrite(
                        str(output_path),
                        degraded,
                    )

                    writer.writerow(
                        {
                            "source_image":
                                str(
                                    image_path
                                ),

                            "output_image":
                                str(
                                    output_path
                                ),

                            "distortion":
                                distortion_name,

                            "severity":
                                severity,

                            "is_clean":
                                0,
                        }
                    )

                    total_written += 1

            if (
                (index + 1) % 50
                == 0
            ):

                print(
                    f"[GENERATE] "
                    f"{index + 1}/"
                    f"{len(images)} images"
                )

    print()
    print(
        "========================================"
    )
    print(
        " DEGRADATION GENERATION COMPLETE"
    )
    print(
        "========================================"
    )
    print(
        f"Source images : {len(images)}"
    )
    print(
        f"Output samples: {total_written}"
    )
    print(
        f"Manifest      : {manifest_path}"
    )


if __name__ == "__main__":
    main()
