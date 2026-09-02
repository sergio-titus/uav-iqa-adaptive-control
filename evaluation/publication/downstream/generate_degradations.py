#!/usr/bin/env python3

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# IMAGE DISCOVERY
# ============================================================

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

    k = kernels[
        int(severity)
    ]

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

    k = lengths[
        int(severity)
    ]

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

    ok, encoded = cv2.imencode(
        ".jpg",
        image,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            quality,
        ],
    )

    if not ok:
        raise RuntimeError(
            "JPEG encoding failed."
        )

    decoded = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    if decoded is None:
        raise RuntimeError(
            "JPEG decoding failed."
        )

    return decoded


def low_resolution(
    image,
    severity,
):
    """
    Simulate spatial-resolution loss associated with increased
    UAV altitude / reduced ground sampling resolution.

    The image is downsampled and then restored to its original
    dimensions. No artificial sharpening is applied.
    """

    scales = {
        1: 0.80,
        2: 0.60,
        3: 0.40,
        4: 0.25,
        5: 0.15,
    }

    scale = scales[
        int(severity)
    ]

    h, w = image.shape[:2]

    small_w = max(
        1,
        int(
            round(
                w * scale
            )
        ),
    )

    small_h = max(
        1,
        int(
            round(
                h * scale
            )
        ),
    )

    reduced = cv2.resize(
        image,
        (
            small_w,
            small_h,
        ),
        interpolation=cv2.INTER_AREA,
    )

    restored = cv2.resize(
        reduced,
        (
            w,
            h,
        ),
        interpolation=cv2.INTER_LINEAR,
    )

    return restored


# ============================================================
# DEGRADATION REGISTRY
# ============================================================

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

    "low_resolution":
        low_resolution,
}


# ============================================================
# APPLY ONE DEGRADATION
# ============================================================

def apply_degradation(
    distortion,
    image,
    severity,
    rng,
):

    fn = DEGRADATION_FUNCTIONS[
        distortion
    ]

    if distortion == "gaussian_noise":

        return fn(
            image,
            severity,
            rng,
        )

    return fn(
        image,
        severity,
    )


# ============================================================
# SAFE IMAGE WRITE
# ============================================================

def write_image(
    path,
    image,
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ok = cv2.imwrite(
        str(path),
        image,
    )

    if not ok:

        raise RuntimeError(
            f"Could not write image: {path}"
        )


# ============================================================
# GENERATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate a controlled image-degradation "
            "benchmark for LAR-IQA and downstream "
            "YOLO/CNN evaluation."
        )
    )

    parser.add_argument(
        "--input_dir",
        required=True,
        help=(
            "Input image directory. "
            "Subdirectories are preserved."
        ),
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help=(
            "Directory in which clean and degraded "
            "benchmark images are stored."
        ),
    )

    parser.add_argument(
        "--manifest",
        default=None,
        help=(
            "Output degradation_manifest.csv path. "
            "Default: <output_dir>/degradation_manifest.csv"
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional maximum number of source images. "
            "Useful for smoke testing."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help=(
            "Random seed used for stochastic degradations."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete the existing output directory "
            "before generation."
        ),
    )

    args = parser.parse_args()

    input_root = Path(
        args.input_dir
    ).resolve()

    output_root = Path(
        args.output_dir
    ).resolve()

    if not input_root.exists():

        raise FileNotFoundError(
            f"Input directory not found: "
            f"{input_root}"
        )

    if not input_root.is_dir():

        raise NotADirectoryError(
            input_root
        )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    if (
        args.overwrite
        and output_root.exists()
    ):

        shutil.rmtree(
            output_root
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        Path(args.manifest).resolve()
        if args.manifest is not None
        else
        output_root
        / "degradation_manifest.csv"
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # DISCOVER INPUT IMAGES
    # --------------------------------------------------------

    images = list_images(
        input_root
    )

    if args.limit is not None:

        images = images[
            : int(args.limit)
        ]

    if not images:

        raise RuntimeError(
            f"No images found under: "
            f"{input_root}"
        )

    rng = np.random.default_rng(
        int(args.seed)
    )

    distortions = list(
        DEGRADATION_FUNCTIONS.keys()
    )

    severities = range(
        1,
        6,
    )

    conditions_per_image = (
        1
        + len(distortions)
        * 5
    )

    expected_outputs = (
        len(images)
        * conditions_per_image
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print()
    print(
        "=============================================="
    )
    print(
        " IMAGE DEGRADATION BENCHMARK"
    )
    print(
        "=============================================="
    )
    print(
        f"Input directory  : {input_root}"
    )
    print(
        f"Output directory : {output_root}"
    )
    print(
        f"Manifest         : {manifest_path}"
    )
    print(
        f"Source images    : {len(images)}"
    )
    print(
        f"Distortions      : {len(distortions)}"
    )
    print(
        f"Severity levels  : 5"
    )
    print(
        f"Conditions/image : "
        f"{conditions_per_image}"
    )
    print(
        f"Expected outputs : "
        f"{expected_outputs}"
    )
    print(
        f"Seed             : {args.seed}"
    )
    print(
        "=============================================="
    )
    print()

    print(
        "Distortions:"
    )

    for name in distortions:

        print(
            f"  - {name}"
        )

    print()

    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    fieldnames = [
        "source_image",
        "output_image",
        "distortion",
        "severity",
        "is_clean",
    ]

    generated = 0
    failed = 0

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

        # ====================================================
        # SOURCE IMAGES
        # ====================================================

        for image_index, source_path in enumerate(
            images,
            start=1,
        ):

            relative_path = (
                source_path.relative_to(
                    input_root
                )
            )

            image = cv2.imread(
                str(source_path),
                cv2.IMREAD_COLOR,
            )

            if image is None:

                print(
                    f"[WARN] Could not read: "
                    f"{source_path}"
                )

                failed += (
                    conditions_per_image
                )

                continue

            # ================================================
            # CLEAN IMAGE
            # ================================================

            clean_path = (
                output_root
                / "clean"
                / relative_path
            )

            try:

                write_image(
                    clean_path,
                    image,
                )

                writer.writerow(
                    {
                        "source_image":
                            str(
                                source_path
                            ),

                        "output_image":
                            str(
                                clean_path
                            ),

                        "distortion":
                            "clean",

                        "severity":
                            0,

                        "is_clean":
                            True,
                    }
                )

                generated += 1

            except Exception as exc:

                failed += 1

                print(
                    f"[WARN] Clean image failed: "
                    f"{source_path} | "
                    f"{exc}"
                )

            # ================================================
            # DEGRADED IMAGES
            # ================================================

            for distortion in distortions:

                for severity in severities:

                    output_path = (
                        output_root
                        / distortion
                        / f"severity_{severity}"
                        / relative_path
                    )

                    try:

                        degraded = (
                            apply_degradation(
                                distortion=
                                    distortion,

                                image=
                                    image,

                                severity=
                                    severity,

                                rng=
                                    rng,
                            )
                        )

                        write_image(
                            output_path,
                            degraded,
                        )

                        writer.writerow(
                            {
                                "source_image":
                                    str(
                                        source_path
                                    ),

                                "output_image":
                                    str(
                                        output_path
                                    ),

                                "distortion":
                                    distortion,

                                "severity":
                                    severity,

                                "is_clean":
                                    False,
                            }
                        )

                        generated += 1

                    except Exception as exc:

                        failed += 1

                        print(
                            f"[WARN] "
                            f"{distortion} "
                            f"severity={severity} "
                            f"failed for "
                            f"{source_path} | "
                            f"{exc}"
                        )

            csv_file.flush()

            # ================================================
            # PROGRESS
            # ================================================

            if (
                image_index % 25 == 0
                or
                image_index == len(images)
            ):

                print(
                    f"[GEN] "
                    f"{image_index}/"
                    f"{len(images)} source images | "
                    f"generated={generated} | "
                    f"failed={failed}"
                )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print(
        "=============================================="
    )
    print(
        " DEGRADATION GENERATION COMPLETE"
    )
    print(
        "=============================================="
    )
    print(
        f"Source images : {len(images)}"
    )
    print(
        f"Generated     : {generated}"
    )
    print(
        f"Failed        : {failed}"
    )
    print(
        f"Manifest      : {manifest_path}"
    )
    print(
        "=============================================="
    )

    if failed == 0:

        print(
            "Status        : PASS"
        )

    else:

        print(
            "Status        : COMPLETE WITH WARNINGS"
        )

    print()


if __name__ == "__main__":
    main()
