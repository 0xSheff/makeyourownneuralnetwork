import os
from typing import Dict, List

from step3_common import (
    get_grayscale_images,
    make_gaussian_kernel,
    make_mean_kernel,
    odd_variants,
    print_table,
    run_specs,
    write_table,
)

# -------------------------
# Constants
# -------------------------
IMAGE_DIR = "hw_images"
GRAY_DIR = os.path.join("hw_results", "step2_grayscale")
# Smoothing outputs are saved separately to keep the report organized.
OUT_DIR = os.path.join("hw_results", "step3_2_smoothing")
OUT_TABLE = os.path.join(OUT_DIR, "metrics_smoothing.csv")

LANDSCAPE_PATH = os.path.join(IMAGE_DIR, "landscape.jpg")
OBJECT_PATH = os.path.join(IMAGE_DIR, "object_camera.jpg")
LANDSCAPE_GRAY_PATH = os.path.join(GRAY_DIR, "01_landscape_gray.jpg")
OBJECT_GRAY_PATH = os.path.join(GRAY_DIR, "02_object_camera_gray.jpg")

# Mean kernel size controls how many neighboring pixels are averaged.
# Valid values should stay odd: 1, 3, 5, 7, ...
MEAN_KSIZE = 3
# Gaussian kernel size controls the support window of the blur.
GAUSS_KSIZE = 5
# Gaussian sigma controls how wide the Gaussian distribution is.
# Larger sigma usually means stronger smoothing.
GAUSS_SIGMA = 1


def smoothing_filter_specs() -> List[Dict[str, object]]:
    mean_minus, mean_plus = odd_variants(MEAN_KSIZE)
    gauss_minus, gauss_plus = odd_variants(GAUSS_KSIZE)

    # The variants to compare parameter changes.
    return [
        {
            "name": "mean",
            "base": {"k": MEAN_KSIZE},
            "variants": [{"k": mean_minus}, {"k": mean_plus}],
            "kernel_builder": lambda p: make_mean_kernel(p["k"]),
        },
        {
            "name": "gaussian",
            "base": {"k": GAUSS_KSIZE, "sigma": GAUSS_SIGMA},
            "variants": [
                {"k": gauss_minus, "sigma": GAUSS_SIGMA - 1},
                {"k": gauss_plus, "sigma": GAUSS_SIGMA + 1},
            ],
            "kernel_builder": lambda p: make_gaussian_kernel(p["k"], p["sigma"]),
        },
    ]


def main() -> None:
    images = get_grayscale_images(
        LANDSCAPE_GRAY_PATH,
        OBJECT_GRAY_PATH,
        LANDSCAPE_PATH,
        OBJECT_PATH,
    )

    rows = run_specs(images, smoothing_filter_specs(), OUT_DIR)
    write_table(rows, OUT_TABLE)
    print_table(rows, "Step 3.2 - Smoothing Filters")

    print("\nSaved outputs to:")
    print(f"- {OUT_DIR}")
    print(f"- {OUT_TABLE}")


if __name__ == "__main__":
    main()
