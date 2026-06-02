import os
from typing import Dict, List

from step3_common import (
    get_grayscale_images,
    make_laplacian_kernel,
    make_prewitt_x_kernel,
    make_sharpen_kernel,
    make_sobel_x_kernel,
    make_sobel_y_kernel,
    print_table,
    run_specs,
    write_table,
)

# -------------------------
# Constants
# -------------------------
IMAGE_DIR = "hw_images"
GRAY_DIR = os.path.join("hw_results", "step2_grayscale")
# Edge-detection outputs are kept separate from smoothing experiments.
OUT_DIR = os.path.join("hw_results", "step3_1_edge")
OUT_TABLE = os.path.join(OUT_DIR, "metrics_edge.csv")

LANDSCAPE_PATH = os.path.join(IMAGE_DIR, "landscape.jpg")
OBJECT_PATH = os.path.join(IMAGE_DIR, "object_camera.jpg")
LANDSCAPE_GRAY_PATH = os.path.join(GRAY_DIR, "01_landscape_gray.jpg")
OBJECT_GRAY_PATH = os.path.join(GRAY_DIR, "02_object_camera_gray.jpg")

# SHARPEN_CENTER controls the strength of the central pixel in the sharpen kernel.
# Typical useful values are around 4-7.
SHARPEN_CENTER = 5
# LAPLACIAN_ALPHA changes how strongly the central pixel is emphasized.
# 0 is the classic Laplacian variant used here as a baseline.
LAPLACIAN_ALPHA = 0
# For Sobel and Prewitt, scale multiplies the whole kernel.
# 0 removes the response, 1 is the baseline, larger values strengthen the response.
SOBEL_SCALE = 1
PREWITT_SCALE = 1


def edge_filter_specs() -> List[Dict[str, object]]:
    # Each spec contains a base setup and two parameter variations for comparison.
    return [
        {
            "name": "sharpen",
            "base": {"center": SHARPEN_CENTER},
            "variants": [{"center": SHARPEN_CENTER - 1}, {"center": SHARPEN_CENTER + 1}],
            "kernel_builder": lambda p: make_sharpen_kernel(p["center"]),
        },
        {
            "name": "laplacian",
            "base": {"alpha": LAPLACIAN_ALPHA},
            "variants": [{"alpha": LAPLACIAN_ALPHA - 1}, {"alpha": LAPLACIAN_ALPHA + 1}],
            "kernel_builder": lambda p: make_laplacian_kernel(p["alpha"]),
        },
        {
            "name": "sobel_x",
            "base": {"scale": SOBEL_SCALE},
            "variants": [{"scale": max(0, SOBEL_SCALE - 1)}, {"scale": SOBEL_SCALE + 1}],
            "kernel_builder": lambda p: make_sobel_x_kernel(p["scale"]),
        },
        {
            "name": "sobel_y",
            "base": {"scale": SOBEL_SCALE},
            "variants": [{"scale": max(0, SOBEL_SCALE - 1)}, {"scale": SOBEL_SCALE + 1}],
            "kernel_builder": lambda p: make_sobel_y_kernel(p["scale"]),
        },
        {
            "name": "prewitt_x",
            "base": {"scale": PREWITT_SCALE},
            "variants": [{"scale": max(0, PREWITT_SCALE - 1)}, {"scale": PREWITT_SCALE + 1}],
            "kernel_builder": lambda p: make_prewitt_x_kernel(p["scale"]),
        },
    ]


def main() -> None:
    images = get_grayscale_images(
        LANDSCAPE_GRAY_PATH,
        OBJECT_GRAY_PATH,
        LANDSCAPE_PATH,
        OBJECT_PATH,
    )

    rows = run_specs(images, edge_filter_specs(), OUT_DIR)
    write_table(rows, OUT_TABLE)
    print_table(rows, "Step 3.1 - Edge Filters")

    print("\nSaved outputs to:")
    print(f"- {OUT_DIR}")
    print(f"- {OUT_TABLE}")


if __name__ == "__main__":
    main()
