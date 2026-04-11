import csv
import os
from typing import Callable, Dict, List

import cv2
import numpy as np

from helpers import (
    ensure_dir,
    ensure_odd,
    load_color_image,
    load_gray_image,
    normalize_for_save,
    save_image,
    to_grayscale,
)


def odd_variants(base: int) -> tuple[int, int]:
    # For kernel sizes we keep the "minus/plus 1" idea, but force valid odd values.
    # Example: base 3 becomes 1 and 5 instead of invalid even sizes 2 and 4.
    minus = ensure_odd(base - 1, minimum=1)
    plus = ensure_odd(base + 1, minimum=1)
    if minus == base:
        minus = ensure_odd(base - 2, minimum=1)
    if plus == base:
        plus = ensure_odd(base + 2, minimum=1)
    return minus, plus


def apply_kernel_filter(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    # All matrix filters are applied through the same convolution call.
    return cv2.filter2D(image, ddepth=cv2.CV_32F, kernel=kernel)


def make_mean_kernel(k: int) -> np.ndarray:
    # Mean filter: larger k means stronger smoothing and more loss of fine details.
    k = ensure_odd(k, minimum=1)
    return np.ones((k, k), dtype=np.float32) / float(k * k)


def make_gaussian_kernel(k: int, sigma: int) -> np.ndarray:
    # k controls neighborhood size, sigma controls how concentrated the Gaussian is.
    # Larger k or sigma usually produces stronger blur.
    k = ensure_odd(k, minimum=1)
    sigma = max(0, sigma)
    g = cv2.getGaussianKernel(ksize=k, sigma=sigma)
    return (g @ g.T).astype(np.float32)


def make_sharpen_kernel(center: int) -> np.ndarray:
    # center is the weight of the current pixel. Higher values increase sharpness.
    center = max(1, center)
    return np.array(
        [[0, -1, 0], [-1, center, -1], [0, -1, 0]],
        dtype=np.float32,
    )


def make_laplacian_kernel(alpha: int) -> np.ndarray:
    # alpha changes the center coefficient and therefore the strength of edge emphasis.
    return np.array(
        [[0, -1, 0], [-1, 4 + alpha, -1], [0, -1, 0]],
        dtype=np.float32,
    )


def make_sobel_x_kernel(scale: int) -> np.ndarray:
    # Sobel X highlights vertical edges because it measures intensity changes along x.
    return np.array(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=np.float32,
    ) * scale


def make_sobel_y_kernel(scale: int) -> np.ndarray:
    # Sobel Y highlights horizontal edges because it measures intensity changes along y.
    return np.array(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=np.float32,
    ) * scale


def make_prewitt_x_kernel(scale: int) -> np.ndarray:
    # Prewitt X is similar to Sobel X, but uses simpler weights.
    return np.array(
        [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
        dtype=np.float32,
    ) * scale


def get_grayscale_images(
    landscape_gray_path: str,
    object_gray_path: str,
    landscape_color_path: str,
    object_color_path: str,
) -> Dict[str, np.ndarray]:
    images: Dict[str, np.ndarray] = {}

    # Prefer prepared grayscale files, but keep a fallback so step 3 can still run on its own.
    if os.path.exists(landscape_gray_path) and os.path.exists(object_gray_path):
        images["landscape"] = load_gray_image(landscape_gray_path)
        images["object"] = load_gray_image(object_gray_path)
        return images

    images["landscape"] = to_grayscale(load_color_image(landscape_color_path))
    images["object"] = to_grayscale(load_color_image(object_color_path))
    return images


def save_response(image_name: str, filter_name: str, suffix: str, response: np.ndarray, out_dir: str) -> str:
    out_name = f"{image_name}_{filter_name}_{suffix}.jpg"
    out_path = os.path.join(out_dir, out_name)
    save_image(normalize_for_save(response), out_path)
    return out_path


def run_experiment(images: Dict[str, np.ndarray], spec: Dict[str, object], out_dir: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    name = str(spec["name"])
    kernel_builder: Callable[[Dict[str, int]], np.ndarray] = spec["kernel_builder"]  # type: ignore[assignment]

    base_params = spec["base"]  # type: ignore[assignment]
    base_kernel = kernel_builder(base_params)

    for image_name, image in images.items():
        base_response = apply_kernel_filter(image, base_kernel)
        save_response(image_name, name, "base", base_response, out_dir)

        variants = spec["variants"]  # type: ignore[assignment]
        for idx, params in enumerate(variants, start=1):
            variant_kernel = kernel_builder(params)
            variant_response = apply_kernel_filter(image, variant_kernel)
            save_response(image_name, name, f"v{idx}", variant_response, out_dir)

            # Metrics are computed on raw filter responses, not on visualization images.
            base_for_metric = np.abs(base_response)
            variant_for_metric = np.abs(variant_response)
            diff = np.abs(base_for_metric - variant_for_metric)

            rows.append(
                {
                    "image": image_name,
                    "filter": name,
                    "base_params": str(base_params),
                    "variant_params": str(params),
                    "sad": int(np.sum(diff)),
                    "mean_abs_diff": f"{float(np.mean(diff)):.4f}",
                }
            )

    return rows


def run_specs(images: Dict[str, np.ndarray], specs: List[Dict[str, object]], out_dir: str) -> List[Dict[str, object]]:
    ensure_dir(out_dir)
    all_rows: List[Dict[str, object]] = []
    for spec in specs:
        all_rows.extend(run_experiment(images, spec, out_dir))
    return all_rows


def write_table(rows: List[Dict[str, object]], out_csv: str) -> None:
    if not rows:
        return

    ensure_dir(os.path.dirname(out_csv))
    # CSV files are convenient for the report because they can be opened in Excel or Sheets.
    fieldnames = ["image", "filter", "base_params", "variant_params", "sad", "mean_abs_diff"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: List[Dict[str, object]], title: str) -> None:
    print(f"\n{title}")
    print("-" * 110)
    print(f"{'image':<12} {'filter':<12} {'base_params':<24} {'variant_params':<24} {'sad':>12} {'mad':>12}")
    print("-" * 110)
    for r in rows:
        print(
            f"{str(r['image']):<12} {str(r['filter']):<12} {str(r['base_params']):<24} "
            f"{str(r['variant_params']):<24} {int(r['sad']):>12} {str(r['mean_abs_diff']):>12}"
        )
