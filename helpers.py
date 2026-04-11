import os
from typing import Dict, Tuple

import cv2
import numpy as np


def ensure_dir(path: str) -> None:
    # Creates the output directory if it does not exist yet.
    os.makedirs(path, exist_ok=True)


def load_color_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def load_gray_image(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load grayscale image: {path}")
    return image


def get_image_info(image: np.ndarray, path: str) -> Dict[str, object]:
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1
    return {
        "path": path,
        "width": width,
        "height": height,
        "channels": channels,
        "dtype": str(image.dtype),
        "memory_mb": image.nbytes / (1024 * 1024),
    }


def print_image_info(title: str, info: Dict[str, object]) -> None:
    # Prints image shape and storage details.
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(f"Path: {info['path']}")
    print(f"Size: {info['width']} x {info['height']} pixels")
    print(f"Channels: {info['channels']}")
    print(f"Data type: {info['dtype']}")
    print(f"Memory size: {info['memory_mb']:.2f} MB")


def save_image(image: np.ndarray, out_path: str) -> None:
    ok = cv2.imwrite(out_path, image)
    if not ok:
        raise RuntimeError(f"Could not save image: {out_path}")


def copy_image(src: str, dst: str) -> None:
    image = load_color_image(src)
    save_image(image, dst)


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    # OpenCV stores color images in BGR, so explicit conversion is needed.
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def ensure_odd(value: int, minimum: int = 1) -> int:
    # Many blur kernels must have odd sizes: 1, 3, 5, 7, ...
    if value < minimum:
        value = minimum
    if value % 2 == 0:
        value += 1
    return value


def normalize_for_save(image: np.ndarray) -> np.ndarray:
    # Filter responses are often float arrays, so they are normalized only for visualization.
    if image.dtype == np.uint8:
        return image
    normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def sad_metric(base: np.ndarray, changed: np.ndarray) -> int:
    diff = cv2.absdiff(base, changed)
    return int(np.sum(diff))


def mean_abs_diff(base: np.ndarray, changed: np.ndarray) -> float:
    diff = cv2.absdiff(base, changed)
    return float(np.mean(diff))


def gray_shape_channels(gray: np.ndarray) -> Tuple[int, int, int]:
    height, width = gray.shape[:2]
    return height, width, 1
