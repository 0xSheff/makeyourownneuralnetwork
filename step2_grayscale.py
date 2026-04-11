import os

from helpers import (
    ensure_dir,
    get_image_info,
    load_color_image,
    print_image_info,
    save_image,
    to_grayscale,
)

# -------------------------
# Constants
# -------------------------
# Same source images as in step 1, but now prepared for filtering.
IMAGE_DIR = "hw_images"
# Grayscale outputs are stored separately because all filters are applied to one channel.
OUT_DIR = os.path.join("hw_results", "step2_grayscale")

LANDSCAPE_PATH = os.path.join(IMAGE_DIR, "landscape.jpg")
OBJECT_PATH = os.path.join(IMAGE_DIR, "object_camera.jpg")

# These files become the default input for steps 3.1 and 3.2.
OUT_LANDSCAPE_GRAY = os.path.join(OUT_DIR, "01_landscape_gray.jpg")
OUT_OBJECT_GRAY = os.path.join(OUT_DIR, "02_object_camera_gray.jpg")


def main() -> None:
    ensure_dir(OUT_DIR)

    landscape_bgr = load_color_image(LANDSCAPE_PATH)
    object_bgr = load_color_image(OBJECT_PATH)

    # Grayscale reduces the image to one channel.
    landscape_gray = to_grayscale(landscape_bgr)
    object_gray = to_grayscale(object_bgr)

    print_image_info("Grayscale: Landscape", get_image_info(landscape_gray, OUT_LANDSCAPE_GRAY))
    print_image_info("Grayscale: Object", get_image_info(object_gray, OUT_OBJECT_GRAY))

    save_image(landscape_gray, OUT_LANDSCAPE_GRAY)
    save_image(object_gray, OUT_OBJECT_GRAY)

    print("\nSaved grayscale images:")
    print(f"- {OUT_LANDSCAPE_GRAY}")
    print(f"- {OUT_OBJECT_GRAY}")


if __name__ == "__main__":
    main()
