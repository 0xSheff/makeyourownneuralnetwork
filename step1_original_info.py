import os

from helpers import copy_image, ensure_dir, get_image_info, load_color_image, print_image_info

# -------------------------
# Constants
# -------------------------
# Folder with the original color images chosen for the report.
IMAGE_DIR = "hw_images"
# Separate output folder for step 1 so each stage can be run independently.
OUT_DIR = os.path.join("hw_results", "step1_originals")

# Input files used in all later steps.
LANDSCAPE_PATH = os.path.join(IMAGE_DIR, "landscape.jpg")
OBJECT_PATH = os.path.join(IMAGE_DIR, "object_camera.jpg")

# Saved copies make it easy to reference the originals in the final report.
OUT_LANDSCAPE_COPY = os.path.join(OUT_DIR, "01_landscape_original.jpg")
OUT_OBJECT_COPY = os.path.join(OUT_DIR, "02_object_camera_original.jpg")


def main() -> None:
    ensure_dir(OUT_DIR)

    # Step 1 focuses only on the original color images and their properties.
    landscape = load_color_image(LANDSCAPE_PATH)
    obj = load_color_image(OBJECT_PATH)

    print_image_info("Original: Landscape", get_image_info(landscape, LANDSCAPE_PATH))
    print_image_info("Original: Object", get_image_info(obj, OBJECT_PATH))

    copy_image(LANDSCAPE_PATH, OUT_LANDSCAPE_COPY)
    copy_image(OBJECT_PATH, OUT_OBJECT_COPY)

    print("\nSaved originals:")
    print(f"- {OUT_LANDSCAPE_COPY}")
    print(f"- {OUT_OBJECT_COPY}")


if __name__ == "__main__":
    main()
