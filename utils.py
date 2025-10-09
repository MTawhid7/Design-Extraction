import logging
import sys
import os
import cv2
import numpy as np
from typing import List, Tuple, Optional

Image = np.ndarray


def setup_logging(debug: bool = False):
    """Configures the root logger for the application."""
    log_level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def load_image(image_path: str) -> Optional[Image]:
    """Loads an image with robust error handling."""
    if not os.path.exists(image_path):
        logging.error(f"Image file not found: {image_path}")
        return None
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        return image
    except Exception as e:
        logging.error(
            f"An unexpected error occurred while loading image {image_path}: {e}"
        )
        return None


def save_image(image: Image, output_path: str):
    """Saves an image with robust error handling."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, image)
    except Exception as e:
        logging.error(f"Failed to save image to {output_path}: {e}")


# --- NEW, ROBUST HELPER FUNCTION ---
def get_border_color(panel: Image) -> List[int]:
    """
    Calculates the median color of all pixels on the border of a given panel.
    This is highly robust to finding the true background color.
    """
    if panel is None or panel.size == 0:
        return [255, 255, 255]  # Default to white

    h, w, _ = panel.shape

    # Extract all border pixels
    top = panel[0, :]
    bottom = panel[h - 1, :]
    left = panel[1 : h - 1, 0]
    right = panel[1 : h - 1, w - 1]

    border_pixels = np.concatenate((top, bottom, left, right))

    # Calculate the median color, which is robust to outlier pixels
    median_color = np.median(border_pixels, axis=0)

    return median_color.astype(int).tolist()


def find_content_bounds(
    image: Image, config: dict
) -> Optional[Tuple[int, int, int, int]]:
    """Finds the bounding box of the main subject within a panel."""
    # This function remains the same as it's a core utility.
    if image is None or image.size == 0:
        return None
    try:
        canny_threshold = config.get("canny_threshold", 30)
        grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
        edges = cv2.Canny(blurred, canny_threshold, canny_threshold * 2)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        all_points = np.vstack([c for c in contours])
        x, y, w, h = cv2.boundingRect(all_points)
        return (int(x), int(y), int(w), int(h))
    except Exception as e:
        logging.error(f"Error during content bounds detection: {e}")
        return None
