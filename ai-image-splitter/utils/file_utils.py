import logging
import os
import cv2
import numpy as np
from typing import Optional

Image = np.ndarray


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
