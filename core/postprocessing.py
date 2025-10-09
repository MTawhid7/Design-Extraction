import logging
import cv2
import numpy as np
from typing import List, Tuple
from utils.file_utils import Image


# --- THE DEFINITIVE, FINAL POST-PROCESSING FUNCTION ---
def centered_overscan_crop(
    original_image: Image,
    panel_boxes: List[Tuple[int, int, int, int]],
) -> List[Image]:
    """
    Creates perfectly seamless, uniform-sized panels by calculating the center
    of each detected panel and cropping a larger, uniform-sized area from the
    original image around that center.
    """
    # 1. Find the maximum dimensions required for any panel.
    # This will be our uniform output size.
    try:
        max_w = max(w for x, y, w, h in panel_boxes if w > 0)
        max_h = max(h for x, y, w, h in panel_boxes if h > 0)
        logging.info(f"Determined uniform panel size: {max_w}x{max_h}.")
    except ValueError:
        logging.error(
            "Could not determine max panel dimensions; all detected boxes were empty."
        )
        return []

    final_panels = []
    img_h, img_w, _ = original_image.shape

    for i, (x, y, w, h) in enumerate(panel_boxes):
        if w == 0 or h == 0:
            logging.warning(f"Skipping empty panel box at index {i}.")
            continue

        # 2. Calculate the center of the detected panel.
        center_x = x + w // 2
        center_y = y + h // 2

        # 3. Calculate the top-left corner of the new, larger crop.
        new_x = center_x - (max_w // 2)
        new_y = center_y - (max_h // 2)

        # 4. Ensure the new crop does not go out of the original image's bounds.
        # This is a critical safety check.
        new_x = max(0, new_x)
        new_y = max(0, new_y)
        if new_x + max_w > img_w:
            new_x = img_w - max_w
        if new_y + max_h > img_h:
            new_y = img_h - max_h

        logging.debug(
            f"Panel {i}: Cropping {max_w}x{max_h} region at ({new_x}, {new_y})."
        )

        # 5. Perform the final crop.
        final_panel = original_image[new_y : new_y + max_h, new_x : new_x + max_w]
        final_panels.append(final_panel)

    return final_panels
