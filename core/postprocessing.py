import logging
import cv2
import numpy as np
from typing import List, Tuple
from utils.file_utils import Image


# --- Modify the return type ---
def centered_overscan_crop(
    original_image: Image,
    panel_boxes: List[Tuple[int, int, int, int]],
) -> Tuple[
    List[Image], List[Tuple[int, int, int, int]]
]:  # <-- Return both images and boxes
    """
    Calculates and performs a quadrant-constrained overscan crop.
    Returns the cropped panels AND the coordinates of the crop boxes used.
    """
    try:
        max_w = max(w for x, y, w, h in panel_boxes if w > 0)
        max_h = max(h for x, y, w, h in panel_boxes if h > 0)
    except ValueError:
        return [], []  # Return empty lists on failure

    final_panels = []
    final_crop_boxes = []  # <-- List to store the crop coordinates
    img_h, img_w, _ = original_image.shape
    center_line_x, center_line_y = img_w // 2, img_h // 2

    for i, (x, y, w, h) in enumerate(panel_boxes):
        if w == 0 or h == 0:
            continue

        center_x, center_y = x + w // 2, y + h // 2
        new_x, new_y = center_x - (max_w // 2), center_y - (max_h // 2)

        # (The quadrant-constrained logic remains the same)
        if i < 2:
            if new_y + max_h > center_line_y:
                new_y = center_line_y - max_h
        else:
            if new_y < center_line_y:
                new_y = center_line_y
        if i % 2 == 0:
            if new_x + max_w > center_line_x:
                new_x = center_line_x - max_w
        else:
            if new_x < center_line_x:
                new_x = center_line_x

        new_x, new_y = max(0, new_x), max(0, new_y)

        # Store the final calculated crop box
        final_crop_box = (new_x, new_y, max_w, max_h)
        final_crop_boxes.append(final_crop_box)

        final_panel = original_image[new_y : new_y + max_h, new_x : new_x + max_w]
        final_panels.append(final_panel)

    return final_panels, final_crop_boxes  # <-- Return both
