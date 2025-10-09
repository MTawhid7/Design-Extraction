import logging
import cv2
import numpy as np
from typing import List, Tuple
from utils.file_utils import Image


# --- THE DEFINITIVE, FINAL POST-PROCESSING FUNCTION ---
def crop_and_pad_panels(
    original_image: Image,
    panel_boxes: List[Tuple[int, int, int, int]],
) -> List[Image]:
    """
    Creates perfectly seamless, uniform-sized panels by cropping the detected
    panels and padding them to a uniform size using border replication.
    """
    # 1. Get the four high-quality, tight crops from the model's detections.
    cropped_panels = [
        original_image[y : y + h, x : x + w]
        for x, y, w, h in panel_boxes
        if w > 0 and h > 0
    ]

    if not cropped_panels:
        logging.warning("Post-processing failed: All detected panels were empty.")
        return []

    # 2. Determine the target uniform size from the largest panel.
    try:
        max_w = max(p.shape[1] for p in cropped_panels)
        max_h = max(p.shape[0] for p in cropped_panels)
        logging.info(f"Determined uniform target size: {max_w}x{max_h}.")
    except ValueError:
        logging.error("Could not determine max panel dimensions.")
        return []

    final_panels = []
    for panel in cropped_panels:
        # 3. For each panel, calculate the padding needed to reach the target size.
        current_h, current_w, _ = panel.shape
        pad_top = (max_h - current_h) // 2
        pad_bottom = max_h - current_h - pad_top
        pad_left = (max_w - current_w) // 2
        pad_right = max_w - current_w - pad_left

        # 4. Apply the padding using BORDER_REPLICATE for a seamless result.
        try:
            padded_panel = cv2.copyMakeBorder(
                panel,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_REPLICATE,  # This method repeats the edge pixels.
            )
            final_panels.append(padded_panel)
        except Exception as e:
            logging.error(f"Failed to pad panel: {e}")
            # As a fallback, create a blank image of the target size
            final_panels.append(np.zeros((max_h, max_w, 3), dtype=np.uint8))

    return final_panels
