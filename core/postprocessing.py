import logging
import cv2
import numpy as np
from typing import List, Tuple
from utils.file_utils import Image


# --- THE DEFINITIVE, FINAL POST-PROCESSING FUNCTION ---
def resize_and_pad_panels(
    original_image: Image,
    panel_boxes: List[Tuple[int, int, int, int]],
    target_size: int,
) -> List[Image]:
    """
    Creates perfectly seamless, uniform-sized panels by resizing each panel
    to fit within the target size and then padding the rest using border replication.
    This is the final and most robust method.
    """
    # 1. Get the high-quality, tight crops from the model's detections.
    cropped_panels = [
        original_image[y : y + h, x : x + w]
        for x, y, w, h in panel_boxes
        if w > 0 and h > 0
    ]

    if not cropped_panels:
        logging.warning("Post-processing failed: All detected panels were empty.")
        return []

    final_panels = []
    for panel in cropped_panels:
        # 2. Resize the panel to fit inside the target dimensions, preserving aspect ratio.
        h, w, _ = panel.shape
        scale = target_size / max(h, w)

        # To avoid upscaling small images and losing quality, we cap the scale at 1.0
        # This means we only shrink large panels, we don't enlarge small ones.
        if scale > 1.0:
            scale = 1.0

        new_w, new_h = int(w * scale), int(h * scale)

        # Use INTER_AREA for shrinking, which is best for preserving quality.
        resized_panel = cv2.resize(panel, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 3. Calculate the padding needed to reach the final target size.
        pad_top = (target_size - new_h) // 2
        pad_bottom = target_size - new_h - pad_top
        pad_left = (target_size - new_w) // 2
        pad_right = target_size - new_w - pad_left

        # 4. Apply the padding using BORDER_REPLICATE for a seamless result.
        # This repeats the edge pixels, exactly as you suggested.
        try:
            padded_panel = cv2.copyMakeBorder(
                resized_panel,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_REPLICATE,
            )
            final_panels.append(padded_panel)
        except Exception as e:
            logging.error(f"Failed to pad panel: {e}")
            # As a fallback, create a blank image of the target size
            final_panels.append(np.zeros((target_size, target_size, 3), dtype=np.uint8))

    return final_panels
