import logging
import os
import cv2
import numpy as np
from typing import Tuple, Optional
from .file_utils import Image, save_image


def save_grabcut_debug_image(
    filename: str,
    panel_index: int,
    original_panel: Image,
    initial_rect: Optional[Tuple[int, int, int, int]],
    final_mask: Image,
    final_blended_image: Image,
    output_dir: str,
):
    """
    Creates a detailed debug dashboard for the GrabCut and blending process.
    """
    if initial_rect is None:
        initial_rect = (0, 0, 0, 0)
    try:
        # --- Stage 1: Input Panel with Initial Rectangle ---
        stage1 = original_panel.copy()
        x, y, w, h = initial_rect
        cv2.rectangle(stage1, (x, y), (x + w, y + h), (0, 255, 0), 3)  # Thicker line
        cv2.putText(
            stage1,
            "1. Input + Rect",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )

        # --- Stage 2: The Mask Produced by GrabCut ---
        stage2 = cv2.cvtColor(final_mask, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            stage2,
            "2. GrabCut Mask",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )

        # --- Stage 3: The Final Blended Result ---
        stage3 = final_blended_image.copy()
        cv2.putText(
            stage3,
            "3. Final Result",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )

        # Resize all stages to a common height for easy side-by-side comparison
        target_h = 500
        viz_images = []
        for img in [stage1, stage2, stage3]:
            scale = target_h / img.shape[0]
            viz_images.append(cv2.resize(img, (int(img.shape[1] * scale), target_h)))

        final_viz = np.hstack(viz_images)

        base_name, ext = os.path.splitext(filename)
        panel_name = ["tl", "tr", "bl", "br"][panel_index]
        output_path = os.path.join(
            output_dir, f"{base_name}_{panel_name}_grabcut_debug{ext}"
        )
        save_image(final_viz, output_path)
        logging.debug(f"Saved GrabCut debug dashboard to: {output_path}")

    except Exception as e:
        logging.error(f"Failed to generate GrabCut debug image: {e}")
