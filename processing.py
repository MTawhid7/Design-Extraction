import logging
import cv2
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO # type: ignore
from utils import Image, find_content_bounds, get_border_color


# --- THE DEFINITIVE, FINAL POST-PROCESSING FUNCTION ---
def composite_seamless_panels(
    original_image: Image,
    panel_boxes: List[Tuple[int, int, int, int]],
    padding: int,
    config: dict,
) -> List[Image]:
    """
    Creates perfectly centered, seamless panels with a robust canvas-sizing
    strategy to prevent out-of-bounds errors.
    """
    # 1. Crop the raw panels from the original image
    cropped_panels = [
        original_image[y : y + h, x : x + w] for x, y, w, h in panel_boxes
    ]

    # 2. Find the "subject" within each raw panel
    subject_bounds = [find_content_bounds(p, config) for p in cropped_panels]
    valid_subject_bounds = [
        b for b in subject_bounds if b is not None and b[2] > 0 and b[3] > 0
    ]

    if not valid_subject_bounds:
        logging.warning("Could not find any subjects in panels for post-processing.")
        return []

    # 3. Determine the required canvas size
    # The canvas must be large enough for the biggest SUBJECT plus padding.
    max_subject_w = max(b[2] for b in valid_subject_bounds)
    max_subject_h = max(b[3] for b in valid_subject_bounds)
    canvas_w = max_subject_w + (padding * 2)
    canvas_h = max_subject_h + (padding * 2)

    final_panels = []
    for i, panel in enumerate(cropped_panels):
        if panel.size == 0:
            continue

        panel_h, panel_w, _ = panel.shape

        # --- THE ROBUST FIX: Ensure canvas is ALWAYS big enough for the panel ---
        # The final canvas must be at least as big as the panel itself.
        final_canvas_w = max(canvas_w, panel_w)
        final_canvas_h = max(canvas_h, panel_h)

        # 4. Determine the canvas color using robust Border Sampling
        bg_color = get_border_color(panel)
        canvas = np.full((final_canvas_h, final_canvas_w, 3), bg_color, dtype=np.uint8)

        # 5. Use Poisson Blending to seamlessly composite the panel onto the canvas
        mask = 255 * np.ones(panel.shape[:2], dtype=np.uint8)
        center = (final_canvas_w // 2, final_canvas_h // 2)

        try:
            # This is the key step that creates the seamless blend
            blended_image = cv2.seamlessClone(
                panel, canvas, mask, center, cv2.NORMAL_CLONE
            )
            final_panels.append(blended_image)
        except cv2.error as e:
            logging.error(f"OpenCV seamlessClone failed: {e}. Skipping this panel.")
            # Append a blank canvas as a fallback
            final_panels.append(canvas)

    return final_panels


def process_image_with_ml(
    image: Image, model: YOLO, config: dict
) -> Optional[List[Image]]:
    # This core inference logic remains correct.
    original_h, original_w = image.shape[:2]
    input_size = config.get("inference_image_size", 800)
    resized_image = cv2.resize(image, (input_size, input_size))

    results = model(
        resized_image,
        conf=config.get("confidence_threshold", 0.5),
        iou=config.get("iou_threshold", 0.7),
    )
    if not results or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes.xyxy.cpu().numpy()
    if len(boxes) != 4:
        logging.warning(f"Expected 4 panels, but model detected {len(boxes)}.")
        return None

    scaled_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        scaled_boxes.append(
            (
                int(x1 * (original_w / input_size)),
                int(y1 * (original_h / input_size)),
                int(x2 * (original_w / input_size)),
                int(y2 * (original_h / input_size)),
            )
        )

    scaled_boxes = sorted(scaled_boxes, key=lambda b: (b[1], b[0]))
    panel_boxes_xywh = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in scaled_boxes]

    logging.info("Applying advanced seamless post-processing...")
    padding = config.get("padding", 30)

    final_panels = composite_seamless_panels(image, panel_boxes_xywh, padding, config)

    return final_panels
