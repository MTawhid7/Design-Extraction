import logging
import cv2
from typing import List, Optional
from ultralytics import YOLO  # type: ignore
from utils.file_utils import Image

# --- Import the new, correct function ---
from .postprocessing import resize_and_pad_panels


def process_image_with_ml(
    image: Image, model: YOLO, config: dict, filename: str
) -> Optional[List[Image]]:
    """Main processing pipeline using the ML model and Resize-and-Pad post-processing."""
    logging.info("Running model inference...")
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
    logging.info(f"Successfully detected {len(boxes)} panels.")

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

    logging.info("Applying resize-and-pad to fixed size...")

    # --- Call the final, definitive post-processing function ---
    target_size = config.get("output_size", 512)
    final_panels = resize_and_pad_panels(image, panel_boxes_xywh, target_size)

    return final_panels
