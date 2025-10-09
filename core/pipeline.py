import logging
import cv2
import numpy as np
from typing import List, Optional
from ultralytics import YOLO  # type: ignore
from utils.file_utils import Image
from utils.debug_utils import save_pipeline_debug_image  # Import the new debug function
from .postprocessing import centered_overscan_crop


def process_image_with_ml(
    image: Image, model: YOLO, config: dict, filename: str
) -> Optional[List[Image]]:
    """
    Main processing pipeline using the ML model and Centered Overscan Cropping,
    now with integrated visual debugging of the entire process.
    """
    logging.info("Running model inference...")
    original_h, original_w = image.shape[:2]
    input_size = config.get("inference_image_size", 800)

    # Resize the image to match the model's training resolution for best accuracy
    resized_image = cv2.resize(image, (input_size, input_size))

    try:
        results = model(
            resized_image,
            conf=config.get("confidence_threshold", 0.5),
            iou=config.get("iou_threshold", 0.7),
        )
    except Exception as e:
        logging.error(f"Model inference failed for {filename}: {e}")
        return None

    if not results or len(results[0].boxes) == 0:
        logging.warning(f"Model returned no detections for {filename}.")
        return None

    boxes = results[0].boxes.xyxy.cpu().numpy()
    if len(boxes) != 4:
        logging.warning(
            f"Expected 4 panels, but model detected {len(boxes)} for {filename}."
        )
        return None
    logging.info(f"Successfully detected {len(boxes)} panels.")

    # Scale the bounding boxes from the resized image back to the original image's coordinates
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

    # Sort boxes top-to-bottom, then left-to-right for consistent ordering
    scaled_boxes = sorted(scaled_boxes, key=lambda b: (b[1], b[0]))

    # Convert from (x1, y1, x2, y2) to (x, y, w, h) for our post-processing functions
    panel_boxes_xywh = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in scaled_boxes]

    logging.info("Applying centered overscan cropping...")

    # --- Call the updated post-processing function which now returns two values ---
    final_panels, final_crop_boxes = centered_overscan_crop(image, panel_boxes_xywh)

    # --- CALL THE NEW PIPELINE DEBUGGER ---
    # This will save an image showing the model's boxes (red) and the crop boxes (green)
    if config.get("debug_mode", False) and final_crop_boxes:
        save_pipeline_debug_image(
            filename=filename,
            original_image=image,
            model_boxes=panel_boxes_xywh,  # The raw model output
            final_crop_boxes=final_crop_boxes,  # The calculated crop areas
            output_dir="output_results/debug",
        )

    # Return only the final panel images to the main script
    return final_panels
