import os
import argparse
import yaml
import logging
from ultralytics import YOLO # type: ignore

from utils import setup_logging, load_image, save_image
from processing import process_image_with_ml


def main(args):
    """Main function to run the image splitting process."""
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logging.error(f"Configuration file not found at: {args.config}")
        return

    setup_logging(config.get("debug_mode", False))

    try:
        logging.info(f"Loading model from: {args.model}")
        model = YOLO(args.model)
    except Exception as e:
        logging.error(
            f"Failed to load the model file. Ensure the path is correct. Error: {e}"
        )
        return

    if not os.path.isdir(args.input_dir):
        logging.error(f"Input directory not found: {args.input_dir}")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    for filename in os.listdir(args.input_dir):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            logging.info(f"--- Processing: {filename} ---")
            image_path = os.path.join(args.input_dir, filename)

            image = load_image(image_path)
            if image is None:
                continue

            # The core logic is now modular and lives in 'processing.py'
            final_panels = process_image_with_ml(image, model, config)

            if final_panels:
                base_name, ext = os.path.splitext(filename)
                names = ["1_top_left", "2_top_right", "3_bottom_left", "4_bottom_right"]
                for i, panel in enumerate(final_panels):
                    output_path = os.path.join(
                        args.output_dir, f"{base_name}_{names[i]}{ext}"
                    )
                    save_image(panel, output_path)
                logging.info(
                    f"Successfully processed and saved 4 panels for {filename}."
                )
            else:
                logging.warning(f"Could not process {filename}, skipping.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split composite images using a YOLOv8 model."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save the split images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best.pt",
        help="Path to the trained YOLOv8 model file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the configuration file.",
    )

    args = parser.parse_args()
    main(args)
