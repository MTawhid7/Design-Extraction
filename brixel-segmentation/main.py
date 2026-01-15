# main.py
import matplotlib
matplotlib.use('Agg')

import torch
from pathlib import Path
import os
import sys
import yaml

# Import our BRIXEL modules
from brixel_app.model import BRIXELModel
from brixel_app.utils import visualize_segmentation, analyze_segments

# --- BRIXEL Repo Path Setup (optional, for reference) ---
if os.path.exists('BRIXEL'):
    sys.path.insert(0, 'BRIXEL/src')
    sys.path.insert(0, 'BRIXEL')

def load_config(config_path='config.yaml'):
    """Loads the YAML configuration file."""
    print(f"📖 Loading configuration from {config_path}...")
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_image_paths(input_path_str: str) -> list[Path]:
    """Gets a list of image paths from a file or directory."""
    input_path = Path(input_path_str)
    if not input_path.exists():
        print(f"❌ Error: Input path does not exist: {input_path}")
        return []

    if input_path.is_file():
        return [input_path]

    if input_path.is_dir():
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        paths = []
        for ext in image_extensions:
            paths.extend(input_path.glob(ext))
        return sorted(paths)

    return []

def main():
    """Main function to run BRIXEL segmentation."""
    print("\n" + "="*80)
    print("🎯 RUNNING FULL BRIXEL IMPLEMENTATION WITH DINOv3")
    print("="*80)

    try:
        config = load_config()
    except FileNotFoundError:
        print("❌ Error: config.yaml not found. Please create it.")
        return

    # Create output directory
    results_dir = Path(config['output_dir'])
    results_dir.mkdir(exist_ok=True)

    # Extract config parameters
    mode = config.get('mode', 'kmeans')
    num_segments = config.get('num_segments', 15)
    num_classes = config.get('num_classes', 150)
    weights_path = config.get('weights_path', None)

    # Initialize BRIXEL model
    try:
        brixel = BRIXELModel(
            model_name=config['model_name'],
            mode=mode,
            num_classes=num_classes,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            weights_path=weights_path
        )
    except Exception as e:
        print(f"❌ Failed to initialize BRIXEL model: {e}")
        return

    # Load adapter weights if specified
    adapter_path = config.get('adapter_path', None)
    if adapter_path and Path(adapter_path).exists() and mode != 'kmeans':
        try:
            brixel.load_adapter(adapter_path)
        except Exception as e:
            print(f"⚠️  Could not load adapter weights: {e}")

    # Get images to process
    image_paths = get_image_paths(config['input_path'])
    if not image_paths:
        print(f"\n⚠️ No images found at '{config['input_path']}'. Please check the path.")
        return

    print(f"\nFound {len(image_paths)} images to process...")
    print(f"Mode: {mode}")
    if mode == 'kmeans':
        print(f"Number of segments: {num_segments}")
    else:
        print(f"Number of classes: {num_classes}")

    # Process each image
    for img_path in image_paths:
        try:
            output_path = results_dir / f"result_{img_path.stem}.png"

            # Segment image
            if mode == 'kmeans':
                seg_map, orig_img = brixel.segment(str(img_path), num_segments=num_segments)
            else:
                seg_map, orig_img = brixel.segment(str(img_path))

            # Visualize and analyze
            visualize_segmentation(orig_img, seg_map, output_path)
            analyze_segments(seg_map)

            print("\n" + "-"*80 + "\n")

            # Clear GPU cache if available
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
            import traceback
            traceback.print_exc()

    print("🎉 BRIXEL SEGMENTATION COMPLETE!")
    print(f"📂 All results saved in the '{results_dir}' directory.")

    # Print summary
    print("\n" + "="*80)
    print("📊 SUMMARY")
    print("="*80)
    print(f"Mode: {mode}")
    print(f"Backbone: {config['model_name']}")
    print(f"Images processed: {len(image_paths)}")
    print(f"Output directory: {results_dir}")

    if mode != 'kmeans':
        print("\n💡 TIP: To train the adapter on your own dataset, use the training script.")
        print("   See train_brixel.py for an example.")

if __name__ == "__main__":
    main()