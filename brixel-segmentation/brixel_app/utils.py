# brixel_app/utils.py
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def visualize_segmentation(original_img, seg_map, output_path: Path):
    """Creates and saves a comprehensive visualization of the segmentation."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    title = f"BRIXEL Segmentation: {output_path.stem}"

    # 1. Original Image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=14, weight='bold')
    axes[0].axis('off')

    # 2. Segmentation Map
    n_segments = len(np.unique(seg_map))
    cmap = plt.cm.get_cmap('tab20', n_segments)
    axes[1].imshow(seg_map, cmap=cmap)
    axes[1].set_title(f'Segmentation ({n_segments} segments)', fontsize=14, weight='bold')
    axes[1].axis('off')

    # 3. Overlay
    overlay = np.array(original_img).copy()
    colored = cmap(seg_map / n_segments)[:, :, :3] * 255
    overlay = (overlay * 0.6 + colored * 0.4).astype(np.uint8)
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay', fontsize=14, weight='bold')
    axes[2].axis('off')

    plt.suptitle(title, fontsize=16, weight='bold')
    plt.tight_layout()

    # Save the figure to the specified path
    plt.savefig(output_path)
    plt.close(fig) # Close the figure to free up memory
    print(f"   🖼️ Visualization saved to: {output_path}")

def analyze_segments(seg_map):
    """Prints a summary of segment sizes."""
    unique, counts = np.unique(seg_map, return_counts=True)
    print("\n📈 Segment Analysis:")
    print(f"{'ID':<6} {'Pixels':<12} {'Percentage':<12}")
    print("-" * 32)

    total_pixels = seg_map.size
    # Sort segments by size in descending order and take the top 10
    sorted_segments = sorted(zip(unique, counts), key=lambda item: -item[1])[:10]

    for seg_id, count in sorted_segments:
        percentage = (count / total_pixels) * 100
        print(f"{seg_id:<6} {count:<12} {percentage:>6.2f}%")