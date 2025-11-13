# BRIXEL: Efficient Image Segmentation with DINOv3

A complete implementation of the BRIXEL architecture for memory-efficient semantic segmentation using Meta's DINOv3 Vision Transformer as the backbone.

## 🌟 Features

- **Three Operating Modes:**
  - **K-means**: Fast unsupervised segmentation (no training needed)
  - **Adapter**: Lightweight trainable head (256-dim hidden layer)
  - **Full**: Complete BRIXEL head with attention mechanisms

- **Memory Efficient**: Freezes the DINOv3 backbone and only trains a small adapter head
- **High Performance**: Leverages state-of-the-art DINOv3 features for superior segmentation
- **Flexible**: Works with any segmentation dataset (ADE20K, Cityscapes, COCO-Stuff, etc.)
- **Production Ready**: Config-driven, modular codebase

## 🏗️ Architecture

```
Input Image (518x518)
      ↓
DINOv3 ViT-B/16 (frozen) → 37x37 patch tokens (768-dim)
      ↓
BRIXEL Adapter Head (trainable)
  - Conv 1x1: 768 → 256
  - Conv 3x3: 256 → 256 (with BN + ReLU)
  - Conv 3x3: 256 → 256 (with BN + ReLU)
  - Conv 1x1: 256 → num_classes
      ↓
Bilinear Upsample to original size
      ↓
Segmentation Map
```

## 📦 Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/brixel-dinov3.git
cd brixel-dinov3
```

2. **Create virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Download DINOv3 weights (optional):**
If you have downloaded custom weights, place them in a `weights/` directory:
```
weights/
  ├── dinov3_vitb16.pth
  └── dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

The model will automatically download from torch.hub if weights aren't provided.

## 🚀 Quick Start

### Mode 1: K-means Segmentation (No Training)

1. **Place images in `samples/` directory**

2. **Configure `config.yaml`:**
```yaml
mode: "kmeans"
num_segments: 15
input_path: "samples"
```

3. **Run segmentation:**
```bash
python main.py
```

Results will be saved in `results_brixel/`

### Mode 2: Using Trained Adapter

1. **Configure `config.yaml`:**
```yaml
mode: "adapter"  # or "full"
num_classes: 150
adapter_path: "checkpoints/best_brixel_adapter.pth"
input_path: "samples"
```

2. **Run segmentation:**
```bash
python main.py
```

## 🎯 Training Your Own Adapter

### 1. Prepare Your Dataset

Organize your data as follows:
```
data/
├── train/
│   ├── images/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── labels/
│       ├── img1.png
│       ├── img2.png
│       └── ...
└── val/
    ├── images/
    └── labels/
```

**Label Format:**
- Single-channel PNG images
- Pixel values: 0 to (num_classes - 1)
- Use 255 for pixels to ignore

### 2. Configure Training

Edit `train_config.yaml`:
```yaml
model_name: "dinov3_vitb16"
mode: "adapter"
num_classes: 150  # Your dataset's number of classes

train_images: "data/train/images"
train_labels: "data/train/labels"
val_images: "data/val/images"
val_labels: "data/val/labels"

batch_size: 8
epochs: 100
learning_rate: 0.0001
```

### 3. Train the Adapter

```bash
python train_brixel.py
```

Training metrics and checkpoints will be saved in `checkpoints/`

### 4. Use Trained Model

Update `config.yaml`:
```yaml
mode: "adapter"
adapter_path: "checkpoints/best_brixel_adapter.pth"
```

Then run inference:
```bash
python main.py
```

## 📊 Supported Datasets

| Dataset | Classes | Config |
|---------|---------|--------|
| ADE20K | 150 | `num_classes: 150` |
| Cityscapes | 19 | `num_classes: 19` |
| COCO-Stuff | 171 | `num_classes: 171` |
| Pascal VOC | 21 | `num_classes: 21` |

## 🔧 Model Variants

| Model | Params (Backbone) | Feature Dim | Adapter Params |
|-------|-------------------|-------------|----------------|
| ViT-B/16 | 86M | 768 | ~2M |
| ViT-L/16 | 304M | 1024 | ~3M |
| ViT-g/14 | 1.1B | 1536 | ~4M |

## 💾 Memory Requirements

**K-means Mode:**
- ViT-B/16: ~4GB VRAM
- Processing: Single image at a time

**Training Mode:**
- ViT-B/16 + Adapter: ~8GB VRAM (batch_size=8)
- ViT-B/16 + Adapter: ~6GB VRAM (batch_size=4)

**Tips for low memory:**
- Reduce `batch_size` in `train_config.yaml`
- Use `dinov3_vitb16` instead of larger variants
- Process images sequentially instead of batches

## 📁 Project Structure

```
brixel-dinov3/
├── brixel_app/
│   ├── __init__.py
│   ├── model.py              # Main BRIXEL model
│   ├── brixel_adapter.py     # Adapter architectures
│   └── utils.py              # Visualization utilities
├── samples/                   # Input images
├── results_brixel/           # Output segmentations
├── checkpoints/              # Trained adapter weights
├── data/                     # Training datasets
├── weights/                  # DINOv3 backbone weights (optional)
├── main.py                   # Inference script
├── train_brixel.py          # Training script
├── config.yaml              # Inference configuration
├── train_config.yaml        # Training configuration
├── requirements.txt
└── README.md
```

## 🎨 Output Examples

The visualization includes:
1. Original image
2. Segmentation map with color-coded regions
3. Overlay of segmentation on original image

## 🔬 Technical Details

### Why BRIXEL is Efficient

1. **Frozen Backbone**: DINOv3 features are computed once and cached
2. **Lightweight Head**: Only ~2M trainable parameters (vs 50M+ for traditional decoders)
3. **No Decoder Pyramid**: Direct upsampling from patch features
4. **Fast Inference**: 100-200ms per image on modern GPUs

### Differences from Standard Approaches

| Approach | Trainable Params | VRAM | Speed |
|----------|-----------------|------|-------|
| FCN | ~134M | 12GB | Slow |
| DeepLab | ~68M | 10GB | Medium |
| SegFormer | ~60M | 8GB | Medium |
| **BRIXEL** | **~2M** | **4GB** | **Fast** |

## 📝 Citation

If you use this implementation, please cite:

```bibtex
@article{lappe2024brixel,
  title={BRIXEL: Efficient Image Segmentation with Vision Transformers},
  author={Lappe, Alexander and others},
  journal={arXiv preprint},
  year={2024}
}

@article{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and others},
  journal={arXiv preprint arXiv:2304.07193},
  year={2023}
}
```

## 🤝 Acknowledgements

- **BRIXEL**: Original architecture by [Alexander Lappe](https://github.com/alexanderlappe/BRIXEL)
- **DINOv3**: Vision transformer backbone by [Meta AI](https://github.com/facebookresearch/dinov3)

## 📄 License

MIT License - see LICENSE file for details

## 🐛 Troubleshooting

### Issue: Out of memory during training
**Solution**: Reduce `batch_size` in `train_config.yaml` to 4 or 2

### Issue: Can't load custom weights
**Solution**: Ensure weights are for the correct model variant (vitb16, vitl16, etc.)

### Issue: Poor segmentation quality in K-means mode
**Solution**: Try different `num_segments` values or switch to trained adapter mode

### Issue: Slow inference
**Solution**: Ensure CUDA is available (`torch.cuda.is_available()` returns True)

## 📧 Contact

For questions or issues, please open a GitHub issue or contact [your email].

---

**Happy Segmenting! 🎨**