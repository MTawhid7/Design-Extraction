# Background Remover & Image Processing Lab

A specialized Computer Vision monorepo dedicated to **image segmentation, background removal, and composite splitting**. This repository houses four distinct engines ranging from lightweight algorithmic tools to heavy-duty, GPU-accelerated deep learning services.

## 📂 Repository Structure

The projects are organized by their specific image processing task:

```text
Background Remover/
│
├── image-splitter/         # [Algorithmic] Rule-based composite image splitter.
├── ai-image-splitter/      # [ML / YOLOv8] AI-powered splitter for difficult layouts.
│
├── design-extraction/      # [Service / GPU] Dockerized background removal & upscaling.
├── brixel-segmentation/    # [Research / ViT] Efficient semantic segmentation with DINOv3.
│
└── README.md               # System Overview

```

---

## 🔬 Project Ecosystem

### 1. Composite Image Splitters

Tools designed to break down grid-style images (e.g., Midjourney grids) into individual files.

* **`image-splitter` (Algorithmic / CPU)**
* **Approach:** Uses a cascading pipeline of computer vision algorithms (Projection Profile, Contour Analysis) without machine learning.
* **Best For:** Images with clear dividers or high contrast.
* **Key Features:** Modular strategy pipeline, self-validating results, and graceful fallbacks.

* **`ai-image-splitter` (YOLOv8 / GPU)**
* **Approach:** Uses a custom-trained **YOLOv8 Medium** model to detect panels even with low contrast or complex backgrounds.
* **Best For:** Difficult inputs where traditional algorithms fail (e.g., white shirt on white background).
* **Key Features:** "Crop-and-Pad" post-processing for perfectly seamless, uniform outputs. Trained using "Edge Channel" injection for superior boundary detection.

### 2. High-Fidelity Extraction & Segmentation

Advanced engines for removing backgrounds and understanding image content.

* **`design-extraction` (Production Service)**
* **Tech Stack:** Docker, NVIDIA L4/T4, IS-Net, Real-ESRGAN, Google Gemini.
* **Function:** A GPU-accelerated service that extracts designs, removes backgrounds using **IS-Net**, and upscales them 4x using **Real-ESRGAN**.
* **Architecture:** Optimized for "cold starts" with a persistent model cache on the host, allowing the container to become fully operational in <30 seconds.

* **`brixel-segmentation` (Research Architecture)**
* **Tech Stack:** PyTorch, Meta DINOv3 (Vision Transformer).
* **Function:** A memory-efficient implementation of the BRIXEL architecture for semantic segmentation.
* **Key Features:**
* **K-means Mode:** Fast unsupervised segmentation (no training needed).
* **Adapter Mode:** Freezes the massive DINOv3 backbone and trains only a tiny (2M param) head, enabling training on consumer GPUs (4GB VRAM).

---

## 🚀 Getting Started

Each project runs independently. Navigate to the specific directory for setup instructions.

### Quick Links

* **To split simple grids:** [Go to image-splitter](https://www.google.com/search?q=./image-splitter)
* **To split complex/AI grids:** [Go to ai-image-splitter](https://www.google.com/search?q=./ai-image-splitter)
* **To run the removal service:** [Go to design-extraction](https://www.google.com/search?q=./design-extraction)
* **To experiment with DINOv3:** [Go to brixel-segmentation](https://www.google.com/search?q=./brixel-segmentation)

## 🛠️ Common Prerequisites

Depending on the tool you choose, you will likely need:

1. **Python 3.10+** (for all projects).
2. **Docker & NVIDIA Container Toolkit** (for `design-extraction`).
3. **NVIDIA GPU** (Recommended for `ai-image-splitter`, `design-extraction`, and `brixel-segmentation`).
4. **Google Gemini API Key** (Required for the design extraction pipeline).

## 🤝 License

This monorepo contains multiple projects. Please check the `LICENSE` file in each individual subdirectory for specific licensing terms. Generally, the tools are licensed under MIT.
