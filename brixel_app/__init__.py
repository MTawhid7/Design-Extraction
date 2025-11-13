# brixel_app/__init__.py
"""
BRIXEL: Efficient Image Segmentation with DINOv3

A complete implementation of the BRIXEL architecture for memory-efficient
semantic segmentation using Meta's DINOv3 Vision Transformer.

Modules:
    - model: Main BRIXELModel class for inference and training
    - brixel_adapter: Adapter architectures (lightweight and full)
    - utils: Visualization and analysis utilities
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .model import BRIXELModel
from .brixel_adapter import BRIXELAdapter, BRIXELHead, load_dinov3_weights
from .utils import visualize_segmentation, analyze_segments

__all__ = [
    'BRIXELModel',
    'BRIXELAdapter',
    'BRIXELHead',
    'load_dinov3_weights',
    'visualize_segmentation',
    'analyze_segments',
]