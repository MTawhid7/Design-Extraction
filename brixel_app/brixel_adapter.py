# brixel_app/brixel_adapter.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

class BRIXELAdapter(nn.Module):
    """
    BRIXEL Adapter: A lightweight trainable head for DINOv3 features.

    Architecture:
    - Takes frozen DINOv3 patch features as input
    - Applies lightweight convolutional layers for segmentation
    - Uses skip connections and upsampling for dense predictions
    """
    def __init__(self, in_channels=768, hidden_dim=256, num_classes=150):
        super().__init__()

        # Adapter layers
        self.adapter_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        self.adapter_conv2 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        self.adapter_conv3 = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # Segmentation head
        self.seg_head = nn.Conv2d(hidden_dim, num_classes, 1)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize adapter weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features):
        """
        Args:
            features: [B, N, C] patch tokens from DINOv3
        Returns:
            segmentation logits: [B, num_classes, H, W]
        """
        B, N, C = features.shape
        H = W = int(N ** 0.5)

        # Reshape to spatial format [B, C, H, W]
        x = features.transpose(1, 2).reshape(B, C, H, W)

        # Apply adapter layers
        x = self.adapter_conv1(x)
        x = self.adapter_conv2(x)
        x = self.adapter_conv3(x)

        # Generate segmentation logits
        logits = self.seg_head(x)

        return logits


class BRIXELHead(nn.Module):
    """
    Advanced BRIXEL segmentation head with multi-scale features.
    """
    def __init__(self, in_channels=768, hidden_dim=256, num_classes=150):
        super().__init__()

        # Multi-scale feature processing
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # Depth-wise separable convolution for efficiency
        self.dwconv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 4, hidden_dim, 1),
            nn.Sigmoid()
        )

        # Final segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 2, num_classes, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features):
        """
        Args:
            features: [B, N, C] patch tokens
        Returns:
            logits: [B, num_classes, H, W]
        """
        B, N, C = features.shape
        H = W = int(N ** 0.5)

        # Reshape to spatial
        x = features.transpose(1, 2).reshape(B, C, H, W)

        # Feature extraction
        x = self.conv1(x)
        x = self.dwconv(x)

        # Apply attention
        att = self.attention(x)
        x = x * att

        # Segmentation
        logits = self.seg_head(x)

        return logits


def load_dinov3_weights(model, weight_path):
    """
    Load pretrained DINOv3 weights into the model.

    Args:
        model: DINOv3 model instance
        weight_path: Path to .pth weights file
    """
    if not Path(weight_path).exists():
        print(f"⚠️  Weight file not found: {weight_path}")
        print("   Loading from torch.hub instead...")
        return model

    print(f"📦 Loading DINOv3 weights from {weight_path}...")

    try:
        checkpoint = torch.load(weight_path, map_location='cpu')

        # Handle different checkpoint formats
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Load weights
        msg = model.load_state_dict(state_dict, strict=False)
        print(f"✅ Loaded pretrained weights")
        if msg.missing_keys:
            print(f"   Missing keys: {len(msg.missing_keys)}")
        if msg.unexpected_keys:
            print(f"   Unexpected keys: {len(msg.unexpected_keys)}")

    except Exception as e:
        print(f"⚠️  Failed to load weights: {e}")
        print("   Continuing with torch.hub weights...")

    return model