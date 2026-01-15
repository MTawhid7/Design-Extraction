# brixel_app/model.py
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
from sklearn.cluster import KMeans
import warnings

from .brixel_adapter import BRIXELAdapter, BRIXELHead, load_dinov3_weights

warnings.filterwarnings('ignore')

class BRIXELModel:
    """
    Complete BRIXEL implementation with DINOv3 backbone and trainable adapter.

    Modes:
    - 'kmeans': Simple K-means clustering (fast, no training needed)
    - 'adapter': Lightweight adapter head (requires training)
    - 'full': Full BRIXEL head with attention (best quality, requires training)
    """
    def __init__(self, model_name='dinov3_vitb16', mode='kmeans',
                 num_classes=150, device='cuda', weights_path=None):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model_name = model_name
        self.mode = mode
        self.num_classes = num_classes
        self.weights_path = weights_path

        print(f"\n🚀 Initializing BRIXEL ({mode} mode) with {model_name} on {self.device}...")

        # Initialize backbone
        self.backbone = self._initialize_backbone()

        # Initialize segmentation head based on mode
        if mode == 'adapter':
            self.seg_head = BRIXELAdapter(
                in_channels=self._get_feature_dim(),
                hidden_dim=256,
                num_classes=num_classes
            ).to(self.device)
            print(f"   ✅ Initialized lightweight adapter head")
        elif mode == 'full':
            self.seg_head = BRIXELHead(
                in_channels=self._get_feature_dim(),
                hidden_dim=256,
                num_classes=num_classes
            ).to(self.device)
            print(f"   ✅ Initialized full BRIXEL head")
        else:
            self.seg_head = None
            print(f"   ✅ Using K-means clustering (no trainable head)")

    def _get_feature_dim(self):
        """Get feature dimension based on model architecture."""
        if 'vitb' in self.model_name.lower():
            return 768
        elif 'vitl' in self.model_name.lower():
            return 1024
        elif 'vitg' in self.model_name.lower():
            return 1536
        else:
            return 768

    def _initialize_backbone(self):
        """Initialize DINOv3 backbone from torch.hub or local weights."""
        print(f"   → Loading '{self.model_name}' backbone...")

        try:
            # Load from torch.hub
            model = torch.hub.load('facebookresearch/dinov3', self.model_name)

            # Try to load custom weights if provided
            if self.weights_path and Path(self.weights_path).exists():
                model = load_dinov3_weights(model, self.weights_path)

            model = model.to(self.device)
            model.eval()

            # Freeze backbone parameters
            for param in model.parameters():
                param.requires_grad = False

            return model

        except Exception as e:
            print(f"   ⚠️  Failed to initialize backbone: {e}")
            raise

    def preprocess(self, image_path, size=518):
        """Preprocess image for DINOv3."""
        if isinstance(image_path, str):
            img = Image.open(image_path).convert('RGB')
        else:
            img = image_path.convert('RGB')

        w, h = img.size
        scale = size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        # Pad to square
        padded = Image.new('RGB', (size, size), (0, 0, 0))
        pad_w = (size - new_w) // 2
        pad_h = (size - new_h) // 2
        padded.paste(img_resized, (pad_w, pad_h))

        # Normalize
        img_array = np.array(padded, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_array = (img_array - mean) / std

        tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device), img

    def extract_features(self, image_path):
        """Extract dense features from DINOv3 backbone."""
        img_tensor, original_img = self.preprocess(image_path)

        with torch.no_grad():
            features_dict = self.backbone.forward_features(img_tensor)
            # Extract patch tokens (without CLS token)
            features = features_dict['x_norm_patchtokens']

        return features, original_img

    def segment_kmeans(self, image_path, num_segments=10):
        """Segment using K-means clustering (original simple method)."""
        print(f"\n🎨 Segmenting with K-means: {Path(image_path).name}")
        features, original_img = self.extract_features(image_path)
        features_np = features.squeeze().cpu().numpy()

        n_patches = features_np.shape[0]
        patch_size = int(np.sqrt(n_patches))
        print(f"   • Feature shape: {features_np.shape}")
        print(f"   • Grid size: {patch_size}x{patch_size}")

        # K-means clustering
        kmeans = KMeans(n_clusters=num_segments, random_state=42, n_init='auto')
        labels = kmeans.fit_predict(features_np)

        # Reshape and resize to original image size
        seg_map = labels.reshape(patch_size, patch_size)
        seg_map = cv2.resize(
            seg_map.astype(np.float32),
            (original_img.size[0], original_img.size[1]),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)

        print(f"   ✅ Segmented into {num_segments} regions")
        return seg_map, original_img

    def segment_adapter(self, image_path, target_size=None):
        """Segment using trainable adapter head."""
        print(f"\n🎨 Segmenting with BRIXEL adapter: {Path(image_path).name}")

        if self.seg_head is None:
            raise ValueError("No segmentation head initialized. Use mode='adapter' or 'full'")

        features, original_img = self.extract_features(image_path)

        # Forward through adapter
        with torch.no_grad():
            logits = self.seg_head(features)

            # Upsample to target size
            if target_size is None:
                target_size = original_img.size

            logits_upsampled = F.interpolate(
                logits,
                size=target_size[::-1],  # (height, width)
                mode='bilinear',
                align_corners=False
            )

            # Get predictions
            seg_map = torch.argmax(logits_upsampled, dim=1).squeeze().cpu().numpy()

        n_segments = len(np.unique(seg_map))
        print(f"   ✅ Predicted {n_segments} classes")

        return seg_map, original_img

    def segment(self, image_path, num_segments=10):
        """
        Main segmentation interface.

        Args:
            image_path: Path to input image
            num_segments: Number of segments (only for kmeans mode)
        """
        if self.mode == 'kmeans':
            return self.segment_kmeans(image_path, num_segments)
        else:
            return self.segment_adapter(image_path)

    def train_adapter(self, train_loader, val_loader=None, epochs=50, lr=1e-3):
        """
        Train the adapter head on a labeled dataset.

        Args:
            train_loader: DataLoader with (images, labels)
            val_loader: Optional validation DataLoader
            epochs: Number of training epochs
            lr: Learning rate
        """
        if self.seg_head is None:
            raise ValueError("No trainable head. Initialize with mode='adapter' or 'full'")

        print(f"\n🎯 Training BRIXEL adapter for {epochs} epochs...")

        # Setup optimizer and loss
        optimizer = torch.optim.AdamW(self.seg_head.parameters(), lr=lr, weight_decay=0.01)
        criterion = torch.nn.CrossEntropyLoss(ignore_index=255)

        best_val_loss = float('inf')

        for epoch in range(epochs):
            # Training
            self.seg_head.train()
            train_loss = 0.0

            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                # Extract features (no grad for backbone)
                with torch.no_grad():
                    features_dict = self.backbone.forward_features(images)
                    features = features_dict['x_norm_patchtokens']

                # Forward through adapter
                logits = self.seg_head(features)

                # Upsample logits to match label size
                logits_up = F.interpolate(
                    logits,
                    size=labels.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )

                # Compute loss
                loss = criterion(logits_up, labels)

                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validation
            if val_loader is not None:
                val_loss = self._validate(val_loader, criterion)
                print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_adapter('best_adapter.pth')
            else:
                print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f}")

        print("✅ Training complete!")

    def _validate(self, val_loader, criterion):
        """Validation loop."""
        self.seg_head.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                features_dict = self.backbone.forward_features(images)
                features = features_dict['x_norm_patchtokens']

                logits = self.seg_head(features)
                logits_up = F.interpolate(
                    logits,
                    size=labels.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )

                loss = criterion(logits_up, labels)
                val_loss += loss.item()

        return val_loss / len(val_loader)

    def save_adapter(self, path):
        """Save adapter weights."""
        if self.seg_head is not None:
            torch.save(self.seg_head.state_dict(), path)
            print(f"💾 Adapter saved to {path}")

    def load_adapter(self, path):
        """Load adapter weights."""
        if self.seg_head is not None:
            self.seg_head.load_state_dict(torch.load(path, map_location=self.device))
            print(f"📦 Adapter loaded from {path}")
        else:
            raise ValueError("No adapter head initialized")