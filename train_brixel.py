# train_brixel.py
"""
Training script for BRIXEL adapter on segmentation datasets.
Supports popular datasets like ADE20K, Cityscapes, COCO-Stuff, etc.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from tqdm import tqdm

from brixel_app.model import BRIXELModel


class SegmentationDataset(Dataset):
    """
    Generic segmentation dataset loader.
    Expects directory structure:
        dataset/
            images/
                img1.jpg
                img2.jpg
            labels/
                img1.png
                img2.png
    """
    def __init__(self, images_dir, labels_dir, size=518, num_classes=150):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.size = size
        self.num_classes = num_classes

        # Get image paths
        self.image_paths = sorted(list(self.images_dir.glob('*.jpg')) +
                                  list(self.images_dir.glob('*.png')))

        print(f"📚 Loaded {len(self.image_paths)} images from {images_dir}")

    def __len__(self):
        return len(self.image_paths)

    def preprocess_image(self, img):
        """Preprocess image to match DINOv3 input."""
        w, h = img.size
        scale = self.size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h), Image.LANCZOS)

        # Pad to square
        padded = Image.new('RGB', (self.size, self.size), (0, 0, 0))
        pad_w = (self.size - new_w) // 2
        pad_h = (self.size - new_h) // 2
        padded.paste(img_resized, (pad_w, pad_h))

        # Normalize
        img_array = np.array(padded, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_array = (img_array - mean) / std

        return torch.from_numpy(img_array).permute(2, 0, 1)

    def preprocess_label(self, label_img):
        """Preprocess label mask."""
        label_array = np.array(label_img, dtype=np.int64)

        # Resize label to match preprocessed image size
        label_tensor = torch.from_numpy(label_array).unsqueeze(0).float()
        label_resized = F.interpolate(
            label_tensor.unsqueeze(0),
            size=(self.size, self.size),
            mode='nearest'
        ).squeeze().long()

        # Clamp to valid class range
        label_resized = torch.clamp(label_resized, 0, self.num_classes - 1)

        return label_resized

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')

        # Load corresponding label
        label_path = self.labels_dir / img_path.name.replace('.jpg', '.png')
        if not label_path.exists():
            # Try without extension change
            label_path = self.labels_dir / img_path.name

        if label_path.exists():
            label = Image.open(label_path)
        else:
            # Create dummy label if not found
            print(f"⚠️  Label not found for {img_path.name}, using zeros")
            label = Image.new('L', img.size, 0)

        # Preprocess
        img_tensor = self.preprocess_image(img)
        label_tensor = self.preprocess_label(label)

        return img_tensor, label_tensor


def compute_metrics(predictions, labels, num_classes, ignore_index=255):
    """Compute mIoU and pixel accuracy."""
    mask = labels != ignore_index
    predictions = predictions[mask]
    labels = labels[mask]

    # Pixel accuracy
    correct = (predictions == labels).sum().item()
    total = labels.numel()
    pixel_acc = correct / total if total > 0 else 0

    # IoU per class
    ious = []
    for cls in range(num_classes):
        pred_mask = predictions == cls
        label_mask = labels == cls

        intersection = (pred_mask & label_mask).sum().item()
        union = (pred_mask | label_mask).sum().item()

        if union > 0:
            ious.append(intersection / union)

    miou = np.mean(ious) if ious else 0

    return miou, pixel_acc


def train_brixel_adapter(config_path='train_config.yaml'):
    """Main training function."""
    print("\n" + "="*80)
    print("🎯 TRAINING BRIXEL ADAPTER")
    print("="*80 + "\n")

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_classes = config['num_classes']
    batch_size = config['batch_size']
    epochs = config['epochs']
    lr = config['learning_rate']

    # Create datasets
    train_dataset = SegmentationDataset(
        images_dir=config['train_images'],
        labels_dir=config['train_labels'],
        size=config.get('image_size', 518),
        num_classes=num_classes
    )

    val_dataset = SegmentationDataset(
        images_dir=config['val_images'],
        labels_dir=config['val_labels'],
        size=config.get('image_size', 518),
        num_classes=num_classes
    ) if config.get('val_images') else None

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    ) if val_dataset else None

    # Initialize model
    mode = config.get('mode', 'adapter')
    brixel = BRIXELModel(
        model_name=config['model_name'],
        mode=mode,
        num_classes=num_classes,
        device=device,
        weights_path=config.get('weights_path')
    )

    # Setup training
    optimizer = torch.optim.AdamW(
        brixel.seg_head.parameters(),
        lr=lr,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    criterion = torch.nn.CrossEntropyLoss(ignore_index=255)

    best_miou = 0.0
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(exist_ok=True)

    # Training loop
    for epoch in range(epochs):
        print(f"\n{'='*80}")
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"{'='*80}")

        # Training phase
        brixel.seg_head.train()
        train_loss = 0.0
        train_miou = 0.0
        train_acc = 0.0

        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)

            # Extract features (backbone frozen)
            with torch.no_grad():
                features_dict = brixel.backbone.forward_features(images)
                features = features_dict['x_norm_patchtokens']

            # Forward through adapter
            logits = brixel.seg_head(features)

            # Upsample to match label size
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

            # Metrics
            with torch.no_grad():
                preds = torch.argmax(logits_up, dim=1)
                miou, acc = compute_metrics(
                    preds.cpu().numpy().flatten(),
                    labels.cpu().numpy().flatten(),
                    num_classes
                )

            train_loss += loss.item()
            train_miou += miou
            train_acc += acc

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mIoU': f'{miou:.4f}',
                'acc': f'{acc:.4f}'
            })

        train_loss /= len(train_loader)
        train_miou /= len(train_loader)
        train_acc /= len(train_loader)

        # Validation phase
        if val_loader:
            brixel.seg_head.eval()
            val_loss = 0.0
            val_miou = 0.0
            val_acc = 0.0

            with torch.no_grad():
                pbar = tqdm(val_loader, desc='Validation')
                for images, labels in pbar:
                    images = images.to(device)
                    labels = labels.to(device)

                    # Extract features
                    features_dict = brixel.backbone.forward_features(images)
                    features = features_dict['x_norm_patchtokens']

                    # Forward
                    logits = brixel.seg_head(features)
                    logits_up = F.interpolate(
                        logits,
                        size=labels.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    )

                    loss = criterion(logits_up, labels)

                    # Metrics
                    preds = torch.argmax(logits_up, dim=1)
                    miou, acc = compute_metrics(
                        preds.cpu().numpy().flatten(),
                        labels.cpu().numpy().flatten(),
                        num_classes
                    )

                    val_loss += loss.item()
                    val_miou += miou
                    val_acc += acc

                    pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'mIoU': f'{miou:.4f}',
                        'acc': f'{acc:.4f}'
                    })

            val_loss /= len(val_loader)
            val_miou /= len(val_loader)
            val_acc /= len(val_loader)

            print(f"\nTrain Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f} | Val Acc: {val_acc:.4f}")

            # Save best model
            if val_miou > best_miou:
                best_miou = val_miou
                save_path = output_dir / 'best_brixel_adapter.pth'
                brixel.save_adapter(str(save_path))
                print(f"✅ Saved new best model (mIoU: {best_miou:.4f})")
        else:
            print(f"\nTrain Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f} | Train Acc: {train_acc:.4f}")

        # Update learning rate
        scheduler.step()

        # Save checkpoint
        if (epoch + 1) % config.get('save_freq', 10) == 0:
            checkpoint_path = output_dir / f'adapter_epoch_{epoch+1}.pth'
            brixel.save_adapter(str(checkpoint_path))

    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print(f"Best mIoU: {best_miou:.4f}")
    print(f"Models saved in: {output_dir}")
    print("="*80)


if __name__ == "__main__":
    train_brixel_adapter()