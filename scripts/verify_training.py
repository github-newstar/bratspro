"""Quick verification script for training pipeline using synthetic data."""

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.metrics.dice import DiceMetrics
from src.metrics.hausdorff import HD95Metrics
from src.models.unet3d import UNet3D
from src.training.losses import combined_loss


class SyntheticDataset(Dataset):
    """Synthetic dataset for quick testing."""

    def __init__(self, num_samples: int = 4, patch_size: int = 64):
        self.num_samples = num_samples
        self.patch_size = patch_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        # Generate random synthetic data
        # Image: 4 channels (T1, T1c, T2, FLAIR)
        image = torch.randn(4, self.patch_size, self.patch_size, self.patch_size)

        # Label: 3 classes (background, TC, WT, ET)
        # Create random tumor-like regions
        label = torch.zeros((self.patch_size, self.patch_size, self.patch_size), dtype=torch.long)

        # Randomly place tumor regions
        center = self.patch_size // 2
        radius = self.patch_size // 4

        # Create spherical tumor region
        for z in range(self.patch_size):
            for y in range(self.patch_size):
                for x in range(self.patch_size):
                    dist = ((z - center) ** 2 + (y - center) ** 2 + (x - center) ** 2) ** 0.5
                    if dist < radius:
                        if dist < radius // 2:
                            label[z, y, x] = 3  # ET
                        elif dist < radius * 0.7:
                            label[z, y, x] = 1  # TC
                        else:
                            label[z, y, x] = 2  # WT

        return {"image": image, "label": label}


def verify_training():
    """Verify training pipeline with synthetic data."""

    print("=" * 60)
    print("Training Pipeline Verification")
    print("=" * 60)

    # Device
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"\n📱 Device: {device}")

    # Create model
    print("\n🔧 Creating 3D U-Net model...")
    model = UNet3D(
        in_channels=4,
        out_channels=3,
        init_features=16,  # Smaller for testing
    )
    model = model.to(device)

    num_params = model.get_num_params()
    print(f"   Model parameters: {num_params:,}")

    # Create synthetic dataset
    print("\n📦 Creating synthetic dataset...")
    train_dataset = SyntheticDataset(num_samples=8, patch_size=64)
    val_dataset = SyntheticDataset(num_samples=4, patch_size=64)

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(val_dataset)}")

    # Loss and optimizer
    print("\n⚙️  Setting up loss and optimizer...")
    criterion = lambda pred, target: combined_loss(pred, target, dice_weight=1.0, ce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Metrics
    dice_metrics = DiceMetrics()
    hd95_metrics = HD95Metrics()

    # Training loop
    print("\n🚀 Starting training loop...")
    num_epochs = 2
    history = {"train_loss": [], "train_dice": [], "val_loss": [], "val_dice": [], "val_hd95": []}

    for epoch in range(num_epochs):
        epoch_start = time.time()

        # Training
        model.train()
        train_loss = 0.0
        train_dice = 0.0

        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Forward pass
            logits = model(images)
            loss = criterion(logits, labels)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            batch_metrics = dice_metrics.compute_per_region_dice(logits, labels)

            train_loss += loss.item()
            train_dice += batch_metrics["dice_mean"]

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_hd95 = 0.0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                logits = model(images)
                loss = criterion(logits, labels)

                batch_dice = dice_metrics.compute_per_region_dice(logits, labels)
                batch_hd95 = hd95_metrics.compute_per_region_hd95(logits, labels)

                val_loss += loss.item()
                val_dice += batch_dice["dice_mean"]
                val_hd95 += (
                    batch_hd95["hd95_mean"] if batch_hd95["hd95_mean"] != float("inf") else 0.0
                )

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        val_hd95 /= len(val_loader)

        epoch_time = time.time() - epoch_start

        # Log
        history["train_loss"].append(train_loss)
        history["train_dice"].append(train_dice)
        history["val_loss"].append(val_loss)
        history["val_dice"].append(val_dice)
        history["val_hd95"].append(val_hd95)

        print(f"\n   Epoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
        print(f"   Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
        print(
            f"   Val Loss:   {val_loss:.4f} | Val Dice:   {val_dice:.4f} | Val HD95: {val_hd95:.2f}mm"
        )

    # Summary
    print("\n" + "=" * 60)
    print("✅ Training Pipeline Verification Complete!")
    print("=" * 60)
    print(f"\nFinal Results:")
    print(f"  Train Dice: {history['train_dice'][-1]:.4f}")
    print(f"  Val Dice:   {history['val_dice'][-1]:.4f}")
    print(f"  Val HD95:   {history['val_hd95'][-1]:.2f} mm")
    print(f"\nModel Size: {num_params:,} parameters")

    # Memory info
    if device.type == "cuda":
        print(f"\nGPU Memory:")
        print(f"  Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  Cached:    {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    elif device.type == "mps":
        print(f"\nMPS (Apple Silicon): Active")

    return history


if __name__ == "__main__":
    verify_training()
