"""End-to-end verification of MONAI-based training pipeline.

Uses MONAI SegResNet with CacheDataset and sliding_window_inference
to validate the refactored pipeline works correctly.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers.utils import sliding_window_inference
from monai.losses.dice import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import SegResNet
from monai.transforms import AsDiscrete, Compose

from src.data.dataset import get_brats_file_list
from src.data.monai_transforms import get_train_transforms, get_val_transforms


def create_synthetic_files(num_samples: int = 4) -> list[dict]:
    """Create synthetic file list for testing without real data."""
    import tempfile

    import nibabel as nib
    import numpy as np

    tmp_dir = Path(tempfile.mkdtemp())
    files = []

    for i in range(num_samples):
        patient_dir = tmp_dir / f"Patient_{i:03d}"
        patient_dir.mkdir()

        shape = (64, 64, 64)
        affine = np.eye(4)

        modality_paths = []
        for mod in ["t1n", "t1c", "t2w", "t2f"]:
            data = np.random.randn(*shape).astype(np.float32)
            nii = nib.Nifti1Image(data, affine)
            path = patient_dir / f"Patient_{i:03d}-{mod}.nii.gz"
            nib.save(nii, path)
            modality_paths.append(str(path))

        seg = np.zeros(shape, dtype=np.uint8)
        center = 32
        for z in range(shape[0]):
            for y in range(shape[1]):
                for x in range(shape[2]):
                    dist = ((z - center) ** 2 + (y - center) ** 2 + (x - center) ** 2) ** 0.5
                    if dist < 12:
                        if dist < 6:
                            seg[z, y, x] = 4
                        elif dist < 9:
                            seg[z, y, x] = 1
                        else:
                            seg[z, y, x] = 2
        seg_nii = nib.Nifti1Image(seg, affine)
        seg_path = patient_dir / f"Patient_{i:03d}-seg.nii.gz"
        nib.save(seg_nii, seg_path)

        files.append(
            {
                "image": modality_paths,
                "label": str(seg_path),
                "patient_id": f"Patient_{i:03d}",
            }
        )

    return files


def verify_monai_pipeline(
    use_real_data: bool = False,
    data_dir: str | None = None,
    num_samples: int = 4,
    num_epochs: int = 2,
    batch_size: int = 1,
    patch_size: tuple[int, int, int] = (64, 64, 64),
):
    """
    Verify MONAI pipeline with minimal configuration.

    Args:
        use_real_data: If True, use real BraTS data from data_dir
        data_dir: Path to BraTS dataset (required if use_real_data=True)
        num_samples: Number of synthetic samples to generate
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        patch_size: Patch size for random crop
    """
    print("=" * 70)
    print("MONAI Pipeline End-to-End Verification")
    print("=" * 70)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"\n📱 Device: {device}")

    print("\n📦 Preparing data...")
    if use_real_data and data_dir:
        train_files = get_brats_file_list(data_dir, split="train")[:num_samples]
        val_files = get_brats_file_list(data_dir, split="val")[: max(1, num_samples // 2)]
        print(f"   Using real BraTS data: {len(train_files)} train, {len(val_files)} val")
    else:
        all_files = create_synthetic_files(num_samples)
        split_idx = max(1, len(all_files) * 3 // 4)
        train_files = all_files[:split_idx]
        val_files = all_files[split_idx:]
        print(f"   Using synthetic data: {len(train_files)} train, {len(val_files)} val")

    print("\n🔧 Creating transforms...")
    train_transforms = get_train_transforms(
        patch_size=patch_size,
        num_samples=1,
        use_multi_channel=True,
    )
    val_transforms = get_val_transforms(use_multi_channel=True)

    print("\n📊 Creating datasets...")
    train_ds = CacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=0,
    )
    val_ds = CacheDataset(
        data=val_files,
        transform=val_transforms,
        cache_rate=1.0,
        num_workers=0,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    print("\n🏗️  Creating SegResNet model...")
    model = SegResNet(
        spatial_dims=3,
        init_filters=8,
        in_channels=4,
        out_channels=3,
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,} ({num_params / 1e6:.2f}M)")

    print("\n⚙️  Setting up loss and optimizer...")
    loss_fn = DiceCELoss(
        include_background=False,
        to_onehot_y=False,
        sigmoid=True,
        squared_pred=True,
        lambda_dice=1.0,
        lambda_ce=1.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = Compose([AsDiscrete(argmax=False, threshold=0.5)])
    post_label = Compose([AsDiscrete(threshold=0.5)])

    print("\n🚀 Starting training...")
    best_dice = 0.0
    history = {"train_loss": [], "val_dice": []}

    for epoch in range(num_epochs):
        epoch_start = time.time()

        model.train()
        train_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (batch_idx + 1) % max(1, len(train_loader) // 2) == 0:
                print(
                    f"   Epoch {epoch + 1} | Batch {batch_idx + 1}/{len(train_loader)} | Loss: {loss.item():.4f}"
                )

        train_loss /= len(train_loader)

        model.eval()
        with torch.no_grad():
            for val_batch in val_loader:
                val_images = val_batch["image"].to(device)
                val_labels = val_batch["label"].to(device)

                val_outputs = sliding_window_inference(
                    inputs=val_images,
                    roi_size=patch_size,
                    sw_batch_size=2,
                    predictor=model,
                    overlap=0.25,
                )

                val_outputs_list = decollate_batch(val_outputs)
                val_labels_list = decollate_batch(val_labels)

                val_outputs_post = [post_pred(x) for x in val_outputs_list]
                val_labels_post = [post_label(x) for x in val_labels_list]

                dice_metric(y_pred=val_outputs_post, y=val_labels_post)

            val_dice = dice_metric.aggregate().item()
            dice_metric.reset()

        epoch_time = time.time() - epoch_start
        history["train_loss"].append(train_loss)
        history["val_dice"].append(val_dice)

        print(f"\n   ✓ Epoch {epoch + 1}/{num_epochs} completed in {epoch_time:.1f}s")
        print(f"     Train Loss: {train_loss:.4f}")
        print(f"     Val Dice:   {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            print(f"     ★ New best Dice: {best_dice:.4f}")

    print("\n" + "=" * 70)
    print("✅ MONAI Pipeline Verification Complete!")
    print("=" * 70)
    print(f"\n📈 Final Results:")
    print(f"   Best Val Dice: {best_dice:.4f}")
    print(f"   Final Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"   Model Size: {num_params:,} parameters")

    if device.type == "cuda":
        print(f"\n💾 GPU Memory:")
        print(f"   Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"   Cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    elif device.type == "mps":
        print(f"\n💾 MPS (Apple Silicon): Active")

    print("\n🔍 Pipeline components verified:")
    print("   ✓ MONAI CacheDataset")
    print("   ✓ Dictionary-based transforms (LoadImaged, RandCropByPosNegLabeld, etc.)")
    print("   ✓ Multi-channel BraTS label conversion")
    print("   ✓ SegResNet model")
    print("   ✓ DiceCELoss")
    print("   ✓ sliding_window_inference")
    print("   ✓ DiceMetric evaluation")

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify MONAI pipeline")
    parser.add_argument("--real-data", action="store_true", help="Use real BraTS data")
    parser.add_argument(
        "--data-dir", type=str, default="data/BraTS2023", help="BraTS data directory"
    )
    parser.add_argument("--samples", type=int, default=4, help="Number of samples")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")

    args = parser.parse_args()

    verify_monai_pipeline(
        use_real_data=args.real_data,
        data_dir=args.data_dir,
        num_samples=args.samples,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
    )
