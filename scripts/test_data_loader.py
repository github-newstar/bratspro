"""Test BraTS2023 data loader."""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset


def test_data_loader():
    """Test BraTS2023 data loader."""

    print("=" * 60)
    print("BraTS2023 Data Loader Test")
    print("=" * 60)

    # Test with different splits
    for split in ["train", "val"]:
        print(f"\n📦 Testing {split} split...")

        dataset = BraTS2023Dataset(
            root_dir="data/BraTS2023",
            split=split,
            patch_size=128,
        )

        print(f"   Found {len(dataset)} samples")

        # Get first sample
        sample = dataset[0]
        print(f"   Image shape: {sample['image'].shape}")
        print(f"   Label shape: {sample['label'].shape}")
        print(f"   Patient ID: {sample['patient_id']}")
        print(f"   Image dtype: {sample['image'].dtype}")
        print(f"   Label dtype: {sample['label'].dtype}")
        print(f"   Label unique values: {torch.unique(sample['label']).tolist()}")

    # Test DataLoader
    print("\n🔄 Testing DataLoader...")
    dataset = BraTS2023Dataset(
        root_dir="data/BraTS2023",
        split="train",
        patch_size=128,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,  # Mac: 0
    )

    # Test loading a batch
    start = time.time()
    batch = next(iter(dataloader))
    load_time = time.time() - start

    print(f"   Batch image shape: {batch['image'].shape}")
    print(f"   Batch label shape: {batch['label'].shape}")
    print(f"   Batch patient IDs: {batch['patient_id']}")
    print(f"   Load time: {load_time:.2f}s")

    # Test data range
    print(f"\n📊 Data Statistics:")
    print(f"   Image range: [{batch['image'].min():.4f}, {batch['image'].max():.4f}]")
    print(f"   Image mean: {batch['image'].mean():.4f}")
    print(f"   Image std: {batch['image'].std():.4f}")
    print(f"   Label unique values: {torch.unique(batch['label']).tolist()}")

    # Count class distribution
    print(f"\n📈 Class Distribution:")
    for i in range(4):
        count = (batch['label'] == i).sum().item()
        print(f"   Class {i}: {count} voxels ({count / batch['label'].numel() * 100:.2f}%)")

    print("\n" + "=" * 60)
    print("✅ Data Loader Test Complete!")
    print("=" * 60)


if __name__ == "__main__":
    test_data_loader()
