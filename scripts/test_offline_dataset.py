"""
Test offline augmented dataset loader.

Verifies that the OfflineAugmentedDataset works correctly.
"""

import torch
from src.data.offline_augmentation import OfflineAugmentedDataset


def test_offline_dataset():
    """Test offline dataset loading."""
    print("=" * 60)
    print("Testing Offline Augmented Dataset")
    print("=" * 60)

    # Create dataset
    augmented_dir = "data/BraTS2023_augmented_test"
    print(f"\nLoading augmented data from: {augmented_dir}")

    dataset = OfflineAugmentedDataset(
        augmented_dir=augmented_dir,
        transform=None,
    )

    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Total samples: {len(dataset)}")

    # Test loading a few samples
    print(f"\nTesting sample loading...")
    for idx in [0, 100, 300, 599]:
        if idx < len(dataset):
            sample = dataset[idx]
            image = sample["image"]
            label = sample["label"]
            patient_id = sample["patient_id"]

            print(f"\n  Sample {idx} ({patient_id}):")
            print(f"    Image shape: {image.shape}")
            print(f"    Label shape: {label.shape}")
            print(f"    Image range: [{image.min():.3f}, {image.max():.3f}]")
            print(f"    Label unique values: {torch.unique(label).tolist()}")
            print(f"    Tumor voxels: {(label > 0).sum().item()}")

            # Verify data integrity
            assert image.shape[0] == 4, "Expected 4 modalities"
            assert len(label.shape) == 3, "Expected 3D label"
            assert label.min() >= 0 and label.max() <= 3, "Label values out of range"

    # Test batch loading with DataLoader
    print(f"\nTesting DataLoader integration...")
    from torch.utils.data import DataLoader

    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
    )

    batch = next(iter(dataloader))
    print(f"  Batch image shape: {batch['image'].shape}")
    print(f"  Batch label shape: {batch['label'].shape}")
    print(f"  Patient IDs: {batch['patient_id']}")

    # Analyze dataset statistics
    print(f"\nAnalyzing dataset statistics...")

    # Sample 50 random images
    import random
    sample_indices = random.sample(range(len(dataset)), min(50, len(dataset)))

    tumor_voxels_list = []
    label_distributions = {0: 0, 1: 0, 2: 0, 3: 0}

    for idx in sample_indices:
        sample = dataset[idx]
        label = sample["label"]
        tumor_mask = label > 0
        tumor_voxels = tumor_mask.sum().item()
        tumor_voxels_list.append(tumor_voxels)

        # Count label values
        unique, counts = torch.unique(label, return_counts=True)
        for i, val in enumerate(unique):
            label_distributions[val.item()] += counts[i].item()

    import numpy as np

    print(f"  Tumor voxels (mean ± std): {np.mean(tumor_voxels_list):.1f} ± {np.std(tumor_voxels_list):.1f}")
    print(f"  Tumor voxels (min, max): {np.min(tumor_voxels_list)}, {np.max(tumor_voxels_list)}")
    print(f"  Label distribution:")
    total_voxels = sum(label_distributions.values())
    for label_val, count in label_distributions.items():
        percentage = (count / total_voxels) * 100
        print(f"    Label {label_val}: {count:,} voxels ({percentage:.2f}%)")

    print(f"\n✓ All tests passed!")
    print(f"  - Offline dataset loading works correctly")
    print(f"  - DataLoader integration verified")
    print(f"  - Data integrity checks passed")


if __name__ == "__main__":
    test_offline_dataset()
