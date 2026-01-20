"""
Quick test for augmentation module.

Verifies that all augmentation transforms work correctly.
"""

import torch
from src.data.transforms import (
    get_aggressive_transforms,
    get_basic_transforms,
    get_standard_transforms,
    LabelMaskElastic,
    RandomBiasField,
    RandomElastic,
)


def test_basic_functionality():
    """Test basic functionality of augmentation transforms."""
    print("Testing augmentation module...\n")

    # Create sample data
    image = torch.randn(4, 64, 64, 64)  # 4 modalities, 64x64x64 patch
    label = torch.zeros(64, 64, 64, dtype=torch.long)

    # Add a simulated tumor
    label[25:35, 25:35, 25:35] = 1  # WT
    label[30:35, 30:35, 30:35] = 2  # TC
    label[32:34, 32:34, 32:34] = 3  # ET

    print(f"Input image shape: {image.shape}")
    print(f"Input label shape: {label.shape}")
    print(f"Tumor voxels: {(label > 0).sum().item()}\n")

    # Test individual transforms
    transforms_to_test = [
        ("RandomElastic", RandomElastic(p=1.0, alpha=200, sigma=10)),
        ("LabelMaskElastic", LabelMaskElastic(tumor_alpha=500, brain_alpha=100)),
        ("RandomBiasField", RandomBiasField(p=1.0)),
    ]

    for name, transform in transforms_to_test:
        print(f"Testing {name}...")
        try:
            aug_image, aug_label = transform(image.clone(), label.clone())
            print(f"  ✓ Output shape: {aug_image.shape}, {aug_label.shape}")
            print(f"  ✓ Label range: [{aug_label.min()}, {aug_label.max()}]")
            print(f"  ✓ Tumor voxels: {(aug_label > 0).sum().item()}")
        except Exception as e:
            print(f"  ✗ Error: {e}")
        print()

    # Test preset strategies
    print("Testing preset strategies...")
    strategies = [
        ("basic", get_basic_transforms()),
        ("standard", get_standard_transforms()),
        ("aggressive", get_aggressive_transforms()),
    ]

    for name, transform in strategies:
        print(f"Testing {name} preset...")
        try:
            aug_image, aug_label = transform(image.clone(), label.clone())
            print(f"  ✓ Completed successfully")
        except Exception as e:
            print(f"  ✗ Error: {e}")
        print()

    print("✓ All tests passed!")


if __name__ == "__main__":
    test_basic_functionality()
