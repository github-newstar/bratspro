"""
Offline data augmentation pipeline for 3D brain tumor segmentation.

This module provides functionality to pre-generate augmented datasets
and save them to disk for faster training.
"""

from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import (
    get_aggressive_transforms,
    get_basic_transforms,
    get_standard_transforms,
)


class OfflineAugmentedDataset(Dataset):
    """
    Dataset wrapper that loads pre-generated augmented samples from disk.

    This allows for faster training as augmentation is done offline.
    """

    def __init__(
        self,
        augmented_dir: str,
        transform: Callable | None = None,
    ) -> None:
        """
        Initialize offline augmented dataset.

        Args:
            augmented_dir: Directory containing pre-augmented samples
            transform: Optional additional transforms to apply
        """
        self.augmented_dir = Path(augmented_dir)
        self.transform = transform

        # Find all augmented samples
        self.samples = list(self.augmented_dir.glob("*.pt"))
        if len(self.samples) == 0:
            raise ValueError(f"No augmented samples found in {augmented_dir}")

        print(f"Found {len(self.samples)} augmented samples in {augmented_dir}")

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Load and return an augmented sample.

        Args:
            idx: Sample index

        Returns:
            Dictionary with 'image', 'label', and 'patient_id' keys
        """
        sample_path = self.samples[idx]

        # Load pre-saved augmented sample
        data = torch.load(sample_path)

        # Apply additional transforms if specified
        if self.transform is not None:
            data["image"], data["label"] = self.transform(
                data["image"], data["label"]
            )

        return data


def generate_offline_augmentation(
    dataset: BraTS2023Dataset,
    output_dir: str,
    n_augmented: int = 5,
    augment_type: str = "aggressive",
    overwrite: bool = False,
    max_samples: int | None = None,
) -> None:
    """
    Generate augmented versions of all samples in the dataset.

    Args:
        dataset: Original dataset to augment
        output_dir: Directory to save augmented samples
        n_augmented: Number of augmented versions per sample (default: 5)
        augment_type: Type of augmentation - 'basic', 'standard', or 'aggressive'
        overwrite: Whether to overwrite existing augmented samples
        max_samples: Maximum number of samples to process (None for all)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Select augmentation function
    augment_functions = {
        "basic": get_basic_transforms,
        "standard": get_standard_transforms,
        "aggressive": get_aggressive_transforms,
    }

    if augment_type not in augment_functions:
        raise ValueError(
            f"Invalid augment_type: {augment_type}. "
            f"Must be one of {list(augment_functions.keys())}"
        )

    transform = augment_functions[augment_type](p=0.5)

    print(f"Generating {n_augmented}x augmented samples ({augment_type})...")
    print(f"Output directory: {output_dir}")

    # Determine number of samples to process
    n_samples = min(len(dataset), max_samples) if max_samples else len(dataset)
    print(f"Processing {n_samples} samples (dataset size: {len(dataset)})")

    # Generate augmented samples
    for idx in tqdm(range(n_samples), desc="Augmenting dataset"):
        # Load original sample
        sample = dataset[idx]
        patient_id = sample["patient_id"]

        # Save original sample
        original_path = output_path / f"{patient_id}_original.pt"
        if not original_path.exists() or overwrite:
            torch.save(sample, original_path)

        # Generate and save augmented versions
        for aug_idx in range(n_augmented):
            aug_sample_path = output_path / f"{patient_id}_aug_{aug_idx}.pt"

            # Skip if exists and not overwriting
            if aug_sample_path.exists() and not overwrite:
                continue

            # Apply augmentation
            aug_image, aug_label = transform(sample["image"], sample["label"])

            # Create augmented sample dictionary
            aug_sample = {
                "image": aug_image,
                "label": aug_label,
                "patient_id": f"{patient_id}_aug_{aug_idx}",
            }

            # Save augmented sample
            torch.save(aug_sample, aug_sample_path)

    print(f"✓ Generated {n_samples * (n_augmented + 1)} total samples")
    print(f"  - {n_samples} original samples")
    print(f"  - {n_samples * n_augmented} augmented samples")


def create_offline_augmented_dataset(
    root_dir: str,
    output_dir: str,
    augment_type: str = "aggressive",
    n_augmented: int = 5,
    split: str = "train",
    patch_size: int = 128,
) -> OfflineAugmentedDataset:
    """
    Create an offline augmented dataset from original data.

    This is a convenience function that combines dataset loading and augmentation.

    Args:
        root_dir: Root directory of original BraTS dataset
        output_dir: Directory to save/load augmented samples
        augment_type: Type of augmentation to use
        n_augmented: Number of augmented versions per sample
        split: Data split ('train' or 'val')
        patch_size: Patch size for extracting volumes

    Returns:
        OfflineAugmentedDataset instance
    """
    # Create original dataset
    original_dataset = BraTS2023Dataset(
        root_dir=root_dir,
        split=split,
        transform=None,  # No transform, we'll apply augmentation
        patch_size=patch_size,
    )

    # Generate augmented samples if output directory is empty
    output_path = Path(output_dir)
    if not output_path.exists() or len(list(output_path.glob("*.pt"))) == 0:
        print(f"Output directory {output_dir} is empty. Generating augmented samples...")
        generate_offline_augmentation(
            dataset=original_dataset,
            output_dir=output_dir,
            n_augmented=n_augmented,
            augment_type=augment_type,
            overwrite=False,
        )

    # Create offline augmented dataset
    augmented_dataset = OfflineAugmentedDataset(
        augmented_dir=output_dir,
        transform=None,  # No additional transform needed
    )

    return augmented_dataset


# CLI-like function for standalone usage
def main():
    """Command-line interface for offline augmentation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate offline augmented dataset for BraTS"
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default="data/BraTS2023",
        help="Root directory of BraTS dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/BraTS2023_augmented",
        help="Output directory for augmented samples",
    )
    parser.add_argument(
        "--augment-type",
        type=str,
        default="aggressive",
        choices=["basic", "standard", "aggressive"],
        help="Type of augmentation",
    )
    parser.add_argument(
        "--n-augmented",
        type=int,
        default=5,
        help="Number of augmented versions per sample",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing augmented samples",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process (None for all)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=128,
        help="Patch size for extracting volumes (default: 128)",
    )

    args = parser.parse_args()

    # Create dataset
    dataset = BraTS2023Dataset(
        root_dir=args.root_dir,
        split="train",
        transform=None,
        patch_size=args.patch_size,
    )

    # Generate augmented samples
    generate_offline_augmentation(
        dataset=dataset,
        output_dir=args.output_dir,
        n_augmented=args.n_augmented,
        augment_type=args.augment_type,
        overwrite=args.overwrite,
        max_samples=args.max_samples,
    )

    print("\n✓ Offline augmentation complete!")
    print(f"Next: Use OfflineAugmentedDataset in training with --data-dir {args.output_dir}")


if __name__ == "__main__":
    main()
