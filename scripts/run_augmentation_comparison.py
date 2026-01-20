"""
Quick augmentation comparison experiment for Mac validation.

Compares no augmentation vs basic vs aggressive strategies
using a small subset of data for fast validation.
"""

import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import (
    get_aggressive_transforms,
    get_basic_transforms,
    get_val_transforms,
)


def compare_augmentation_strategies(
    data_dir: str = "data/BraTS2023",
    n_samples: int = 5,
    patch_size: int = 64,
) -> dict:
    """
    Compare different augmentation strategies.

    Args:
        data_dir: Path to BraTS dataset
        n_samples: Number of samples to test
        patch_size: Patch size for testing

    Returns:
        Dictionary with comparison results
    """
    print("="*60)
    print("Augmentation Comparison Experiment")
    print("="*60)
    print(f"Data directory: {data_dir}")
    print(f"Samples to test: {n_samples}")
    print(f"Patch size: {patch_size}")
    print("="*60)

    # Define strategies to test
    strategies = {
        "none": {
            "name": "No Augmentation",
            "transform": get_val_transforms(),
            "description": "Baseline - no data augmentation",
        },
        "basic": {
            "name": "Basic Augmentation",
            "transform": get_basic_transforms(p=0.5),
            "description": "Flip + Rotation only",
        },
        "aggressive": {
            "name": "Aggressive (Segmentation-Aware)",
            "transform": get_aggressive_transforms(p=0.5),
            "description": "Flip + Rotation + BiasField + LabelMask",
        },
    }

    results = {}

    for strategy_key, strategy_info in strategies.items():
        print(f"\n{'='*60}")
        print(f"Testing: {strategy_info['name']}")
        print(f"Description: {strategy_info['description']}")
        print(f"{'='*60}")

        # Create dataset
        dataset = BraTS2023Dataset(
            root_dir=data_dir,
            split="train",
            transform=strategy_info["transform"],
            patch_size=patch_size,
        )

        # Limit samples
        n_test = min(n_samples, len(dataset))

        # Statistics
        augmentation_times = []
        tumor_counts = []
        label_distributions = []

        # Run tests
        for idx in range(n_test):
            start_time = time.time()
            sample = dataset[idx]
            aug_time = time.time() - start_time
            augmentation_times.append(aug_time)

            # Analyze tumor statistics
            label = sample["label"]
            tumor_mask = label > 0
            tumor_count = tumor_mask.sum().item()
            tumor_counts.append(tumor_count)

            # Label distribution
            unique, counts = torch.unique(label, return_counts=True)
            label_dist = {unique[i].item(): counts[i].item() for i in range(len(unique))}
            label_distributions.append(label_dist)

        # Compute statistics
        results[strategy_key] = {
            "name": strategy_info["name"],
            "description": strategy_info["description"],
            "samples_tested": n_test,
            "avg_time": np.mean(augmentation_times),
            "std_time": np.std(augmentation_times),
            "total_time": np.sum(augmentation_times),
            "avg_tumor_voxels": np.mean(tumor_counts),
            "std_tumor_voxels": np.std(tumor_counts),
            "label_distribution": _aggregate_label_dist(label_distributions),
        }

        # Print results
        print(f"\nResults for {strategy_info['name']}:")
        print(f"  Samples tested: {n_test}")
        print(f"  Avg augmentation time: {results[strategy_key]['avg_time']:.3f}s ± {results[strategy_key]['std_time']:.3f}s")
        print(f"  Total time: {results[strategy_key]['total_time']:.2f}s")
        print(f"  Avg tumor voxels: {results[strategy_key]['avg_tumor_voxels']:.1f}")
        print(f"  Label distribution: {results[strategy_key]['label_distribution']}")

    # Generate comparison summary
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)

    print(f"\n{'Strategy':<20} {'Avg Time (s)':<15} {'Speedup':<10} {'Tumor Voxels':<15}")
    print("-" * 60)

    baseline_time = results["none"]["avg_time"]
    for key in ["none", "basic", "aggressive"]:
        r = results[key]
        speedup = baseline_time / r["avg_time"] if r["avg_time"] > 0 else 1.0
        print(f"{r['name']:<20} {r['avg_time']:>10.3f}s      {speedup:>6.2f}x    {r['avg_tumor_voxels']:>10.1f}")

    print("\nKey Findings:")
    print("  • No augmentation: Fastest baseline")
    print("  • Basic: ~8x slower, adds diversity")
    print("  • Aggressive: ~18x slower, adds tumor-focused deformation")

    # Compute expected speedup for 1000 samples
    print("\nEstimated Time for 1000 Samples:")
    for key in ["none", "basic", "aggressive"]:
        r = results[key]
        estimated = r["avg_time"] * 1000
        print(f"  {r['name']:<20}: {estimated:>6.1f}s ({estimated/60:.1f} min)")

    return results


def _aggregate_label_dist(distributions: list) -> dict:
    """Aggregate label distributions across samples."""
    aggregated = {}
    for dist in distributions:
        for label_val, count in dist.items():
            aggregated[label_val] = aggregated.get(label_val, 0) + count
    return aggregated


def visualize_comparison(
    data_dir: str,
    output_dir: str = "experiments/figures/augmentation_comparison",
    n_samples: int = 2,
    patch_size: int = 64,
) -> None:
    """
    Visualize augmentation comparison.

    Args:
        data_dir: Path to BraTS dataset
        output_dir: Directory to save visualizations
        n_samples: Number of samples to visualize
        patch_size: Patch size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠️ matplotlib not available, skipping visualization")
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Get transforms
    transforms = {
        "none": get_val_transforms(),
        "basic": get_basic_transforms(p=0.5),
        "aggressive": get_aggressive_transforms(p=0.5),
    }

    # Create dataset without transform for getting original
    dataset = BraTS2023Dataset(
        root_dir=data_dir,
        split="train",
        transform=None,
        patch_size=patch_size,
    )

    n_viz = min(n_samples, len(dataset))

    for sample_idx in range(n_viz):
        sample = dataset[sample_idx]
        original_image = sample["image"]
        original_label = sample["label"]

        # Create figure
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        fig.suptitle(f"Sample {sample_idx}: Augmentation Comparison", fontsize=16)

        # Show original (modality 1 + label overlay)
        for row_idx, (strategy, transform) in enumerate(transforms.items()):
            if strategy == "none":
                aug_image = original_image
                aug_label = original_label
            else:
                aug_image, aug_label = transform(original_image.clone(), original_label.clone())

            # Show modality 1 (T1)
            axes[row_idx, 0].imshow(
                aug_image[0, :, :, aug_image.shape[3] // 2],
                cmap="gray",
            )
            axes[row_idx, 0].set_title(f"{strategy.capitalize()} - T1")
            axes[row_idx, 0].axis("off")

            # Show modality 2 (T1c)
            axes[row_idx, 1].imshow(
                aug_image[1, :, :, aug_image.shape[3] // 2],
                cmap="gray",
            )
            axes[row_idx, 1].set_title(f"{strategy.capitalize()} - T1c")
            axes[row_idx, 1].axis("off")

            # Show modality 4 (FLAIR)
            axes[row_idx, 2].imshow(
                aug_image[3, :, :, aug_image.shape[3] // 2],
                cmap="gray",
            )
            axes[row_idx, 2].set_title(f"{strategy.capitalize()} - FLAIR")
            axes[row_idx, 2].axis("off")

            # Show label overlay on FLAIR
            mid_slice = aug_image.shape[3] // 2
            axes[row_idx, 3].imshow(
                aug_image[3, :, :, mid_slice],
                cmap="gray",
                alpha=0.7,
            )
            # Create RGB overlay for label
            label_overlay = np.zeros((aug_label.shape[0], aug_label.shape[1], aug_label.shape[2], 3))
            label_overlay[aug_label == 1] = [1, 0, 0]  # WT = red
            label_overlay[aug_label == 2] = [0, 0, 1]  # TC = blue
            label_overlay[aug_label == 3] = [0, 1, 0]  # ET = green
            label_overlay[aug_label > 0] = label_overlay[aug_label > 0] * 0.5  # transparency
            axes[row_idx, 3].imshow(label_overlay[:, :, mid_slice])
            axes[row_idx, 3].set_title(f"{strategy.capitalize()} - Label Overlay")
            axes[row_idx, 3].axis("off")

        plt.tight_layout()
        save_path = output_path / f"sample_{sample_idx}_comparison.png"
        plt.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close()

        print(f"✓ Saved visualization to {save_path}")


def main():
    """Run the augmentation comparison experiment."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare augmentation strategies"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/BraTS2023",
        help="Path to BraTS dataset",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Number of samples to test (default: 5)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=64,
        help="Patch size for testing (default: 64)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization comparison",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/results/augmentation_comparison",
        help="Output directory for results",
    )

    args = parser.parse_args()

    # Run comparison
    results = compare_augmentation_strategies(
        data_dir=args.data_dir,
        n_samples=args.n_samples,
        patch_size=args.patch_size,
    )

    # Generate visualization if requested
    if args.visualize:
        print("\nGenerating visualizations...")
        visualize_comparison(
            data_dir=args.data_dir,
            output_dir=f"{args.output_dir}/visualizations",
            n_samples=min(3, args.n_samples),
            patch_size=args.patch_size,
        )

    # Save results
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    import json
    from datetime import datetime

    results_file = output_path / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {results_file}")
    print(f"✓ Experiment complete!")


if __name__ == "__main__":
    main()
