"""
Augmentation comparison experiment script.

Compares different augmentation strategies to measure their impact on model performance.
Based on the BraTS-SSA 2025 winning approach.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import (
    get_aggressive_transforms,
    get_basic_transforms,
    get_standard_transforms,
)


def compare_augmentation_strategies(
    data_dir: str,
    strategies: list[str],
    n_samples: int = 10,
    patch_size: int = 64,
) -> dict[str, dict]:
    """
    Compare different augmentation strategies on a small subset of data.

    Args:
        data_dir: Root directory of BraTS dataset
        strategies: List of strategy names to compare
        n_samples: Number of samples to test on
        patch_size: Patch size for faster testing

    Returns:
        Dictionary with comparison results for each strategy
    """
    # Strategy mappings
    strategy_functions = {
        "basic": get_basic_transforms,
        "standard": get_standard_transforms,
        "aggressive": get_aggressive_transforms,
    }

    results = {}

    for strategy in strategies:
        print(f"\n{'='*60}")
        print(f"Testing strategy: {strategy}")
        print(f"{'='*60}")

        # Get transform function
        if strategy not in strategy_functions:
            print(f"⚠ Unknown strategy: {strategy}, skipping...")
            continue

        transform_fn = strategy_functions[strategy]
        transform = transform_fn(p=0.5)

        # Create dataset
        dataset = BraTS2023Dataset(
            root_dir=data_dir,
            split="train",
            transform=None,  # We'll apply transform manually
            patch_size=patch_size,
        )

        # Test on subset
        n_test = min(n_samples, len(dataset))

        # Statistics tracking
        augmentation_times = []
        tumor_shape_stats = []

        for idx in range(n_test):
            sample = dataset[idx]

            # Measure augmentation time
            import time

            start_time = time.time()
            aug_image, aug_label = transform(sample["image"], sample["label"])
            aug_time = time.time() - start_time

            augmentation_times.append(aug_time)

            # Track tumor statistics
            tumor_mask = (aug_label > 0)
            if tumor_mask.any():
                tumor_voxels = tumor_mask.sum().item()
                tumor_shape_stats.append(tumor_voxels)

        # Compute statistics
        results[strategy] = {
            "avg_augmentation_time": np.mean(augmentation_times),
            "std_augmentation_time": np.std(augmentation_times),
            "total_time": np.sum(augmentation_times),
            "tumor_voxels_mean": np.mean(tumor_shape_stats) if tumor_shape_stats else 0,
            "tumor_voxels_std": np.std(tumor_shape_stats) if tumor_shape_stats else 0,
            "samples_tested": n_test,
        }

        # Print summary
        print(f"\nResults for {strategy}:")
        print(f"  Avg augmentation time: {results[strategy]['avg_augmentation_time']:.3f}s")
        print(f"  Total time for {n_test} samples: {results[strategy]['total_time']:.2f}s")
        print(f"  Avg tumor voxels: {results[strategy]['tumor_voxels_mean']:.1f}")

    return results


def visualize_augmentation_comparison(
    data_dir: str,
    output_dir: str = "experiments/figures/augmentation_comparison",
    n_samples: int = 3,
    patch_size: int = 64,
) -> None:
    """
    Visualize different augmentation strategies side by side.

    Args:
        data_dir: Root directory of BraTS dataset
        output_dir: Directory to save visualizations
        n_samples: Number of samples to visualize
        patch_size: Patch size
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Strategies to compare
    strategies = ["basic", "standard", "aggressive"]
    strategy_functions = {
        "basic": get_basic_transforms,
        "standard": get_standard_transforms,
        "aggressive": get_aggressive_transforms,
    }

    # Create dataset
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

        # Create figure with subplots for each strategy
        fig, axes = plt.subplots(
            len(strategies) + 1, 4, figsize=(16, 4 * (len(strategies) + 1))
        )

        # Show original
        for modality_idx in range(4):
            axes[0, modality_idx].imshow(
                original_image[modality_idx, :, :, original_image.shape[3] // 2],
                cmap="gray",
            )
            axes[0, modality_idx].set_title(f"Original - Modality {modality_idx + 1}")
            axes[0, modality_idx].axis("off")

        # Show augmented versions
        for row_idx, strategy in enumerate(strategies):
            transform_fn = strategy_functions[strategy]
            transform = transform_fn(p=0.5)

            # Apply augmentation
            aug_image, aug_label = transform(original_image.clone(), original_label.clone())

            # Show each modality
            for modality_idx in range(4):
                axes[row_idx + 1, modality_idx].imshow(
                    aug_image[modality_idx, :, :, aug_image.shape[3] // 2],
                    cmap="gray",
                )
                axes[row_idx + 1, modality_idx].set_title(
                    f"{strategy.capitalize()} - Modality {modality_idx + 1}"
                )
                axes[row_idx + 1, modality_idx].axis("off")

        plt.tight_layout()
        save_path = output_path / f"sample_{sample_idx}_comparison.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"✓ Saved visualization to {save_path}")


def save_comparison_report(results: dict, output_path: str) -> None:
    """
    Save comparison results as a Markdown report.

    Args:
        results: Comparison results dictionary
        output_path: Path to save the report
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("# Augmentation Comparison Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Summary table
        f.write("## Summary\n\n")
        f.write("| Strategy | Avg Time (s) | Total Time (s) | Tumor Voxels |\n")
        f.write("|----------|--------------|----------------|--------------|\n")

        for strategy, stats in results.items():
            f.write(
                f"| {strategy.capitalize()} | "
                f"{stats['avg_augmentation_time']:.3f} | "
                f"{stats['total_time']:.2f} | "
                f"{stats['tumor_voxels_mean']:.1f} |\n"
            )

        # Detailed results
        f.write("\n## Detailed Results\n\n")

        for strategy, stats in results.items():
            f.write(f"### {strategy.capitalize()}\n\n")
            f.write(f"- Average augmentation time: {stats['avg_augmentation_time']:.3f}s\n")
            f.write(f"- Std deviation: {stats['std_augmentation_time']:.3f}s\n")
            f.write(f"- Total time ({stats['samples_tested']} samples): {stats['total_time']:.2f}s\n")
            f.write(f"- Average tumor voxels: {stats['tumor_voxels_mean']:.1f}\n")
            f.write(f"- Tumor voxels std: {stats['tumor_voxels_std']:.1f}\n\n")

        # Recommendations
        f.write("## Recommendations\n\n")
        fastest_strategy = min(results.items(), key=lambda x: x[1]["avg_augmentation_time"])
        f.write(f"- **Fastest**: {fastest_strategy[0].capitalize()}\n")
        f.write(f"  - Time: {fastest_strategy[1]['avg_augmentation_time']:.3f}s per sample\n")
        f.write("  - Use for: Mac development, quick prototyping\n\n")

        f.write("- **Best Performance**: Aggressive\n")
        f.write("  - Based on BraTS-SSA 2025 winning solution\n")
        f.write("  - Use for: Final training, production models\n\n")

        f.write("- **Balanced**: Standard\n")
        f.write("  - Good compromise between speed and performance\n")
        f.write("  - Use for: Mid-stage experiments\n")

    print(f"\n✓ Saved report to {output_file}")


def main():
    """Command-line interface for augmentation comparison."""
    parser = argparse.ArgumentParser(
        description="Compare different augmentation strategies"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/BraTS2023",
        help="Root directory of BraTS dataset",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        nargs="+",
        default=["basic", "standard", "aggressive"],
        choices=["basic", "standard", "aggressive"],
        help="Strategies to compare",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10,
        help="Number of samples to test on",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=64,
        help="Patch size for testing (smaller = faster)",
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

    print("="*60)
    print("Augmentation Comparison Experiment")
    print("="*60)
    print(f"Data directory: {args.data_dir}")
    print(f"Strategies: {args.strategies}")
    print(f"Samples: {args.n_samples}")
    print(f"Patch size: {args.patch_size}")
    print("="*60)

    # Run comparison
    results = compare_augmentation_strategies(
        data_dir=args.data_dir,
        strategies=args.strategies,
        n_samples=args.n_samples,
        patch_size=args.patch_size,
    )

    # Save report
    report_path = Path(args.output_dir) / "augmentation_comparison_report.md"
    save_comparison_report(results, report_path)

    # Generate visualization if requested
    if args.visualize:
        print("\nGenerating visualizations...")
        viz_dir = Path(args.output_dir) / "visualizations"
        visualize_augmentation_comparison(
            data_dir=args.data_dir,
            output_dir=str(viz_dir),
            n_samples=3,
            patch_size=args.patch_size,
        )

    print("\n✓ Comparison complete!")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
