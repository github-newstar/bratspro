"""Evaluation script for 3D brain tumor segmentation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset
from src.metrics.dice import DiceMetrics
from src.models.unet3d import UNet3D


def evaluate(
    checkpoint_path: str = "experiments/checkpoints/best_model.pth",
    config_path: str = "experiments/configs/mvp.yaml",
) -> None:
    """
    Evaluate model on validation set.

    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to configuration file
    """
    # TODO: Load config from file
    config = {
        "data": {
            "root_dir": "data/BraTS2023",
            "batch_size": 2,
            "num_workers": 0,
            "patch_size": 128,
        },
        "model": {
            "in_channels": 4,
            "out_channels": 3,
            "init_features": 32,
        },
    }

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    model = UNet3D(
        in_channels=config["model"]["in_channels"],
        out_channels=config["model"]["out_channels"],
        init_features=config["model"]["init_features"],
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    print(f"Model loaded from {checkpoint_path}")

    # Create data loader
    dataset = BraTS2023Dataset(
        root_dir=config["data"]["root_dir"],
        split="val",
        patch_size=config["data"]["patch_size"],
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["data"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
    )

    # Metrics
    metrics = DiceMetrics()

    # Evaluate
    all_metrics = {
        "dice_wt": [],
        "dice_tc": [],
        "dice_et": [],
        "dice_mean": [],
    }

    print(f"Evaluating on {len(dataset)} samples...")

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Forward pass
            logits = model(images)

            # Compute metrics
            batch_metrics = metrics.compute_per_region_dice(logits, labels)

            all_metrics["dice_wt"].append(batch_metrics["dice_wt"])
            all_metrics["dice_tc"].append(batch_metrics["dice_tc"])
            all_metrics["dice_et"].append(batch_metrics["dice_et"])
            all_metrics["dice_mean"].append(batch_metrics["dice_mean"])

    # Compute average metrics
    results = {
        "dice_wt": sum(all_metrics["dice_wt"]) / len(all_metrics["dice_wt"]),
        "dice_tc": sum(all_metrics["dice_tc"]) / len(all_metrics["dice_tc"]),
        "dice_et": sum(all_metrics["dice_et"]) / len(all_metrics["dice_et"]),
        "dice_mean": sum(all_metrics["dice_mean"]) / len(all_metrics["dice_mean"]),
    }

    print("\n=== Evaluation Results ===")
    print(f"Dice WT:  {results['dice_wt']:.4f}")
    print(f"Dice TC:  {results['dice_tc']:.4f}")
    print(f"Dice ET:  {results['dice_et']:.4f}")
    print(f"Dice Mean: {results['dice_mean']:.4f}")

    # Save results
    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    results_file = results_dir / "evaluation_results.txt"
    with open(results_file, "w") as f:
        f.write("Evaluation Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Dice WT:  {results['dice_wt']:.4f}\n")
        f.write(f"Dice TC:  {results['dice_tc']:.4f}\n")
        f.write(f"Dice ET:  {results['dice_et']:.4f}\n")
        f.write(f"Dice Mean: {results['dice_mean']:.4f}\n")

    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    evaluate()
