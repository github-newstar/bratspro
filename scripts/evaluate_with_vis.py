"""Evaluation script with visualization for 3D brain tumor segmentation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset
from src.metrics.dice import DiceMetrics
from src.models.unet3d import UNet3D
from src.utils.visualization import visualize_batch, PredictionVisualizer


def evaluate(
    checkpoint_path: str = "experiments/checkpoints/best_model.pth",
    config_path: str = "experiments/configs/mvp.yaml",
    visualize: bool = True,
    num_vis_samples: int = 4,
    vis_dir: str = "experiments/visualizations",
) -> None:
    """
    Evaluate model on validation set with optional visualization.

    Args:
        checkpoint_path: Path to model checkpoint
        config_path: Path to configuration file
        visualize: Whether to save prediction visualizations
        num_vis_samples: Number of samples to visualize
        vis_dir: Directory to save visualizations
    """
    # TODO: Load config from file
    config = {
        "data": {
            "root_dir": "data/BraTS2023",
            "batch_size": 1,  # Use 1 for visualization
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
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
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
    metrics_calculator = DiceMetrics()

    # Evaluate
    all_metrics = {
        "dice_wt": [],
        "dice_tc": [],
        "dice_et": [],
        "dice_mean": [],
    }

    print(f"Evaluating on {len(dataset)} samples...")

    # Visualization
    vis_dir_path = Path(vis_dir)
    visualizer = None
    if visualize:
        visualizer = PredictionVisualizer(save_dir=vis_dir_path)
        print(f"Saving visualizations to {vis_dir_path}")

    vis_count = 0
    vis_paths = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Forward pass
            logits = model(images)

            # Get predictions (argmax for segmentation)
            preds = torch.argmax(logits, dim=1, keepdim=True)
            # Convert to one-hot like format (3, D, H, W)
            preds_one_hot = torch.zeros(
                logits.shape[0], 3, *logits.shape[2:],
                device=logits.device, dtype=torch.long
            )
            for c in range(3):
                preds_one_hot[:, c] = (preds.squeeze(1) == c).long()

            # Compute metrics
            batch_metrics = metrics_calculator.compute_per_region_dice(logits, labels)

            all_metrics["dice_wt"].append(batch_metrics["dice_wt"])
            all_metrics["dice_tc"].append(batch_metrics["dice_tc"])
            all_metrics["dice_et"].append(batch_metrics["dice_et"])
            all_metrics["dice_mean"].append(batch_metrics["dice_mean"])

            # Visualize first few samples
            if visualize and vis_count < num_vis_samples:
                # Get ground truth in same format
                labels_one_hot = labels  # Already in (B, 3, D, H, W) format

                # Save visualizations
                for i in range(min(images.shape[0], num_vis_samples - vis_count)):
                    paths = visualizer.save_all_regions(
                        image=images[i],
                        label=labels_one_hot[i],
                        pred=preds_one_hot[i],
                        patient_id=f"sample_{vis_count + i}",
                        view="axial",
                    )
                    vis_paths.extend(paths)
                    vis_count += 1

    # Compute average metrics
    results = {
        "dice_wt": sum(all_metrics["dice_wt"]) / len(all_metrics["dice_wt"]),
        "dice_tc": sum(all_metrics["dice_tc"]) / len(all_metrics["dice_tc"]),
        "dice_et": sum(all_metrics["dice_et"]) / len(all_metrics["dice_et"]),
        "dice_mean": sum(all_metrics["dice_mean"]) / len(all_metrics["dice_mean"]),
    }

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Dice WT:  {results['dice_wt']:.4f}")
    print(f"Dice TC:  {results['dice_tc']:.4f}")
    print(f"Dice ET:  {results['dice_et']:.4f}")
    print(f"Dice Mean: {results['dice_mean']:.4f}")
    print("=" * 50)

    # Save results
    results_dir = Path("experiments/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    results_file = results_dir / "evaluation_results.txt"
    with open(results_file, "w") as f:
        f.write("Evaluation Results\n")
        f.write("=" * 50 + "\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Dataset: {config['data']['root_dir']}\n")
        f.write(f"Samples: {len(dataset)}\n")
        f.write("\n")
        f.write(f"Dice WT:  {results['dice_wt']:.4f}\n")
        f.write(f"Dice TC:  {results['dice_tc']:.4f}\n")
        f.write(f"Dice ET:  {results['dice_et']:.4f}\n")
        f.write(f"Dice Mean: {results['dice_mean']:.4f}\n")

    print(f"\nResults saved to {results_file}")

    if visualize:
        print(f"Visualizations saved to {vis_dir_path} ({len(vis_paths)} images)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate model with visualization")
    parser.add_argument("--checkpoint", type=str,
                       default="experiments/checkpoints/best_model.pth",
                       help="Path to checkpoint")
    parser.add_argument("--data_dir", type=str,
                       default="data/BraTS2023",
                       help="Data directory")
    parser.add_argument("--no-vis", action="store_true",
                       help="Disable visualization")
    parser.add_argument("--num_vis", type=int, default=4,
                       help="Number of samples to visualize")
    parser.add_argument("--vis_dir", type=str,
                       default="experiments/visualizations",
                       help="Visualization output directory")

    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        visualize=not args.no_vis,
        num_vis_samples=args.num_vis,
        vis_dir=args.vis_dir,
    )
