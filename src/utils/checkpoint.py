"""Model checkpointing utilities for saving and loading."""

import os
from pathlib import Path
from typing import Optional

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    metrics: dict,
    checkpoint_dir: str,
    filename: Optional[str] = None,
) -> None:
    """
    Save model checkpoint.

    Args:
        model: PyTorch model to save
        optimizer: Optimizer state to save
        epoch: Current epoch number
        loss: Current loss value
        metrics: Dictionary of metrics
        checkpoint_dir: Directory to save checkpoint
        filename: Optional checkpoint filename (default: auto-generated)
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"checkpoint_epoch_{epoch:03d}_dice_{metrics.get('dice_mean', 0.0):.4f}.pth"

    checkpoint_path = checkpoint_dir / filename

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "metrics": metrics,
    }

    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> dict:
    """
    Load model checkpoint.

    Args:
        model: PyTorch model to load weights into
        checkpoint_path: Path to checkpoint file
        optimizer: Optional optimizer to load state into

    Returns:
        Dictionary with loaded information (epoch, loss, metrics)
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load optimizer state if provided
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print(f"Checkpoint loaded from {checkpoint_path}")

    return {
        "epoch": checkpoint.get("epoch", 0),
        "loss": checkpoint.get("loss", 0.0),
        "metrics": checkpoint.get("metrics", {}),
    }


def save_best_model(
    model: torch.nn.Module,
    metric_value: float,
    metric_name: str,
    save_dir: str,
) -> bool:
    """
    Save model if it achieves the best metric value.

    Args:
        model: PyTorch model to save
        metric_value: Current metric value
        metric_name: Name of the metric (e.g., 'dice_mean')
        save_dir: Directory to save best model

    Returns:
        True if this is the best model, False otherwise
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Track best metric value
    best_file = save_dir / "best_model.txt"
    best_value = None

    if best_file.exists():
        with open(best_file, "r") as f:
            best_value = float(f.read().strip())

    # Check if current model is better
    is_best = best_value is None or metric_value > best_value

    if is_best:
        # Save model
        model_path = save_dir / "best_model.pth"
        torch.save(model.state_dict(), model_path)

        # Update best value
        with open(best_file, "w") as f:
            f.write(f"{metric_value:.6f}")

        print(f"New best model saved with {metric_name}={metric_value:.4f}")

    return is_best
