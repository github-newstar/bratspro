"""Quick training test on BraTS2023 dataset with configurable data size."""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.metrics.dice import DiceMetrics
from src.models.unet3d import UNet3D
from src.training.losses import combined_loss


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train 3D U-Net on BraTS2023")
    parser.add_argument(
        "--num-samples", "-n",
        type=int,
        default=None,
        help="Number of samples to use for training (default: all)"
    )
    parser.add_argument(
        "--num-batches", "-b",
        type=int,
        default=None,
        help="Number of batches to train (default: all)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size (default: 2)"
    )
    parser.add_argument(
        "--init-features",
        type=int,
        default=32,
        help="Initial features for U-Net (default: 32)"
    )
    parser.add_argument(
        "--skip-val",
        action="store_true",
        help="Skip validation"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/BraTS2023",
        help="Path to BraTS dataset (default: data/BraTS2023)"
    )
    return parser.parse_args()


def train_one_epoch(args):
    """Train for 1 epoch on BraTS2023 dataset."""

    print("=" * 70)
    print("BraTS2023 Training Test")
    print("=" * 70)

    # Show configuration
    print(f"\n⚙️  Configuration:")
    print(f"   Data root: {args.data_root}")
    if args.num_samples:
        print(f"   Max samples: {args.num_samples}")
    if args.num_batches:
        print(f"   Max batches: {args.num_batches}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Init features: {args.init_features}")
    print(f"   Skip validation: {args.skip_val}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    # Create model
    print("\n🔧 Creating model...")
    model = UNet3D(
        in_channels=4,
        out_channels=3,
        init_features=args.init_features,
    )
    model = model.to(device)

    num_params = model.get_num_params()
    model_size_mb = model.get_model_size_mb()
    print(f"   Parameters: {num_params:,}")
    print(f"   Model size: {model_size_mb:.2f} MB")

    # Create datasets
    print("\n📦 Loading datasets...")

    # Load full dataset first
    full_train_dataset = BraTS2023Dataset(
        root_dir=args.data_root,
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=128,
    )

    full_val_dataset = BraTS2023Dataset(
        root_dir=args.data_root,
        split="val",
        transform=None,
        patch_size=128,
    )

    print(f"   Full dataset: {len(full_train_dataset)} samples")

    # Limit samples if specified
    if args.num_samples:
        train_dataset = Subset(full_train_dataset, range(min(args.num_samples, len(full_train_dataset))))
        val_dataset = Subset(full_val_dataset, range(min(args.num_samples, len(full_val_dataset))))
    else:
        train_dataset = full_train_dataset
        val_dataset = full_val_dataset

    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(val_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")

    # Limit batches if specified
    max_train_batches = args.num_batches if args.num_batches else len(train_loader)
    max_val_batches = args.num_batches if args.num_batches else len(val_loader)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Metrics
    metrics = DiceMetrics()

    # Training
    print(f"\n🚀 Starting training (max {max_train_batches} batches)...")
    model.train()

    epoch_start = time.time()
    train_loss_sum = 0.0
    train_dice_sum = 0.0

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= max_train_batches:
            break

        iter_start = time.time()

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # Forward pass
        logits = model(images)

        # Compute loss
        loss = combined_loss(logits, labels, dice_weight=1.0, ce_weight=0.5)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        with torch.no_grad():
            batch_metrics = metrics.compute_per_region_dice(logits, labels)

        train_loss_sum += loss.item()
        train_dice_sum += batch_metrics["dice_mean"]

        iter_time = time.time() - iter_start

        # Progress
        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == max_train_batches:
            avg_loss = train_loss_sum / (batch_idx + 1)
            avg_dice = train_dice_sum / (batch_idx + 1)
            elapsed = time.time() - epoch_start
            eta = elapsed / (batch_idx + 1) * (max_train_batches - batch_idx - 1)

            print(f"   Batch [{batch_idx+1:4d}/{max_train_batches}] "
                  f"Loss: {loss.item():.4f} | Dice: {batch_metrics['dice_mean']:.4f} | "
                  f"Avg: {avg_loss:.4f} / {avg_dice:.4f} | "
                  f"{iter_time:.2f}s/batch | ETA: {eta:.0f}s")

    actual_batches = batch_idx + 1
    epoch_time = time.time() - epoch_start
    train_loss = train_loss_sum / actual_batches
    train_dice = train_dice_sum / actual_batches

    # Validation
    if not args.skip_val:
        print(f"\n📊 Running validation (max {max_val_batches} batches)...")
        model.eval()

        val_loss_sum = 0.0
        val_dice_sum = {"wt": 0.0, "tc": 0.0, "et": 0.0, "mean": 0.0}
        actual_val_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= max_val_batches:
                    break

                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                logits = model(images)
                loss = combined_loss(logits, labels, dice_weight=1.0, ce_weight=0.5)

                batch_metrics = metrics.compute_per_region_dice(logits, labels)

                val_loss_sum += loss.item()
                val_dice_sum["wt"] += batch_metrics["dice_wt"]
                val_dice_sum["tc"] += batch_metrics["dice_tc"]
                val_dice_sum["et"] += batch_metrics["dice_et"]
                val_dice_sum["mean"] += batch_metrics["dice_mean"]
                actual_val_batches += 1

        val_loss = val_loss_sum / actual_val_batches
        val_dice_wt = val_dice_sum["wt"] / actual_val_batches
        val_dice_tc = val_dice_sum["tc"] / actual_val_batches
        val_dice_et = val_dice_sum["et"] / actual_val_batches
        val_dice_mean = val_dice_sum["mean"] / actual_val_batches
    else:
        val_loss = val_dice_wt = val_dice_tc = val_dice_et = val_dice_mean = None

    # Summary
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"\n📈 Training Results:")
    print(f"   Actual batches: {actual_batches}")
    print(f"   Epoch Time: {epoch_time:.1f}s ({epoch_time/60:.1f}min)")
    print(f"   Time per batch: {epoch_time/actual_batches:.2f}s")
    print(f"\n   Train Loss: {train_loss:.4f}")
    print(f"   Train Dice: {train_dice:.4f}")

    if val_loss is not None:
        print(f"\n   Val Loss:   {val_loss:.4f}")
        print(f"   Val Dice WT:  {val_dice_wt:.4f}")
        print(f"   Val Dice TC:  {val_dice_tc:.4f}")
        print(f"   Val Dice ET:  {val_dice_et:.4f}")
        print(f"   Val Dice Mean: {val_dice_mean:.4f}")

    # Memory info
    if device.type == "cuda":
        print(f"\n💾 GPU Memory:")
        print(f"   Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"   Cached:    {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    elif device.type == "mps":
        print(f"\n💾 MPS (Apple Silicon): Active")

    # Save checkpoint
    checkpoint_dir = Path("experiments/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_n{args.num_samples if args.num_samples else 'all'}"
    suffix += f"_b{actual_batches}"
    checkpoint_path = checkpoint_dir / f"braTS_test{suffix}.ckpt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "train_loss": train_loss,
        "train_dice": train_dice,
        "val_loss": val_loss,
        "val_dice_wt": val_dice_wt,
        "val_dice_tc": val_dice_tc,
        "val_dice_et": val_dice_et,
        "val_dice_mean": val_dice_mean,
        "config": vars(args),
    }, checkpoint_path)

    print(f"\n💾 Checkpoint saved: {checkpoint_path}")

    return {
        "train_loss": train_loss,
        "train_dice": train_dice,
        "val_loss": val_loss,
        "val_dice_wt": val_dice_wt,
        "val_dice_tc": val_dice_tc,
        "val_dice_et": val_dice_et,
        "val_dice_mean": val_dice_mean,
        "epoch_time": epoch_time,
    }


if __name__ == "__main__":
    args = parse_args()
    results = train_one_epoch(args)
