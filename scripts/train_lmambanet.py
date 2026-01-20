"""Quick test training for L-MambaNet (lightweight model)."""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.metrics.dice import DiceMetrics
from src.models.lmamba_net import LMambaNet_Stage1
from src.training.losses import combined_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train L-MambaNet Stage 1")
    parser.add_argument("--num-samples", "-n", type=int, default=10, help="Number of samples (default: 10)")
    parser.add_argument("--num-batches", "-b", type=int, default=None, help="Number of batches")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (default: 1 for low memory)")
    parser.add_argument("--patch-size", type=int, default=64, help="Patch size (default: 64 for low memory)")
    parser.add_argument("--init-features", type=int, default=16, help="Initial features (default: 16 for low memory)")
    parser.add_argument("--skip-val", action="store_true", help="Skip validation")
    return parser.parse_args()


def train_l_mambanet(args):
    """Train L-MambaNet for quick testing."""

    print("=" * 70)
    print("L-MambaNet Stage 1 - DIDC轻量化模型测试训练")
    print("=" * 70)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    # 创建轻量化模型
    print("\n🔧 创建轻量化模型...")
    print(f"   Patch size: {args.patch_size}")
    print(f"   Init features: {args.init_features}")
    print(f"   Batch size: {args.batch_size}")

    model = LMambaNet_Stage1(
        in_channels=4,
        out_channels=3,
        init_features=args.init_features,
    ).to(device)

    num_params = model.get_num_params()
    model_size = model.get_model_size_mb()
    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   模型大小: {model_size:.2f} MB")
    print(f"   轻量化目标: {'✅ <3.5M' if num_params < 3.5e6 else '❌ >3.5M'}")

    # 数据集
    print(f"\n📦 加载数据集...")
    full_dataset = BraTS2023Dataset(
        root_dir="data/BraTS2023",
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=args.patch_size,  # 使用参数
    )

    # 限制样本数
    from torch.utils.data import Subset
    if args.num_samples:
        dataset = Subset(full_dataset, range(min(args.num_samples, len(full_dataset))))
    else:
        dataset = full_dataset

    print(f"   使用样本: {len(dataset)}")

    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    max_batches = args.num_batches if args.num_batches else len(train_loader)
    print(f"   训练批次数: {max_batches}")

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = DiceMetrics()

    # 训练
    print(f"\n🚀 开始训练...")
    model.train()

    epoch_start = time.time()
    train_loss_sum = 0.0
    train_dice_sum = 0.0

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= max_batches:
            break

        iter_start = time.time()
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # 前向传播
        logits = model(images)
        loss = combined_loss(logits, labels, dice_weight=1.0, ce_weight=0.5)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 指标
        with torch.no_grad():
            batch_metrics = metrics.compute_per_region_dice(logits, labels)

        train_loss_sum += loss.item()
        train_dice_sum += batch_metrics["dice_mean"]

        # 进度
        if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == max_batches:
            avg_loss = train_loss_sum / (batch_idx + 1)
            avg_dice = train_dice_sum / (batch_idx + 1)
            elapsed = time.time() - epoch_start
            eta = elapsed / (batch_idx + 1) * (max_batches - batch_idx - 1)
            iter_time = time.time() - iter_start

            print(f"   [{batch_idx+1:3d}/{max_batches}] "
                  f"Loss: {loss.item():.4f} | Dice: {batch_metrics['dice_mean']:.4f} | "
                  f"Avg: {avg_loss:.4f}/{avg_dice:.4f} | "
                  f"{iter_time:.1f}s/batch | ETA: {eta:.0f}s")

    epoch_time = time.time() - epoch_start
    actual_batches = batch_idx + 1
    train_loss = train_loss_sum / actual_batches
    train_dice = train_dice_sum / actual_batches

    # 保存
    checkpoint_dir = Path("experiments/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"lmambanet_s1_n{len(dataset)}.ckpt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "train_loss": train_loss,
        "train_dice": train_dice,
        "num_params": num_params,
    }, checkpoint_path)

    print("\n" + "=" * 70)
    print("✅ 训练完成!")
    print("=" * 70)
    print(f"\n📊 结果:")
    print(f"   实际批次数: {actual_batches}")
    print(f"   训练时间: {epoch_time:.1f}s")
    print(f"   每批时间: {epoch_time/actual_batches:.2f}s")
    print(f"   Train Loss: {train_loss:.4f}")
    print(f"   Train Dice: {train_dice:.4f}")
    print(f"\n💾 Checkpoint: {checkpoint_path}")

    return {
        "train_loss": train_loss,
        "train_dice": train_dice,
        "num_params": num_params,
    }


if __name__ == "__main__":
    args = parse_args()
    results = train_l_mambanet(args)
