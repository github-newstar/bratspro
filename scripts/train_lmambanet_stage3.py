"""
训练脚本: L-MambaNet Stage 3

功能:
- 支持AGFM开关 (--agfm)
- 数据子集训练 (--subset)
- 完整的训练流程

使用示例:
    # 完整训练
    python scripts/train_lmambanet_stage3.py --data_dir data/BraTS2023

    # 小规模测试
    python scripts/train_lmambanet_stage3.py --data_dir data/BraTS2023 --subset 0.01 --epochs 1

    # 不使用AGFM
    python scripts/train_lmambanet_stage3.py --data_dir data/BraTS2023 --no-agfm
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.metrics.dice import DiceMetrics
from src.models.lmambanet_stage3 import LMambaNet_Stage3
from src.training.losses import combined_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train L-MambaNet Stage 3")
    # 数据相关
    parser.add_argument("--data_dir", type=str, default="data/BraTS2023",
                        help="数据目录路径")
    parser.add_argument("--subset", type=float, default=None,
                        help="使用数据子集比例 (0.01表示1%%)")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="使用的样本数量 (与subset互斥)")
    parser.add_argument("--patch_size", type=int, default=64,
                        help="Patch大小 (默认64)")
    # 模型相关
    parser.add_argument("--init_features", type=int, default=32,
                        help="初始特征数 (默认32)")
    parser.add_argument("--d_state", type=int, default=16,
                        help="Mamba状态维度 (默认16)")
    parser.add_argument("--no-agfm", action="store_true",
                        help="不使用AGFM模块")
    # 训练相关
    parser.add_argument("--batch_size", type=int, default=1,
                        help="批大小 (默认1，低内存)")
    parser.add_argument("--epochs", type=int, default=10,
                        help="训练轮数 (默认10)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="学习率 (默认1e-3)")
    parser.add_argument("--dice_weight", type=float, default=1.0,
                        help="Dice损失权重 (默认1.0)")
    parser.add_argument("--ce_weight", type=float, default=0.5,
                        help="CE损失权重 (默认0.5)")
    # 其他
    parser.add_argument("--num_workers", type=int, default=0,
                        help="数据加载线程数")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--output_dir", type=str, default="experiments/stage3",
                        help="输出目录")
    return parser.parse_args()


def train_stage3(args):
    """训练L-MambaNet Stage 3"""

    print("=" * 70)
    print("L-MambaNet Stage 3 - TriOrientedMamba + AGFM")
    print("=" * 70)

    # 设置随机种子
    torch.manual_seed(args.seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    # 创建模型
    print("\n🔧 创建模型...")
    print(f"   初始特征数: {args.init_features}")
    print(f"   Patch大小: {args.patch_size}")
    print(f"   使用AGFM: {not args.no_agfm}")

    model = LMambaNet_Stage3(
        in_channels=4,
        out_channels=3,
        init_features=args.init_features,
        use_agfm=not args.no_agfm,
        d_state=args.d_state,
    ).to(device)

    num_params = model.get_num_params()
    model_size = model.get_model_size_mb()
    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   模型大小: {model_size:.2f} MB")

    # 数据集
    print(f"\n📦 加载数据集...")
    print(f"   数据目录: {args.data_dir}")

    full_dataset = BraTS2023Dataset(
        root_dir=args.data_dir,
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=args.patch_size,
    )

    # 子集处理
    if args.subset is not None:
        num_samples = int(len(full_dataset) * args.subset)
        dataset = Subset(full_dataset, range(num_samples))
        print(f"   使用子集: {args.subset*100:.1f}%% ({num_samples}样本)")
    elif args.num_samples is not None:
        num_samples = min(args.num_samples, len(full_dataset))
        dataset = Subset(full_dataset, range(num_samples))
        print(f"   使用样本数: {num_samples}")
    else:
        dataset = full_dataset
        print(f"   使用完整数据集: {len(full_dataset)}样本")

    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    print(f"   总批次数: {len(train_loader)}")

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    metrics = DiceMetrics()

    # 输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 训练循环
    print(f"\n🚀 开始训练...")
    print(f"   学习率: {args.lr}")
    print(f"   批大小: {args.batch_size}")
    print(f"   训练轮数: {args.epochs}")
    print("=" * 70)

    history = {"train_loss": [], "train_dice": []}
    best_dice = 0.0

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()

        train_loss_sum = 0.0
        train_dice_sum = 0.0

        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # 前向传播
            logits = model(images)
            loss = combined_loss(logits, labels,
                                dice_weight=args.dice_weight,
                                ce_weight=args.ce_weight)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪 (防止AGFM训练不稳定)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # 指标
            with torch.no_grad():
                batch_metrics = metrics.compute_per_region_dice(logits, labels)

            train_loss_sum += loss.item()
            train_dice_sum += batch_metrics["dice_mean"]

        # Epoch统计
        train_loss = train_loss_sum / len(train_loader)
        train_dice = train_dice_sum / len(train_loader)
        epoch_time = time.time() - epoch_start

        history["train_loss"].append(train_loss)
        history["train_dice"].append(train_dice)

        # 保存最佳模型
        if train_dice > best_dice:
            best_dice = train_dice
            checkpoint_path = output_dir / "best_model.ckpt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "train_dice": train_dice,
                "num_params": num_params,
            }, checkpoint_path)

        print(f"\n[Epoch {epoch+1}/{args.epochs}] "
              f"Loss: {train_loss:.4f} | Dice: {train_dice:.4f} | "
              f"Time: {epoch_time:.1f}s | "
              f"Best: {best_dice:.4f}")

    # 保存最终模型
    final_checkpoint_path = output_dir / "final_model.ckpt"
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": history["train_loss"][-1],
        "train_dice": history["train_dice"][-1],
        "num_params": num_params,
        "history": history,
    }, final_checkpoint_path)

    print("\n" + "=" * 70)
    print("✅ 训练完成!")
    print("=" * 70)
    print(f"\n📊 最终结果:")
    print(f"   Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"   Train Dice: {history['train_dice'][-1]:.4f}")
    print(f"   Best Dice: {best_dice:.4f}")
    print(f"\n💾 模型保存至: {output_dir}")

    return {
        "train_loss": history["train_loss"][-1],
        "train_dice": history["train_dice"][-1],
        "best_dice": best_dice,
        "num_params": num_params,
    }


if __name__ == "__main__":
    args = parse_args()
    results = train_stage3(args)
