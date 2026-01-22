#!/usr/bin/env python3
"""
Exp0: MONAI SegResNet Baseline Training Script

工业界标准baseline，使用MONAI库的SegResNet作为参考模型。
预期参数量: ~2-3M
预期Dice: 0.80-0.85

Usage:
    # 快速验证 (Mac)
    python scripts/exp0_monai_baseline.py --data_subset 0.01 --max_epochs 5 --batch_size 1

    # 中等规模 (Linux GPU)
    python scripts/exp0_monai_baseline.py --data_subset 0.1 --max_epochs 50 --batch_size 2

    # 完整训练 (云服务器)
    python scripts/exp0_monai_baseline.py --data_subset 1.0 --max_epochs 300 --batch_size 2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytorch_lightning as L
import torch
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.models.baseline_monai import MonaiSegResNet
from src.training.trainer import UNet3DLightningModule


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Exp0: MONAI SegResNet Baseline Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 数据参数
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/BraTS2023",
        help="BraTS数据集根目录",
    )
    parser.add_argument(
        "--data_subset",
        type=float,
        default=0.01,
        help="数据集子集比例 (0.01=1%%, 0.1=10%%, 1.0=100%%)",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=128,
        help="3D patch大小",
    )

    # 训练参数
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=5,
        help="最大训练轮数",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批次大小",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="初始学习率",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="数据加载线程数 (Mac建议0)",
    )

    # 模型参数
    parser.add_argument(
        "--init_filters",
        type=int,
        default=16,
        help="SegResNet初始滤波器数",
    )

    # 输出参数
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="exp0_monai_baseline",
        help="实验名称",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments",
        help="输出目录",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )

    return parser.parse_args()


def main() -> None:
    """主训练函数"""
    args = parse_args()

    # ==================== 配置 ====================
    L.seed_everything(args.seed)
    torch.manual_seed(args.seed)

    # 创建输出目录
    exp_dir = Path(args.output_dir) / args.experiment_name
    checkpoint_dir = exp_dir / "checkpoints"
    log_dir = exp_dir / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Exp0: MONAI SegResNet Baseline")
    print("=" * 70)
    print(f"\n📊 实验配置:")
    print(f"  数据子集: {args.data_subset * 100:.0f}%")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  学习率: {args.learning_rate}")
    print(f"  Patch大小: {args.patch_size}")
    print(f"  初始滤波器: {args.init_filters}")
    print(f"\n📁 输出目录: {exp_dir}")

    # ==================== 创建模型 ====================
    print(f"\n🔧 创建 MONAI SegResNet 模型...")
    # 输出4个通道: 0=背景, 1=WT, 2=TC, 3=ET
    model = MonaiSegResNet(
        in_channels=4,
        out_channels=4,
        init_filters=args.init_filters,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {num_params:,} ({num_params / 1e6:.2f}M)")

    # ==================== 创建数据加载器 ====================
    print(f"\n📦 加载数据集...")
    train_dataset = BraTS2023Dataset(
        root_dir=args.data_root,
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=args.patch_size,
    )

    # 应用数据子集
    if args.data_subset < 1.0:
        subset_size = int(len(train_dataset) * args.data_subset)
        import torch.utils.data as data

        train_dataset, _ = data.random_split(
            train_dataset,
            [subset_size, len(train_dataset) - subset_size],
            generator=torch.Generator().manual_seed(args.seed),
        )
        print(f"  使用子集: {subset_size}/{len(train_dataset)} 样本")
    else:
        print(f"  完整数据集: {len(train_dataset)} 样本")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,  # GPU加速
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=2,
        drop_last=True,
    )

    # 创建验证集 (使用训练集的20%作为验证集)
    val_size = min(int(len(train_dataset) * 0.2), 50)
    import torch.utils.data as data

    _, val_dataset = data.random_split(
        train_dataset,
        [len(train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=2,
    )
    print(f"  验证集: {len(val_dataset)} 样本")

    # ==================== 创建Lightning模块 ====================
    print(f"\n⚡ 创建 Lightning 训练器...")
    lightning_module = UNet3DLightningModule(
        model=model,
        learning_rate=args.learning_rate,
        optimizer="AdamW",
        weight_decay=1e-5,
        dice_weight=1.0,
        ce_weight=0.5,
        checkpoint_dir=str(checkpoint_dir),
        scheduler_patience=10,
    )

    # ==================== 设置训练器 ====================
    # 自动检测设备
    accelerator = "gpu" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    devices = 1

    print(f"\n🚀 开始训练:")
    print(f"  设备: {accelerator.upper()}")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  早停策略: val_dice_mean, patience=20")
    print()

    # 早停回调
    early_stop = EarlyStopping(
        monitor="val_dice_mean",
        patience=20,
        mode="max",
        verbose=True,
        min_delta=0.001,  # 改进小于0.001不计入
    )

    # 模型检查点回调
    checkpoint_callback = ModelCheckpoint(
        monitor="val_dice_mean",
        dirpath=str(checkpoint_dir),
        filename="best_{epoch:03d}_{val_dice_mean:.4f}",
        save_top_k=3,
        mode="max",
        save_last=True,
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision="bf16-mixed" if accelerator == "gpu" else ("16-mixed" if accelerator == "mps" else 32),
        log_every_n_steps=10,
        val_check_interval=1.0,  # 每个epoch验证一次
        default_root_dir=str(exp_dir),
        logger=L.loggers.TensorBoardLogger(save_dir=str(log_dir), name=""),
        enable_progress_bar=True,
        enable_model_summary=True,
        callbacks=[early_stop, checkpoint_callback],
    )

    # ==================== 训练 ====================
    trainer.fit(lightning_module, train_loader, val_loader)

    # ==================== 训练完成 ====================
    print("\n" + "=" * 70)
    print("✅ 训练完成!")
    print("=" * 70)

    # 获取最佳指标
    best_dice_mean = trainer.callback_metrics.get("val_dice_mean", torch.tensor(0.0))
    if isinstance(best_dice_mean, torch.Tensor):
        best_dice_mean = best_dice_mean.item()
    print(f"\n📊 最佳验证 Dice Mean: {best_dice_mean:.4f}")
    print(f"📁 模型保存在: {checkpoint_dir}")
    print(f"📁 日志保存在: {log_dir}")
    print(f"\n查看TensorBoard:")
    print(f"  tensorboard --logdir {log_dir}")


if __name__ == "__main__":
    main()
