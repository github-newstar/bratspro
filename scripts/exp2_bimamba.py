#!/usr/bin/env python3
"""
Exp2: BiMamba Baseline (LMambaNet Stage2) Training Script

双向Mamba baseline，使用DIDC编码器/解码器 + Mamba瓶颈层。
这是对Mamba状态空间模型在3D医学图像分割中的首次验证。

预期参数量: ~2.9M
预期Dice: 0.82-0.86

架构特点:
- 编码器/解码器: DIDC轻量化模块 (多核Inception + 深度可分离卷积)
- 瓶颈层: U-Mamba (双向Mamba状态空间模型)
- 跳跃连接: 直接拼接

Usage:
    # 快速验证 (Mac)
    python scripts/exp2_bimamba.py --data_subset 0.01 --max_epochs 5 --batch_size 1

    # 中等规模 (Linux GPU)
    python scripts/exp2_bimamba.py --data_subset 0.1 --max_epochs 50 --batch_size 2

    # 完整训练 (云服务器)
    python scripts/exp2_bimamba.py --data_subset 1.0 --max_epochs 300 --batch_size 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as L
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.models.lmambanet_stage2 import LMambaNet_Stage2
from src.training.trainer import UNet3DLightningModule


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Exp2: BiMamba Baseline (LMambaNet Stage2) Training",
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
        "--init_features",
        type=int,
        default=32,
        help="初始特征数",
    )
    parser.add_argument(
        "--use_efficient_mamba",
        action="store_true",
        help="使用高效Mamba版本 (推荐用于Mac/低内存环境)",
    )

    # 输出参数
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="exp2_bimamba",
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
    print("Exp2: BiMamba Baseline (LMambaNet Stage2)")
    print("=" * 70)
    print(f"\n📊 实验配置:")
    print(f"  数据子集: {args.data_subset * 100:.0f}%")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  学习率: {args.learning_rate}")
    print(f"  Patch大小: {args.patch_size}")
    print(f"  初始特征数: {args.init_features}")
    print(f"  高效Mamba: {'是' if args.use_efficient_mamba else '否'}")
    print(f"\n📁 输出目录: {exp_dir}")

    # ==================== 创建模型 ====================
    print(f"\n🔧 创建 LMambaNet Stage2 模型...")
    print(f"  架构: DIDC Encoder/Decoder + Mamba Bottleneck")
    model = LMambaNet_Stage2(
        in_channels=4,
        out_channels=3,
        init_features=args.init_features,
        use_efficient_mamba=args.use_efficient_mamba,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {num_params:,} ({num_params / 1e6:.2f}M)")

    # 测试前向传播
    print(f"\n🧪 测试前向传播...")
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)

    x = torch.randn(1, 4, args.patch_size, args.patch_size, args.patch_size).to(device)
    with torch.no_grad():
        out = model(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    assert out.shape == (1, 3, args.patch_size, args.patch_size, args.patch_size)
    print(f"  ✅ 输出形状正确")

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
        pin_memory=False,  # Mac上禁用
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
        pin_memory=False,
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
        scheduler_patience=15,  # Mamba模型可能需要更多耐心
    )

    # ==================== 设置训练器 ====================
    # 自动检测设备
    accelerator = "gpu" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    devices = 1

    print(f"\n🚀 开始训练:")
    print(f"  设备: {accelerator.upper()}")
    print(f"  预计时间: {args.max_epochs * 0.8:.1f} 分钟 (Mac MPS)")
    print()

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        precision="16-mixed" if accelerator in ["gpu", "mps"] else 32,
        log_every_n_steps=10,
        val_check_interval=len(train_loader) // 2,  # 每半个epoch验证一次
        default_root_dir=str(exp_dir),
        logger=L.loggers.TensorBoardLogger(save_dir=str(log_dir), name=""),
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        gradient_clip_val=1.0,  # Mamba模型可能需要梯度裁剪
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
