#!/usr/bin/env python3
"""
Exp0: MONAI SegResNet Baseline Training Script

工业界标准baseline，使用MONAI库的SegResNet和PersistentDataset。
基于重构后的MONAI transforms管道，遵循MONAI最佳实践。

关键特性:
- MONAI PersistentDataset: 硬盘缓存数据，避免内存溢出
- MONAI字典式Transforms: 标准化的数据处理管道
- sliding_window_inference: 验证时使用滑动窗口推理
- Multi-channel输出 (Sigmoid): WT/TC/ET三通道独立预测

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
import resource
from pathlib import Path

import pytorch_lightning as L
import torch
from monai.data.dataloader import DataLoader
from monai.data.dataset import SmartCacheDataset
from monai.data.utils import pad_list_data_collate
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger

from src.data.dataset import get_brats_file_list
from src.data.monai_transforms import get_train_transforms, get_val_transforms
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
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="每个样本提取的patch数量",
    )
    parser.add_argument(
        "--cache_rate",
        type=float,
        default=0.4,
        help="SmartCacheDataset 缓存比例 (默认0.4，即缓存40%%数据到RAM)",
    )
    parser.add_argument(
        "--replace_rate",
        type=float,
        default=0.2,
        help="SmartCacheDataset 替换比例 (默认0.2，每轮替换20%%缓存)",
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
        "--base_lr",
        type=float,
        default=1e-4,
        help="基础学习率 (对应batch_size=1,实际学习率会根据batch_size自动调整)",
    )
    parser.add_argument(
        "--lr_scaling",
        type=str,
        default="sqrt",
        choices=["linear", "sqrt", "none"],
        help="学习率缩放策略: linear=线性缩放, sqrt=平方根缩放, none=不缩放",
    )
    parser.add_argument(
        "--base_batch_size",
        type=int,
        default=1,
        help="用于学习率缩放的基础批次大小",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4, # SmartCache主要读RAM，IO压力小，可以开大Worker加速
        help="DataLoader 线程数 (默认4)",
    )

    # 模型参数
    parser.add_argument(
        "--init_filters",
        type=int,
        default=16,
        help="SegResNet初始滤波器数",
    )

    # 推理参数
    parser.add_argument(
        "--sw_batch_size",
        type=int,
        default=4,
        help="滑动窗口推理的批次大小",
    )
    parser.add_argument(
        "--sw_overlap",
        type=float,
        default=0.25, # 0.5 -> 0.25: 加速推理，训练监控不需要过高重叠率
        help="滑动窗口重叠比例",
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


def compute_adaptive_lr(base_lr: float, batch_size: int, base_batch_size: int,
                        scaling: str) -> float:
    """
    根据批次大小自适应调整学习率

    Args:
        base_lr: 基础学习率
        batch_size: 当前批次大小
        base_batch_size: 基础批次大小
        scaling: 缩放策略 ('linear', 'sqrt', 'none')

    Returns:
        调整后的学习率
    """
    if scaling == "none" or batch_size == base_batch_size:
        return base_lr

    scale_factor = batch_size / base_batch_size

    if scaling == "linear":
        # 线性缩放: lr = base_lr * (batch_size / base_batch_size)
        # 适用于大规模分布式训练
        adaptive_lr = base_lr * scale_factor
    elif scaling == "sqrt":
        # 平方根缩放: lr = base_lr * sqrt(batch_size / base_batch_size)
        # 更稳定的缩放策略,推荐用于大多数场景
        adaptive_lr = base_lr * (scale_factor ** 0.5)
    else:
        adaptive_lr = base_lr

    return adaptive_lr


def main() -> None:
    """主训练函数"""
    args = parse_args()

    # ==================== 多进程策略优化 ====================
    # 解决 OOM 问题的核心：切换共享策略为 file_system
    # 默认的 file_descriptor 策略在处理大 Tensor 时容易触发系统限制导致 crash
    import torch.multiprocessing
    try:
        torch.multiprocessing.set_sharing_strategy('file_system')
        print("✅ 已启用 file_system 共享策略，防止多进程 OOM")
    except RuntimeError:
        print("⚠️ 无法设置 sharing_strategy (可能系统不支持或已设置)")

    # ==================== 清理僵尸进程 ====================
    # 清理之前训练留下的孤儿worker进程，防止内存泄漏
    import subprocess
    import os
    try:
        # 获取当前进程PID，避免自杀
        current_pid = os.getpid()
        # 查找并清理除了自己之外的训练进程
        result = subprocess.run(
            ["pgrep", "-f", "python scripts/exp0_monai_baseline"],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            old_pids = [int(pid) for pid in result.stdout.strip().split('\n') if pid and int(pid) != current_pid]
            if old_pids:
                for pid in old_pids:
                    subprocess.run(["kill", "-9", str(pid)], capture_output=True)
                print(f"✅ 清理了 {len(old_pids)} 个之前的僵尸训练进程")
    except Exception as e:
        print(f"⚠️  清理进程失败: {e}")

    # ==================== 内存限制 ====================
    # 限制进程最大使用 110GB 内存，防止 worker 被系统杀死
    MAX_MEMORY_GB = 110
    MAX_MEMORY_BYTES = MAX_MEMORY_GB * 1024 * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY_BYTES, MAX_MEMORY_BYTES))
        print(f"⚠️  内存限制已设置: 最大 {MAX_MEMORY_GB} GB")
    except (ValueError, resource.error) as e:
        print(f"⚠️  无法设置内存限制: {e}")
        print("⚠️  继续训练但不限制内存...")

    # ==================== 配置 ====================
    L.seed_everything(args.seed)
    torch.manual_seed(args.seed)

    # 自适应学习率计算
    adaptive_lr = compute_adaptive_lr(
        base_lr=args.base_lr,
        batch_size=args.batch_size,
        base_batch_size=args.base_batch_size,
        scaling=args.lr_scaling,
    )

    # 创建输出目录
    # 创建输出目录
    exp_dir = Path(args.output_dir) / args.experiment_name
    checkpoint_dir = Path("/root/autodl-tmp") / args.experiment_name / "checkpoints"
    log_dir = Path("/root/tf-logs") / args.experiment_name
    cache_dir = Path("/root/autodl-tmp/data_set")
    
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    patch_size = (args.patch_size, args.patch_size, args.patch_size)

    print("=" * 70)
    print("Exp0: MONAI SegResNet Baseline (Refactored)")
    print("=" * 70)
    print("\n📊 实验配置:")
    print(f"  数据子集: {args.data_subset * 100:.0f}%")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  基础学习率: {args.base_lr:.2e}")
    print(f"  学习率缩放: {args.lr_scaling}")
    print(f"  实际学习率: {adaptive_lr:.2e} (自动调整)")
    print(f"  Patch大小: {args.patch_size}")
    print(f"  初始滤波器: {args.init_filters}")
    print(f"  每样本Patch数: {args.num_samples}")
    print(f"\n📁 输出目录: {exp_dir}")

    # ==================== 创建模型 ====================
    print("\n🔧 创建 MONAI SegResNet 模型...")
    # 输出3个通道 (Sigmoid): Channel 0=WT, 1=TC, 2=ET
    model = MonaiSegResNet(
        in_channels=4,
        out_channels=3,
        init_filters=args.init_filters,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  参数量: {num_params:,} ({num_params / 1e6:.2f}M)")

    # ==================== 准备数据 (MONAI CacheDataset) ====================
    print("\n📦 准备数据集 (MONAI CacheDataset)...")

    # 获取训练和验证文件列表
    train_files = get_brats_file_list(
        root_dir=args.data_root,
        split="train",
        train_ratio=0.8,
        seed=args.seed,
    )
    val_files = get_brats_file_list(
        root_dir=args.data_root,
        split="val",
        train_ratio=0.8,
        seed=args.seed,
    )

    # 应用数据子集
    if args.data_subset < 1.0:
        train_subset_size = max(1, int(len(train_files) * args.data_subset))
        val_subset_size = max(1, int(len(val_files) * args.data_subset))
        train_files = train_files[:train_subset_size]
        val_files = val_files[:val_subset_size]
        print(f"  使用子集: 训练{train_subset_size}, 验证{val_subset_size}")
        
    # --- Performance Optimization ---
    # 限制验证集最大数量，防止训练过程中验证时间过长
    # 训练中的验证主要是为了监控有没有过拟合，取前 40 个样本足够代表了
    if len(val_files) > 40:
        print(f"⚠️  优化性能: 验证集从 {len(val_files)} 截断到 40 个样本以加速训练监控")
        val_files = val_files[:40]
    # -------------------------------

    print(f"  训练集: {len(train_files)} 样本")
    print(f"  验证集: {len(val_files)} 样本")

    # 创建MONAI字典式transforms
    train_transforms = get_train_transforms(
        patch_size=patch_size,
        num_samples=args.num_samples,
        use_multi_channel=True,
    )
    val_transforms = get_val_transforms(use_multi_channel=True)

    # 创建SmartCacheDataset (混合RAM缓存)
    # 利用 120GB 内存优势，避免硬盘 I/O 瓶颈
    # cache_rate=0.4: 缓存40%数据 (~500例) 约需 50-80GB RAM
    # replace_rate=0.2: 每轮训练替换 20% 的缓存内容，保证覆盖率
    
    print(f"\n⏳ 准备SmartCacheDataset (RAM缓存模式)...")
    print(f"  Cache Rate: {args.cache_rate} (目标缓存 {int(len(train_files) * args.cache_rate)} 样本)")
    print(f"  Replace Rate: {args.replace_rate}")

    train_ds = SmartCacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_rate=args.cache_rate,
        replace_rate=args.replace_rate,
        num_init_workers=args.num_workers, # 使用多线程初始化缓存(加速启动)
        num_replace_workers=args.num_workers, # 使用多线程替换缓存
    )

    # 验证集通常不需要 SmartCache (除非非常大)，普通 CacheDataset 或 ListDataset 即可
    # 但为了简化，这里也可以用 Dataset (无缓存) 或者 CacheDataset (全缓存)
    # 鉴于验证集已经截断到 40 个，全量缓存毫无压力
    from monai.data.dataset import CacheDataset
    val_ds = CacheDataset(
        data=val_files,
        transform=val_transforms,
        cache_rate=1.0, # 验证集全量缓存
        num_workers=args.num_workers,
    )

    # 创建DataLoader
    # 使用特殊的collate函数处理num_samples > 1的情况
    # 注意: persistent_workers=False 以防止worker被kill
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers, # Restore use of args.num_workers
        pin_memory=True, 
        persistent_workers=False,
        collate_fn=pad_list_data_collate,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,  # Use 2 workers for validation
        pin_memory=True,
        persistent_workers=False,
    )

    print(f"  训练DataLoader: {len(train_loader)} batches")
    print(f"  验证DataLoader: {len(val_loader)} batches")

    # ==================== 创建Lightning模块 ====================
    print("\n⚡ 创建 Lightning 训练器...")
    lightning_module = UNet3DLightningModule(
        model=model,
        learning_rate=adaptive_lr,  # 使用自适应学习率
        optimizer="AdamW",
        weight_decay=1e-5,
        dice_weight=1.0,
        ce_weight=1.0,
        checkpoint_dir=str(checkpoint_dir),
        scheduler_patience=10,
        sigmoid=True,  # 使用Sigmoid/Multi-label模式
        use_sliding_window=True,  # 验证时使用滑动窗口推理
        sw_roi_size=patch_size,
        sw_batch_size=args.sw_batch_size,
        sw_overlap=args.sw_overlap,
    )

    # ==================== 设置训练器 ====================
    # 自动检测设备
    if torch.cuda.device_count() == 0:
        accelerator = "cpu"
    elif torch.backends.mps.is_available():
        accelerator = "mps"
    else:
        accelerator = "gpu"

    print(f"\n🚀 开始训练:")
    print(f"  设备: {accelerator.upper()}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  最大轮数: {args.max_epochs}")
    print(f"  早停策略: train_loss_epoch, patience=30 (避免验证NaN问题)")
    print(f"  滑动窗口: roi={patch_size}, overlap={args.sw_overlap}")
    print()

    # 早停回调 - 使用训练损失避免NaN问题
    # 早停回调 - 监控验证集Dice
    early_stop = EarlyStopping(
        monitor="val_dice_mean",
        patience=30,
        mode="max",
        verbose=True,
        min_delta=0.001,
        check_finite=False, # 防止因为初期 Dice 为 NaN (现已修复为0.0) 而停止
    )

    # 模型检查点回调 - 保存最佳验证集模型
    checkpoint_callback = ModelCheckpoint(
        monitor="val_dice_mean",
        dirpath=str(checkpoint_dir),
        filename="best_{epoch:03d}_{val_dice_mean:.4f}",
        save_top_k=3,
        mode="max",
        save_last=True,
    )

    # 根据设备选择精度
    if accelerator == "gpu":
        precision = "bf16-mixed"
    elif accelerator == "mps":
        precision = "16-mixed"
    else:
        precision = 32

    # 进度条优化：在日志文件中每 50 个 step 才打印一次，或者只在开始/结束打印
    # 这能防止 local.log 产生数万行重复的进度条
    progress_bar = TQDMProgressBar(refresh_rate=50)

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=1,
        precision=precision,
        log_every_n_steps=50, # 减少日志记录频率，防止 TensorBoard 文件过大
        check_val_every_n_epoch=args.check_val_every_n_epoch if hasattr(args, 'check_val_every_n_epoch') else 5,
        default_root_dir=str(exp_dir),
        logger=TensorBoardLogger(save_dir=str(log_dir), name=""),
        enable_progress_bar=True,
        enable_model_summary=True,
        callbacks=[early_stop, checkpoint_callback, progress_bar],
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
