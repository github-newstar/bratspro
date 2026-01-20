#!/usr/bin/env python3
"""
Exp2 冒烟测试: BiMamba Baseline (LMambaNet Stage2)

快速验证脚本 - 用于测试代码是否能正常运行
配置: 1%%数据, 5 epochs, batch_size=1
预计时间: ~5分钟 (Mac MPS)

Usage:
    python scripts/smoke_test/exp2_smoke.py
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as L
import wandb

from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_train_transforms
from src.models.lmambanet_stage2 import LMambaNet_Stage2
from src.training.trainer import UNet3DLightningModule


def main():
    print("=" * 60)
    print("🔥 Exp2 冒烟测试: BiMamba (LMambaNet Stage2)")
    print("=" * 60)

    # 固定配置（冒烟测试专用）
    DATA_SUBSET = 0.01
    MAX_EPOCHS = 5
    BATCH_SIZE = 1
    PATCH_SIZE = 128
    INIT_FEATURES = 32
    LEARNING_RATE = 1e-4
    SEED = 42
    USE_EFFICIENT_MAMBA = True  # 冒烟测试使用高效版本

    print(f"\n📋 冒烟测试配置:")
    print(f"  数据子集: {DATA_SUBSET * 100:.0f}%")
    print(f"  最大轮数: {MAX_EPOCHS}")
    print(f"  批次大小: {BATCH_SIZE}")
    print(f"  高效Mamba: 开启")
    print(f"  预计时间: ~5分钟 (Mac MPS)")

    # 初始化wandb
    wandb_init = False
    try:
        wandb.init(
            project="braT-s-segmentation",
            entity=None,  # 使用默认entity
            name="smoke_exp2_bimamba",
            config={
                "experiment": "exp2_smoke",
                "model": "LMambaNet Stage2 (BiMamba)",
                "data_subset": DATA_SUBSET,
                "max_epochs": MAX_EPOCHS,
                "batch_size": BATCH_SIZE,
                "patch_size": PATCH_SIZE,
                "init_features": INIT_FEATURES,
                "learning_rate": LEARNING_RATE,
                "use_efficient_mamba": USE_EFFICIENT_MAMBA,
                "seed": SEED,
            },
            tags=["smoke_test", "mamba", "bimamba", "lmamba"],
            mode="online",  # 在线模式，可设置为"offline"禁用网络
        )
        wandb_init = True
        print(f"  📊 WandB: 已启用 (项目: braT-s-segmentation)")
    except Exception as e:
        print(f"  ⚠️  WandB初始化失败: {e}")
        print(f"  📊 WandB: 使用离线模式")

    # 设置随机种子
    L.seed_everything(SEED)
    torch.manual_seed(SEED)

    # 创建模型
    print(f"\n🔧 创建模型...")
    model = LMambaNet_Stage2(
        in_channels=4,
        out_channels=3,
        init_features=INIT_FEATURES,
        use_efficient_mamba=USE_EFFICIENT_MAMBA,
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型: LMambaNet Stage2")
    print(f"  架构: DIDC Encoder/Decoder + Mamba Bottleneck")
    print(f"  参数量: {num_params:,} ({num_params / 1e6:.2f}M)")

    # 测试前向传播
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(device)
    x = torch.randn(1, 4, PATCH_SIZE, PATCH_SIZE, PATCH_SIZE).to(device)
    with torch.no_grad():
        out = model(x)
    print(f"  前向传播: ✅ {x.shape} → {out.shape}")

    # 加载数据
    print(f"\n📦 加载数据集...")
    train_dataset = BraTS2023Dataset(
        root_dir="data/BraTS2023",
        split="train",
        transform=get_train_transforms(p=0.5),
        patch_size=PATCH_SIZE,
    )

    # 应用子集
    subset_size = int(len(train_dataset) * DATA_SUBSET)
    import torch.utils.data as data
    train_dataset, _ = data.random_split(
        train_dataset,
        [subset_size, len(train_dataset) - subset_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    print(f"  训练集: {len(train_dataset)} 样本")

    # 创建验证集
    val_size = min(len(train_dataset) // 5, 10)
    _, val_dataset = data.random_split(
        train_dataset,
        [len(train_dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    print(f"  验证集: {len(val_dataset)} 样本")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # 创建训练器
    print(f"\n⚡ 创建训练器...")
    exp_dir = Path("experiments/smoke_test/exp2")
    checkpoint_dir = exp_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    lightning_module = UNet3DLightningModule(
        model=model,
        learning_rate=LEARNING_RATE,
        optimizer="AdamW",
        checkpoint_dir=str(checkpoint_dir),
        scheduler_patience=15,
    )

    # 设置PyTorch Lightning训练器
    accelerator = "gpu" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    # 创建logger列表
    loggers = []
    if wandb_init:
        loggers.append(L.loggers.WandbLogger(experiment=wandb.run))

    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator=accelerator,
        devices=1,
        precision="16-mixed" if accelerator in ["gpu", "mps"] else 32,
        log_every_n_steps=1,  # 更频繁地记录，冒烟测试数据少
        val_check_interval=len(train_loader),
        default_root_dir=str(exp_dir),
        logger=loggers if loggers else None,  # 使用wandb logger
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=False,
        gradient_clip_val=1.0,  # Mamba模型需要梯度裁剪
    )

    # 开始训练
    print(f"\n🚀 开始冒烟测试训练...")
    print(f"  设备: {accelerator.upper()}")
    if wandb_init:
        print(f"  📊 WandB监控: https://wandb.ai/{wandb.run.entity}/{wandb.run.project}/runs/{wandb.run.id}")
    print()

    try:
        trainer.fit(lightning_module, train_loader, val_loader)

        # 训练完成
        print("\n" + "=" * 60)
        print("✅ 冒烟测试通过!")
        print("=" * 60)

        # 获取最终指标
        final_metrics = trainer.callback_metrics
        dice_mean = final_metrics.get("val_dice_mean", torch.tensor(0.0))
        if isinstance(dice_mean, torch.Tensor):
            dice_mean = dice_mean.item()

        dice_wt = final_metrics.get("val_dice_wt", torch.tensor(0.0))
        if isinstance(dice_wt, torch.Tensor):
            dice_wt = dice_wt.item()

        dice_tc = final_metrics.get("val_dice_tc", torch.tensor(0.0))
        if isinstance(dice_tc, torch.Tensor):
            dice_tc = dice_tc.item()

        dice_et = final_metrics.get("val_dice_et", torch.tensor(0.0))
        if isinstance(dice_et, torch.Tensor):
            dice_et = dice_et.item()

        print(f"\n📊 最终指标:")
        print(f"  Val Dice Mean: {dice_mean:.4f}")
        print(f"  Val Dice WT:   {dice_wt:.4f}")
        print(f"  Val Dice TC:   {dice_tc:.4f}")
        print(f"  Val Dice ET:   {dice_et:.4f}")
        print(f"  注意: 冒烟测试数据量少，Dice低是正常的")
        print(f"\n💡 如果能运行到这里，说明流程配置正确！")

        # 记录最终结果到wandb
        if wandb_init:
            wandb.summary["final_dice_mean"] = dice_mean
            wandb.summary["final_dice_wt"] = dice_wt
            wandb.summary["final_dice_tc"] = dice_tc
            wandb.summary["final_dice_et"] = dice_et
            wandb.finish()

        return 0

    except Exception as e:
        print("\n" + "=" * 60)
        print("❌ 冒烟测试失败!")
        print("=" * 60)
        print(f"\n错误信息: {e}")
        import traceback
        traceback.print_exc()

        if wandb_init:
            wandb.finish(exit_code=1)

        return 1


if __name__ == "__main__":
    exit(main())
