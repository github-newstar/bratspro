#!/usr/bin/env python3
"""
统一实验对比框架

支持通过配置快速创建不同模块组合的模型，并进行对比实验。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys
import time
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.modular_unet3d import (
    ModularUNet3D,
    create_stage1_model,
    create_stage2_model,
    create_stage3_model,
    create_drbd_model,
)


@dataclass
class ExperimentConfig:
    """实验配置"""
    name: str
    model_config: Dict[str, Any]
    description: str = ""


@dataclass
class ExperimentResult:
    """实验结果"""
    name: str
    params: int
    train_losses: List[float]
    train_times: List[float]
    total_time: float
    config_description: str


def count_params(model):
    """统计参数量"""
    return sum(p.numel() for p in model.parameters())


def format_params(params):
    """格式化参数量"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


def create_dummy_data(num_samples=50, img_size=(4, 32, 32, 32)):
    """创建虚拟数据"""
    images = torch.randn(num_samples, *img_size)
    labels = torch.randint(0, 3, (num_samples, *img_size[1:])).long()
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, name):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    start_time = time.time()

    pbar = tqdm(dataloader, desc=f"{name} Epoch {epoch+1}", leave=False)
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        # CrossEntropyLoss期望的输入是logits (B, C, D, H, W)，目标是Long类型 (B, D, H, W)
        # outputs已经是logits，不需要argmax
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    elapsed = time.time() - start_time
    return avg_loss, elapsed


def run_experiment(
    config: ExperimentConfig,
    train_loader,
    num_epochs: int,
    device,
) -> ExperimentResult:
    """运行单个实验"""
    print(f"\n{'=' * 80}")
    print(f"实验: {config.name}")
    print(f"{'=' * 80}")
    print(f"描述: {config.description}")

    # 创建模型
    model = ModularUNet3D(
        in_channels=4,
        out_channels=3,
        init_features=16,
        **config.model_config
    ).to(device)

    params = count_params(model)
    print(f"参数量: {format_params(params)}")
    print(f"配置: {model.get_config_description()}")

    # 优化器和损失
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 训练
    train_losses = []
    train_times = []

    for epoch in range(num_epochs):
        loss, elapsed = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, config.name
        )
        train_losses.append(loss)
        train_times.append(elapsed)
        print(f"  Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f} - Time: {elapsed:.2f}s")

    total_time = sum(train_times)

    return ExperimentResult(
        name=config.name,
        params=params,
        train_losses=train_losses,
        train_times=train_times,
        total_time=total_time,
        config_description=model.get_config_description(),
    )


def print_comparison_table(results: List[ExperimentResult]):
    """打印对比表格"""
    print(f"\n{'=' * 100}")
    print("实验结果对比")
    print(f"{'=' * 100}")

    # 表头
    print(f"\n{'实验':<25} {'参数量':<12} {'最终Loss':<12} {'总时间(s)':<12} {'配置'}")
    print("-" * 100)

    # 找出最佳Loss
    best_loss = min(r.train_losses[-1] for r in results)

    for result in results:
        params_str = format_params(result.params)
        loss_str = f"{result.train_losses[-1]:.4f}"
        time_str = f"{result.total_time:.1f}"

        # 标记最佳结果
        marker = " ✅" if result.train_losses[-1] == best_loss else ""

        print(f"{result.name:<25} {params_str:<12} {loss_str:<12} {time_str:<12} {result.config_description}{marker}")


def print_training_curves(results: List[ExperimentResult]):
    """打印训练曲线"""
    print(f"\n{'=' * 100}")
    print("训练曲线")
    print(f"{'=' * 100}")

    num_epochs = len(results[0].train_losses)

    print(f"\n{'Epoch':<8}", end="")
    for result in results:
        print(f"{result.name:<20}", end="")
    print()
    print("-" * 100)

    for epoch in range(num_epochs):
        print(f"{epoch+1:<8}", end="")
        for result in results:
            print(f"{result.train_losses[epoch]:.4f}{'':<15}", end="")
        print()


def save_results(results: List[ExperimentResult], output_file: Path):
    """保存结果"""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # 转换为可序列化格式
    results_data = []
    for result in results:
        results_data.append({
            'name': result.name,
            'params': result.params,
            'train_losses': result.train_losses,
            'train_times': result.train_times,
            'total_time': result.total_time,
            'config_description': result.config_description,
        })

    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2)

    print(f"\n结果已保存到: {output_file}")


def main():
    """主函数"""
    print("=" * 100)
    print("模块化3D U-Net 并行实验对比")
    print("=" * 100)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n设备: {device}")

    # 训练配置
    num_epochs = 2

    # 创建数据
    print(f"\n创建虚拟数据...")
    train_loader = create_dummy_data(num_samples=50)

    # 定义实验配置
    experiments = [
        ExperimentConfig(
            name="Stage1-Baseline",
            model_config={
                'encoder_config': {'type': 'didc'},
                'bottleneck_config': {'type': 'standard'},
                'skip_config': {'type': 'direct'},
                'decoder_config': {'type': 'didc'},
            },
            description="DIDC编码器/解码器 + 标准卷积瓶颈层"
        ),
        ExperimentConfig(
            name="Stage2-BiMamba",
            model_config={
                'encoder_config': {'type': 'didc'},
                'bottleneck_config': {'type': 'bidirectional_mamba', 'd_state': 16},
                'skip_config': {'type': 'direct'},
                'decoder_config': {'type': 'didc'},
            },
            description="DIDC + BidirectionalMamba瓶颈层"
        ),
        ExperimentConfig(
            name="Stage3-TriOriented-AGFM",
            model_config={
                'encoder_config': {'type': 'didc'},
                'bottleneck_config': {'type': 'tri_oriented_mamba', 'd_state': 16},
                'skip_config': {'type': 'agfm'},
                'decoder_config': {'type': 'didc'},
            },
            description="DIDC + TriOrientedMamba + AGFM跳跃连接"
        ),
        ExperimentConfig(
            name="DRBD-3Dir",
            model_config={
                'encoder_config': {'type': 'didc'},
                'bottleneck_config': {'type': 'drbd_mamba', 'num_directions': 3, 'd_state': 16},
                'skip_config': {'type': 'direct'},
                'decoder_config': {'type': 'didc'},
            },
            description="DIDC + DRBDMamba (3方向)"
        ),
        ExperimentConfig(
            name="DRBD-6Dir",
            model_config={
                'encoder_config': {'type': 'didc'},
                'bottleneck_config': {'type': 'drbd_mamba', 'num_directions': 6, 'd_state': 16},
                'skip_config': {'type': 'direct'},
                'decoder_config': {'type': 'didc'},
            },
            description="DIDC + DRBDMamba (6方向)"
        ),
        ExperimentConfig(
            name="Standard-Conv",
            model_config={
                'encoder_config': {'type': 'standard'},
                'bottleneck_config': {'type': 'standard'},
                'skip_config': {'type': 'direct'},
                'decoder_config': {'type': 'standard'},
            },
            description="标准3D U-Net (baseline)"
        ),
    ]

    print(f"\n共 {len(experiments)} 个实验配置")

    # 运行实验
    results = []
    for exp_config in experiments:
        result = run_experiment(exp_config, train_loader, num_epochs, device)
        results.append(result)

    # 打印结果
    print_comparison_table(results)
    print_training_curves(results)

    # 保存结果
    output_file = Path("experiments/results/modular_comparison.json")
    save_results(results, output_file)

    # 总结
    print(f"\n{'=' * 100}")
    print("总结")
    print(f"{'=' * 100}")

    best_result = min(results, key=lambda r: r.train_losses[-1])
    print(f"\n最佳模型: {best_result.name}")
    print(f"  参数量: {format_params(best_result.params)}")
    print(f"  最终Loss: {best_result.train_losses[-1]:.4f}")
    print(f"  配置: {best_result.config_description}")

    print(f"\n✅ 所有实验完成!")
    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
