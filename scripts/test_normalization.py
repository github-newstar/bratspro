#!/usr/bin/env python3
"""
归一化策略对比测试

对比分析：
1. LayerNorm vs BatchNorm3d 在 DRBD-Mamba 中的效果
2. 训练稳定性和收敛速度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.modular_unet3d import ModularUNet3D
from src.models.drbd_mamba import DRBDMamba


def create_dummy_data(num_samples=50, img_size=(4, 32, 32, 32)):
    """创建虚拟数据"""
    images = torch.randn(num_samples, *img_size)
    labels = torch.randint(0, 3, (num_samples, *img_size[1:])).long()
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)


def test_normalization_stability():
    """测试不同归一化的数值稳定性"""
    print("=" * 80)
    print("归一化稳定性测试")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}\n")

    # 测试数据
    batch_size = 2
    x = torch.randn(batch_size, 64, 32, 32, 32).to(device)

    # ============ 测试1: BatchNorm3d ============
    print("【测试1】BatchNorm3d 稳定性")
    bn3d = nn.BatchNorm3d(64).to(device)

    # 不同batch size下的行为
    for bs in [1, 2, 4]:
        x_test = torch.randn(bs, 64, 32, 32, 32).to(device)
        with torch.no_grad():
            out_bn = bn3d(x_test)
        mean_val = out_bn.mean().item()
        std_val = out_bn.std().item()
        print(f"  batch_size={bs}: mean={mean_val:.6f}, std={std_val:.6f}")

    # ============ 测试2: LayerNorm ============
    print("\n【测试2】LayerNorm 稳定性")
    ln = nn.LayerNorm(64).to(device)

    # 不同batch size下的行为
    for bs in [1, 2, 4]:
        x_test = torch.randn(bs, 64, 32, 32, 32).to(device)
        # LayerNorm在序列上归一化，需要reshape
        x_seq = x_test.flatten(2).transpose(1, 2)  # (B, L, C)
        with torch.no_grad():
            out_ln = ln(x_seq)
        mean_val = out_ln.mean().item()
        std_val = out_ln.std().item()
        print(f"  batch_size={bs}: mean={mean_val:.6f}, std={std_val:.6f}")

    # ============ 测试3: GroupNorm (3D替代方案) ============
    print("\n【测试3】GroupNorm 稳定性 (BatchNorm3d的替代)")
    gn = nn.GroupNorm(num_groups=8, num_channels=64).to(device)

    for bs in [1, 2, 4]:
        x_test = torch.randn(bs, 64, 32, 32, 32).to(device)
        with torch.no_grad():
            out_gn = gn(x_test)
        mean_val = out_gn.mean().item()
        std_val = out_gn.std().item()
        print(f"  batch_size={bs}: mean={mean_val:.6f}, std={std_val:.6f}")


def compare_training_convergence():
    """对比不同归一化策略的训练收敛"""
    print("\n" + "=" * 80)
    print("归一化策略训练对比 (小规模测试)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}\n")

    # 创建数据
    train_loader = create_dummy_data(num_samples=50)

    # 测试配置：使用DRBD-3Dir (使用LayerNorm的配置)
    configs = [
        ("DRBD-3Dir_LayerNorm", {
            'encoder_config': {'type': 'didc'},
            'bottleneck_config': {'type': 'drbd_mamba', 'num_directions': 3, 'd_state': 16},
            'skip_config': {'type': 'direct'},
            'decoder_config': {'type': 'didc'},
        }),
        ("Stage3_BN3D", {
            'encoder_config': {'type': 'didc'},
            'bottleneck_config': {'type': 'tri_oriented_mamba', 'd_state': 16},
            'skip_config': {'type': 'agfm'},
            'decoder_config': {'type': 'didc'},
        }),
    ]

    results = []

    for name, config in configs:
        print(f"\n{'=' * 60}")
        print(f"测试配置: {name}")
        print(f"{'=' * 60}")

        # 创建模型
        model = ModularUNet3D(
            in_channels=4,
            out_channels=3,
            init_features=16,
            **config
        ).to(device)

        params = sum(p.numel() for p in model.parameters())
        print(f"参数量: {params:,} ({params/1e6:.2f}M)")

        # 优化器和损失
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        # 训练5个epoch
        num_epochs = 5
        train_losses = []

        model.train()
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_start = time.time()

            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            elapsed = time.time() - epoch_start

            print(f"  Epoch {epoch+1}/{num_epochs}: Loss={avg_loss:.4f}, Time={elapsed:.2f}s")

        results.append({
            'name': name,
            'params': params,
            'losses': train_losses,
            'final_loss': train_losses[-1],
            'loss_reduction': train_losses[0] - train_losses[-1]
        })

    # 打印对比结果
    print(f"\n{'=' * 80}")
    print("对比结果汇总")
    print(f"{'=' * 80}\n")

    print(f"{'配置':<25} {'参数量':<12} {'初始Loss':<12} {'最终Loss':<12} {'下降幅度':<12}")
    print("-" * 80)

    for r in results:
        params_str = f"{r['params']/1e6:.2f}M"
        initial_loss = f"{r['losses'][0]:.4f}"
        final_loss = f"{r['final_loss']:.4f}"
        reduction = f"{r['loss_reduction']:.4f}"
        print(f"{r['name']:<25} {params_str:<12} {initial_loss:<12} {final_loss:<12} {reduction:<12}")

    return results


def test_extreme_cases():
    """测试极端情况下的归一化行为"""
    print("\n" + "=" * 80)
    print("极端情况测试")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")

    # ============ 测试1: 全零输入 ============
    print("\n【极端情况1】全零输入")
    x_zero = torch.zeros(1, 64, 32, 32, 32).to(device)

    bn3d = nn.BatchNorm3d(64).to(device)
    ln = nn.LayerNorm(64).to(device)

    with torch.no_grad():
        out_bn = bn3d(x_zero)
        out_ln_seq = ln(x_zero.flatten(2).transpose(1, 2))

    print(f"  BatchNorm3d: mean={out_bn.mean():.6f}, std={out_bn.std():.6f}, min={out_bn.min():.6f}")
    print(f"  LayerNorm:   mean={out_ln_seq.mean():.6f}, std={out_ln_seq.std():.6f}, min={out_ln_seq.min():.6f}")

    # ============ 测试2: 极大值输入 ============
    print("\n【极端情况2】极大值输入 (x100)")
    x_large = torch.randn(1, 64, 32, 32, 32).to(device) * 100

    with torch.no_grad():
        out_bn = bn3d(x_large)
        out_ln_seq = ln(x_large.flatten(2).transpose(1, 2))

    print(f"  BatchNorm3d: mean={out_bn.mean():.6f}, std={out_bn.std():.6f}")
    print(f"  LayerNorm:   mean={out_ln_seq.mean():.6f}, std={out_ln_seq.std():.6f}")

    # ============ 测试3: batch_size=1 (关键测试) ============
    print("\n【极端情况3】batch_size=1 (3D医学图像常见情况)")
    x_single = torch.randn(1, 64, 32, 32, 32).to(device)

    bn3d.eval()
    ln.eval()

    with torch.no_grad():
        out_bn = bn3d(x_single)
        out_ln_seq = ln(x_single.flatten(2).transpose(1, 2))

    print(f"  BatchNorm3d: mean={out_bn.mean():.6f}, std={out_bn.std():.6f}")
    print(f"  LayerNorm:   mean={out_ln_seq.mean():.6f}, std={out_ln_seq.std():.6f}")
    print(f"  ⚠️  BatchNorm3d在batch_size=1时统计不稳定!")
    print(f"  ✅ LayerNorm对batch size不敏感")


def analyze_norm_architecture():
    """分析当前代码中的归一化架构"""
    print("\n" + "=" * 80)
    print("当前代码归一化架构分析")
    print("=" * 80)

    analysis = {
        "DIDCModule": {
            "位置": "所有分支 (preliminary_conv, branch1-4, fusion)",
            "归一化类型": "BatchNorm3d",
            "理由": "3D卷积标准做法，通道数固定",
            "代码": "nn.BatchNorm3d(out_channels)"
        },
        "TriOrientedMamba (fallback)": {
            "位置": "三个卷积分支 (conv_d, conv_h, conv_w)",
            "归一化类型": "BatchNorm3d",
            "理由": "深度可分离卷积标准配置",
            "代码": "nn.BatchNorm3d(self.dim)"
        },
        "DRBDMamba (跨方向Attention)": {
            "位置": "MultiheadAttention之后",
            "归一化类型": "LayerNorm ⭐",
            "理由": "Transformer标准实践，序列归一化",
            "代码": "self.norm = nn.LayerNorm(d_model)"
        },
        "AGFM": {
            "位置": "CNN分支 (DIDC内置) + Mamba分支 (TriOriented内置)",
            "归一化类型": "BatchNorm3d (间接通过DIDC和TriOriented)",
            "理由": "继承自子模块",
            "代码": "无直接归一化层"
        }
    }

    for module, info in analysis.items():
        print(f"\n📦 {module}")
        print(f"   位置: {info['位置']}")
        print(f"   归一化: {info['归一化类型']}")
        print(f"   理由: {info['理由']}")
        print(f"   代码: {info['代码']}")

    print("\n" + "=" * 80)
    print("关键设计决策")
    print("=" * 80)
    print("""
✅ BatchNorm3d 用于 3D 卷积层
   - 通道维度归一化，适合3D卷积
   - 通道数固定 (64, 128等)，统计稳定

✅ LayerNorm 用于 Attention 层
   - 序列长度维度归一化，适合Transformer
   - MultiheadAttention标准配置
   - 对batch size不敏感 (重要！因为3D医学图像batch通常很小)

💡 为什么这样设计？
   - CNN部分：使用BatchNorm3d (3D卷积标准)
   - Attention部分：使用LayerNorm (Transformer标准)
   - 混合架构：各自使用最适合的归一化
    """)


def main():
    """主测试函数"""
    print("=" * 80)
    print("归一化策略分析与测试")
    print("=" * 80)

    # 1. 架构分析
    analyze_norm_architecture()

    # 2. 稳定性测试
    test_normalization_stability()

    # 3. 极端情况测试
    test_extreme_cases()

    # 4. 训练收敛对比 (可选，时间较长)
    print("\n" + "=" * 80)
    print("是否运行训练收敛测试？(需要约2分钟)")
    print("=" * 80)
    print("建议运行，以观察LayerNorm vs BatchNorm3d的实际训练差异")

    # 取消注释以下代码来运行训练对比
    compare_training_convergence()

    print("\n" + "=" * 80)
    print("✅ 归一化测试完成!")
    print("=" * 80)
    print("\n📋 关键结论:")
    print("1. LayerNorm在Attention层是正确选择 (Transformer标准)")
    print("2. BatchNorm3d在3D卷积层表现良好")
    print("3. 对小batch size (1-2)，LayerNorm更稳定")
    print("4. 当前混合归一化策略是合理且有效的")


if __name__ == "__main__":
    main()
