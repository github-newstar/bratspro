#!/usr/bin/env python3
"""统计所有模型的参数量"""

import torch
from pathlib import Path

# 添加项目路径
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.unet3d import UNet3D
from src.models.lmamba_net import LMambaNet_Stage1
from src.models.lmambanet_stage2 import LMambaNet_Stage2
from src.models.lmambanet_stage3 import LMambaNet_Stage3
from src.models.baseline_monai import MonaiSegResNet


def count_params(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_params(params):
    """格式化参数量显示"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


def test_models():
    """测试所有模型的参数量"""

    # 统一输入配置 (BraTS 3D分割)
    in_channels = 4   # T1, T1ce, T2, FLAIR
    out_channels = 3  # ET, TC, WT

    print("=" * 70)
    print("模型参数量统计")
    print("=" * 70)
    print(f"输入: {in_channels} 通道 (BraTS 4个模态)")
    print(f"输出: {out_channels} 通道 (ET, TC, WT)")
    print("=" * 70)

    results = []

    # 1. UNet3D Baseline
    print("\n[1/5] UNet3D Baseline...")
    try:
        model = UNet3D(in_channels=4, out_channels=3, init_features=32)
        total, trainable = count_params(model)
        results.append(("UNet3D Baseline", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 2. MONAI SegResNet
    print("\n[2/5] MONAI SegResNet...")
    try:
        model = MonaiSegResNet(in_channels=4, out_channels=3, init_filters=16)
        total, trainable = count_params(model)
        results.append(("MONAI SegResNet", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 3. Stage1: DIDC-UNet
    print("\n[3/5] Stage1: DIDC-UNet...")
    try:
        model = LMambaNet_Stage1(in_channels=4, out_channels=3)
        total, trainable = count_params(model)
        results.append(("Stage1 (DIDC only)", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 4. Stage2: DIDC + BiMamba
    print("\n[4/5] Stage2: DIDC + BidirectionalMamba...")
    try:
        model = LMambaNet_Stage2(in_channels=4, out_channels=3)
        total, trainable = count_params(model)
        results.append(("Stage2 (+BiMamba)", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 5. Stage3: TriOrientedMamba + AGFM (无AGFM)
    print("\n[5/6] Stage3: TriOrientedMamba (no AGFM)...")
    try:
        model = LMambaNet_Stage3(in_channels=4, out_channels=3, use_agfm=False)
        total, trainable = count_params(model)
        results.append(("Stage3 (TriOriented, no AGFM)", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 6. Stage3: TriOrientedMamba + AGFM (启用AGFM)
    print("\n[6/6] Stage3: TriOrientedMamba + AGFM...")
    try:
        model = LMambaNet_Stage3(in_channels=4, out_channels=3, use_agfm=True)
        total, trainable = count_params(model)
        results.append(("Stage3 (TriOriented + AGFM)", total, trainable))
        print(f"  ✓ {format_params(total)} 参数")
    except Exception as e:
        print(f"  ✗ 错误: {e}")

    # 打印结果表格
    print("\n" + "=" * 70)
    print("结果汇总")
    print("=" * 70)
    print(f"{'模型':<30} {'总参数量':<15} {'可训练参数':<15} {'减少比例'}")
    print("-" * 70)

    baseline_params = results[0][1] if results else 0

    for name, total, trainable in results:
        reduction = ""
        if baseline_params > 0 and total != baseline_params:
            pct = (total - baseline_params) / baseline_params * 100
            if pct < 0:
                reduction = f"↓{abs(pct):.1f}%"
            else:
                reduction = f"↑{pct:.1f}%"
        elif total == baseline_params:
            reduction = "baseline"

        print(f"{name:<30} {format_params(total):<15} {format_params(trainable):<15} {reduction}")

    print("=" * 70)

    # 保存结果到文件
    output_file = Path("experiments/results/model_params_summary.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("模型参数量统计\n")
        f.write("=" * 70 + "\n")
        f.write(f"输入: {in_channels} 通道 (BraTS 4个模态)\n")
        f.write(f"输出: {out_channels} 通道 (ET, TC, WT)\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"{'模型':<30} {'总参数量':<15} {'可训练参数':<15}\n")
        f.write("-" * 70 + "\n")

        for name, total, trainable in results:
            f.write(f"{name:<30} {format_params(total):<15} {format_params(trainable):<15}\n")

    print(f"\n结果已保存到: {output_file}")


if __name__ == "__main__":
    test_models()
