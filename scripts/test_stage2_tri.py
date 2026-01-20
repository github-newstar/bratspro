#!/usr/bin/env python3
"""测试Stage2使用TriOrientedMamba的参数量"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
from einops import rearrange

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lmambanet_stage2 import LMambaNet_Stage2
from src.models.umamba_bottleneck import UMambaBottleneck, EfficientUMambaBottleneck
from src.models.tri_oriented_mamba import TriOrientedMamba
from src.models.didc import DIDCModule


def count_params(model):
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters())


def format_params(params):
    """格式化参数量显示"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


# 使用TriOrientedMamba的瓶颈层
class TriOrientedMambaBottleneck(nn.Module):
    """使用TriOrientedMamba的瓶颈层"""

    def __init__(self, in_channels: int, out_channels: int, d_state: int = 16):
        super().__init__()

        # 输入投影
        self.in_proj = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Mamba处理 - 使用TriOrientedMamba
        self.mamba = TriOrientedMamba(dim=out_channels, d_state=d_state)

        # 输出投影
        self.out_proj = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W)
        Returns:
            (B, C_out, D, H, W)
        """
        B, C, D, H, W = x.shape

        # 输入投影
        x = self.in_proj(x)
        residual = x

        # 3D -> 2D序列
        x = rearrange(x, "b c d h w -> b (d h w) c")

        # TriOrientedMamba处理
        x = self.mamba(x)

        # 2D序列 -> 3D
        x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # 残差连接
        x = x + residual

        # 输出投影
        x = self.out_proj(x)

        return x


def main():
    print("=" * 70)
    print("Stage2使用不同Mamba模块的参数量对比")
    print("=" * 70)

    results = []

    # 1. 原始Stage2 (使用EfficientUMambaBottleneck)
    print("\n[1/4] 原始Stage2 (EfficientUMambaBottleneck)...")
    try:
        model = LMambaNet_Stage2(in_channels=4, out_channels=3, use_efficient_mamba=True)
        params = count_params(model)
        results.append(("Stage2 + EfficientUMamba", params))
        print(f"  参数量: {format_params(params)}")
    except Exception as e:
        print(f"  错误: {e}")

    # 2. Stage2 使用标准UMambaBottleneck
    print("\n[2/4] Stage2 + UMambaBottleneck (BidirectionalMamba)...")
    try:
        model = LMambaNet_Stage2(in_channels=4, out_channels=3, use_efficient_mamba=False)
        params = count_params(model)
        results.append(("Stage2 + UMamba (BiMamba)", params))
        print(f"  参数量: {format_params(params)}")
    except Exception as e:
        print(f"  错误: {e}")

    # 3. 瓶颈层直接对比
    print("\n[3/4] 瓶颈层参数对比...")

    # 创建测试瓶颈层
    in_ch, out_ch = 256, 512

    # EfficientUMambaBottleneck
    bottleneck_eff = EfficientUMambaBottleneck(in_ch, out_ch, d_state=8)
    params_eff = count_params(bottleneck_eff)
    print(f"  EfficientUMamba:      {format_params(params_eff)}")

    # UMambaBottleneck (BidirectionalMamba)
    bottleneck_bi = UMambaBottleneck(in_ch, out_ch, d_state=16, num_mamba_layers=2)
    params_bi = count_params(bottleneck_bi)
    print(f"  UMamba (BiMamba):     {format_params(params_bi)}")

    # TriOrientedMambaBottleneck
    bottleneck_tri = TriOrientedMambaBottleneck(in_ch, out_ch, d_state=16)
    params_tri = count_params(bottleneck_tri)
    print(f"  TriOrientedMamba:     {format_params(params_tri)}")

    # 4. 估算Stage2使用TriOrientedMamba的参数量
    print("\n[4/4] 估算Stage2 + TriOrientedMamba...")

    # Stage2总参数 = Encoder + Decoder + Bottleneck
    # 从原始Stage2中提取瓶颈层参数
    stage2_eff = LMambaNet_Stage2(in_channels=4, out_channels=3, use_efficient_mamba=True)
    stage2_eff_bottleneck = stage2_eff.bottleneck
    params_bottleneck_eff = count_params(stage2_eff_bottleneck)
    params_stage2_eff = count_params(stage2_eff)
    params_encoder_decoder = params_stage2_eff - params_bottleneck_eff

    print(f"  Stage2 (Efficient) 总参数:     {format_params(params_stage2_eff)}")
    print(f"  └─ 瓶颈层:                     {format_params(params_bottleneck_eff)}")
    print(f"  └─ Encoder+Decoder:            {format_params(params_encoder_decoder)}")

    # 使用TriOrientedMamba瓶颈层的Stage2
    params_stage2_tri = params_encoder_decoder + params_tri
    print(f"\n  Stage2 (TriOriented) 估算参数:  {format_params(params_stage2_tri)}")
    print(f"  └─ 瓶颈层:                     {format_params(params_tri)}")
    print(f"  └─ Encoder+Decoder:            {format_params(params_encoder_decoder)}")

    # 打印对比结果
    print("\n" + "=" * 70)
    print("对比结果")
    print("=" * 70)
    print(f"{'配置':<35} {'参数量':<15} {'差异'}")
    print("-" * 70)

    baseline = params_stage2_eff

    configs = [
        ("Stage2 + EfficientUMamba (baseline)", params_stage2_eff),
        ("Stage2 + UMamba (BiMamba)", params_encoder_decoder + params_bi),
        (f"Stage2 + TriOrientedMamba (估算)", params_stage2_tri),
    ]

    for name, params in configs:
        diff = ""
        if baseline > 0 and params != baseline:
            diff_val = params - baseline
            diff_pct = diff_val / baseline * 100
            if diff_val < 0:
                diff = f"↓{abs(diff_pct):.1f}% ({format_params(abs(diff_val))})"
            else:
                diff = f"↑{diff_pct:.1f}% ({format_params(diff_val)})"
        elif params == baseline:
            diff = "baseline"

        print(f"{name:<35} {format_params(params):<15} {diff}")

    print("=" * 70)

    # 瓶颈层对比
    print("\n瓶颈层详细对比:")
    print("-" * 70)
    print(f"{'瓶颈层类型':<30} {'参数量':<15} {'相对Efficient'}")
    print("-" * 70)

    bottlenecks = [
        ("EfficientUMamba (单向Mamba)", params_eff),
        ("UMamba (双向Mamba x2层)", params_bi),
        ("TriOrientedMamba (三向扫描)", params_tri),
    ]

    for name, params in bottlenecks:
        rel = ""
        if params != params_eff:
            diff_val = params - params_eff
            diff_pct = diff_val / params_eff * 100
            if diff_val < 0:
                rel = f"↓{abs(diff_pct):.1f}%"
            else:
                rel = f"↑{diff_pct:.1f}%"

        print(f"{name:<30} {format_params(params):<15} {rel}")

    print("=" * 70)


if __name__ == "__main__":
    main()
