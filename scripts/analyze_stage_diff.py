#!/usr/bin/env python3
"""分析Stage2和Stage3参数量差异的原因"""

import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.lmambanet_stage2 import LMambaNet_Stage2
from src.models.lmambanet_stage3 import LMambaNet_Stage3
from src.models.umamba_bottleneck import UMambaBottleneck, EfficientUMambaBottleneck


def count_params(module):
    """统计模块参数量"""
    return sum(p.numel() for p in module.parameters())


def format_params(params):
    """格式化参数量显示"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


def analyze_model_structure(model, model_name):
    """分析模型结构"""
    print(f"\n{'=' * 70}")
    print(f"{model_name} 架构分析")
    print(f"{'=' * 70}")

    # 分析各层参数
    components = {}

    # Encoder
    enc1_params = count_params(model.enc1)
    enc2_params = count_params(model.enc2)
    enc3_params = count_params(model.enc3)
    enc4_params = count_params(model.enc4)

    # Bottleneck
    bottleneck_params = count_params(model.bottleneck)

    # AGFM (如果存在)
    agfm_params = 0
    if hasattr(model, 'agfm4'):
        agfm_params = (
            count_params(model.agfm4) +
            count_params(model.agfm3) +
            count_params(model.agfm2) +
            count_params(model.agfm1)
        )

    # Decoder
    dec4_params = count_params(model.dec4)
    dec3_params = count_params(model.dec3)
    dec2_params = count_params(model.dec2)
    dec1_params = count_params(model.dec1)

    # Final
    final_params = count_params(model.final)

    total = enc1_params + enc2_params + enc3_params + enc4_params + bottleneck_params + agfm_params + dec4_params + dec3_params + dec2_params + dec1_params + final_params

    print(f"\nEncoder:")
    print(f"  enc1: {format_params(enc1_params)}")
    print(f"  enc2: {format_params(enc2_params)}")
    print(f"  enc3: {format_params(enc3_params)}")
    print(f"  enc4: {format_params(enc4_params)}")
    print(f"  Encoder总计: {format_params(enc1_params + enc2_params + enc3_params + enc4_params)}")

    print(f"\nBottleneck: {format_params(bottleneck_params)}")

    if agfm_params > 0:
        print(f"\nAGFM: {format_params(agfm_params)}")

    print(f"\nDecoder:")
    print(f"  dec4: {format_params(dec4_params)}")
    print(f"  dec3: {format_params(dec3_params)}")
    print(f"  dec2: {format_params(dec2_params)}")
    print(f"  dec1: {format_params(dec1_params)}")
    print(f"  Decoder总计: {format_params(dec4_params + dec3_params + dec2_params + dec1_params)}")

    print(f"\nFinal: {format_params(final_params)}")
    print(f"\n总计: {format_params(total)}")

    return {
        'encoder': enc1_params + enc2_params + enc3_params + enc4_params,
        'bottleneck': bottleneck_params,
        'agfm': agfm_params,
        'decoder': dec4_params + dec3_params + dec2_params + dec1_params,
        'final': final_params,
        'total': total
    }


def main():
    print("=" * 70)
    print("Stage2 vs Stage3 参数量差异分析")
    print("=" * 70)

    # 创建模型
    stage2 = LMambaNet_Stage2(in_channels=4, out_channels=3, use_efficient_mamba=True)
    stage3 = LMambaNet_Stage3(in_channels=4, out_channels=3, use_agfm=True)

    # 分析Stage2
    stage2_stats = analyze_model_structure(stage2, "Stage2")

    # 分析Stage3
    stage3_stats = analyze_model_structure(stage3, "Stage3")

    # 对比分析
    print(f"\n{'=' * 70}")
    print("对比分析")
    print(f"{'=' * 70}")

    print(f"\n{'组件':<20} {'Stage2':<15} {'Stage3':<15} {'差异'}")
    print("-" * 70)

    components = ['encoder', 'bottleneck', 'agfm', 'decoder', 'final', 'total']

    for comp in components:
        s2 = stage2_stats[comp]
        s3 = stage3_stats[comp]

        diff = s3 - s2
        diff_pct = (diff / s2 * 100) if s2 > 0 else 0

        if diff < 0:
            diff_str = f"↓{abs(diff_pct):.1f}% ({format_params(abs(diff))})"
        else:
            diff_str = f"↑{diff_pct:.1f}% ({format_params(diff)})"

        print(f"{comp.capitalize():<20} {format_params(s2):<15} {format_params(s3):<15} {diff_str}")

    # 深入分析瓶颈层差异
    print(f"\n{'=' * 70}")
    print("瓶颈层深度分析")
    print(f"{'=' * 70}")

    print("\nStage2瓶颈层 (EfficientUMambaBottleneck):")
    stage2_bn = stage2.bottleneck
    print(f"  in_proj:   {format_params(count_params(stage2_bn.in_proj))}")
    print(f"  mamba:     {format_params(count_params(stage2_bn.mamba))}")
    print(f"  out_proj:  {format_params(count_params(stage2_bn.out_proj))}")
    print(f"  总计:      {format_params(count_params(stage2_bn))}")
    print(f"  输出通道数: {stage2_bn.out_proj[0].out_channels}")

    print("\nStage3瓶颈层 (DIDCModule + TriOrientedMamba):")
    stage3_bn = stage3.bottleneck
    print(f"  DIDC:      {format_params(count_params(stage3_bn[0]))}")
    print(f"  TriOrientedMamba: {format_params(count_params(stage3_bn[1]))}")
    print(f"  总计:      {format_params(count_params(stage3_bn))}")

    # 关键差异
    print(f"\n{'=' * 70}")
    print("🎯 关键差异")
    print(f"{'=' * 70}")

    # Stage2解码器第一层输入通道数
    dec4_in_channels_stage2 = stage2.dec4.upconv.in_channels
    print(f"\nStage2 Decoder第一层输入通道: {dec4_in_channels_stage2}")

    # Stage3解码器第一层输入通道数
    dec4_in_channels_stage3 = stage3.dec4.upconv.in_channels
    print(f"Stage3 Decoder第一层输入通道: {dec4_in_channels_stage3}")

    print(f"\n差异: {dec4_in_channels_stage2 - dec4_in_channels_stage3} 通道")
    print(f"这导致Stage2的解码器参数量远大于Stage3!")

    print(f"\n{'=' * 70}")
    print("💡 结论")
    print(f"{'=' * 70}")
    print("""
Stage2使用UMambaBottleneck:
  - 输出通道: init_features * 16 = 512
  - 解码器第一层需要处理 512 + 256 = 768 通道
  - 参数量大

Stage3使用简化的TriOrientedMamba:
  - 输出通道: init_features * 8 = 256
  - 解码器第一层需要处理 256 + 256 = 512 通道
  - 参数量小

关键差异: Stage2的瓶颈层输出通道数是Stage3的2倍!
    """)


if __name__ == "__main__":
    main()
