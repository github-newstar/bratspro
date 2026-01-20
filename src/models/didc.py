"""
DIDC (Dilated Inception Depthwise Convolution) Module

轻量化3D卷积模块，结合:
- LIU-Net的多核Inception思想 (3x3x3, 5x5x5)
- 空洞卷积的多尺度感受野 (dilation=1, 2)
- 3D深度可分离卷积 (3D-DSC) 轻量化

参考:
- LIU-Net: 多核并行Inception模块
- LightSegMamba: DASPP空洞卷积
- BTIS-Net: 3D深度可分离卷积
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv3d(nn.Module):
    """
    3D深度可分离卷积 (3D-DSC)

    将标准卷积分解为:
    1. Depthwise卷积: 每个输入通道独立卷积
    2. Pointwise卷积: 1x1x1卷积融合通道

    参数量对比:
    - 标准卷积: k² × C_in × C_out
    - 3D-DSC: k² × C_in + C_in × C_out

    对于k=3, C_in=C_out=64:
    - 标准: 9 × 64 × 64 = 36,864
    - 3D-DSC: 9 × 64 + 64 × 64 = 4,672 (节省87.3%!)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bias: bool = False,
    ):
        super().__init__()

        # Depthwise卷积: 每个输入通道独立处理
        self.depthwise = nn.Conv3d(
            in_channels,
            in_channels,  # 输出通道数=输入通道数
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,  # 关键: groups=in_channels实现depthwise
            bias=False,
        )

        # Pointwise卷积: 1x1x1卷积融合通道
        self.pointwise = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=bias,
        )

        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class DIDCModule(nn.Module):
    """
    空洞Inception深度可分离卷积模块

    架构:
    Input (C_in)
        ↓
    1x1x1 Conv (降维到 C_in/2)
        ↓
    ┌────┴────┬────────┬────────┬────────┐
    │         │        │        │        │
  1x1x1    3x3x3    3x3x3    5x5x5
  dil=1    dil=1    dil=2    dil=2
  Conv     3D-DSC   3D-DSC   3D-DSC
    │         │        │        │
    └────┬────┴────────┴────────┘
         ↓
    Concatenate
         ↓
    1x1x1 Conv (融合到 C_out)
         ↓
      Output

    感受野: 1x1, 3x3, 5x5, 9x9
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        reduction_ratio: int = 2,  # 中间通道压缩比
    ):
        super().__init__()

        # 降维层
        reduced_channels = in_channels // reduction_ratio
        self.preliminary_conv = nn.Sequential(
            nn.Conv3d(in_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(reduced_channels),
            nn.ReLU(inplace=True),
        )

        # 分支1: 1x1x1 标准卷积 (1x1用深度可分离反而增加参数)
        self.branch1 = nn.Sequential(
            nn.Conv3d(reduced_channels, reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(reduced_channels),
            nn.ReLU(inplace=True),
        )

        # 分支2: 3x3x3, dilation=1 (标准3x3)
        self.branch2 = DepthwiseSeparableConv3d(
            reduced_channels,
            reduced_channels,
            kernel_size=3,
            padding=1,
            dilation=1,
        )

        # 分支3: 3x3x3, dilation=2 (空洞3x3，感受野5x5)
        self.branch3 = DepthwiseSeparableConv3d(
            reduced_channels,
            reduced_channels,
            kernel_size=3,
            padding=2,
            dilation=2,
        )

        # 分支4: 5x5x5, dilation=2 (空洞5x5，感受野9x9)
        self.branch4 = DepthwiseSeparableConv3d(
            reduced_channels,
            reduced_channels,
            kernel_size=5,
            padding=4,
            dilation=2,
        )

        # 融合层
        total_channels = reduced_channels * 4  # 4个分支concat
        self.fusion = nn.Sequential(
            nn.Conv3d(total_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 降维
        x = self.preliminary_conv(x)

        # 多分支处理
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        # 拼接所有分支
        x = torch.cat([branch1, branch2, branch3, branch4], dim=1)

        # 融合
        x = self.fusion(x)

        return x


def count_parameters(module: nn.Module) -> int:
    """统计模块参数量"""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试DIDC模块
    print("Testing DIDC Module...")

    # 测试输入
    x = torch.randn(1, 32, 64, 64, 64)  # (B, C, D, H, W)

    # 标准DoubleConv3D (Baseline)
    class DoubleConv3D(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.conv(x)

    # 对比
    double_conv = DoubleConv3D(32, 64)
    didc = DIDCModule(32, 64)

    double_conv_params = count_parameters(double_conv)
    didc_params = count_parameters(didc)

    print(f"\n📊 参数量对比:")
    print(f"   DoubleConv3D (Baseline): {double_conv_params:,}")
    print(f"   DIDC Module: {didc_params:,}")
    print(f"   减少: {(1 - didc_params/double_conv_params) * 100:.1f}%")

    # 测试前向传播
    print(f"\n🔧 测试前向传播...")
    print(f"   Input shape: {x.shape}")

    out_double = double_conv(x)
    out_didc = didc(x)

    print(f"   DoubleConv3D output: {out_double.shape}")
    print(f"   DIDC output: {out_didc.shape}")

    # 计算FLOPs (粗略估计)
    def estimate_flops(module, input_shape):
        """粗略估计FLOPs"""
        conv_flops = 0
        for m in module.modules():
            if isinstance(m, nn.Conv3d):
                # FLOPs = kernel_size^3 * in_channels * out_channels * output_volume
                kernel_flops = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2]
                output_volume = input_shape[2] * input_shape[3] * input_shape[4]
                conv_flops += kernel_flops * m.in_channels * m.out_channels * output_volume
        return conv_flops

    double_conv_flops = estimate_flops(double_conv, x.shape)
    didc_flops = estimate_flops(didc, x.shape)

    print(f"\n⚡ FLOPs对比 (粗略估计):")
    print(f"   DoubleConv3D: {double_conv_flops:,}")
    print(f"   DIDC: {didc_flops:,}")
    print(f"   减少: {(1 - didc_flops/double_conv_flops) * 100:.1f}%")

    print("\n✅ DIDC Module测试完成!")
