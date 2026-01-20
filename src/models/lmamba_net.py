"""
L-MambaNet: 轻量化混合架构U-Net

第一阶段: DIDC模块集成的轻量化U-Net

设计思路:
1. 使用DIDC模块替换所有编码器/解码器中的DoubleConv3D
2. 保持U-Net的基本架构（编码器-瓶颈-解码器）
3. 为后续集成Mamba瓶颈层做准备

预期参数量: < 5M (相比baseline的22.6M减少约78%)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.didc import DIDCModule


class LEncoderBlock(nn.Module):
    """
    轻量化编码器块 (使用DIDC模块)

    Performs: DIDC -> MaxPool
    Returns: (pooled_output, skip_connection)
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        # 使用DIDC替换DoubleConv3D
        self.didc = DIDCModule(in_channels, out_channels, reduction_ratio=2)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Returns:
            tuple: (pooled_output, skip_connection)
        """
        skip = self.didc(x)  # 保存skip连接
        x = self.pool(skip)
        return x, skip


class LDecoderBlock(nn.Module):
    """
    轻量化解码器块 (使用DIDC模块)

    Performs: Upsample -> Concat -> DIDC
    """

    def __init__(self, in_channels: int, out_channels: int, skip_channels: int):
        super().__init__()

        # 上采样
        self.up = nn.ConvTranspose3d(
            in_channels,
            in_channels // 2,
            kernel_size=2,
            stride=2,
        )

        # DIDC替换DoubleConv3D
        self.didc = DIDCModule(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # 上采样
        x = self.up(x)

        # 处理尺寸不匹配
        diff_d = skip.shape[2] - x.shape[2]
        diff_h = skip.shape[3] - x.shape[3]
        diff_w = skip.shape[4] - x.shape[4]

        x = F.pad(x, [
            diff_w // 2, diff_w - diff_w // 2,  # Width
            diff_h // 2, diff_h - diff_h // 2,  # Height
            diff_d // 2, diff_d - diff_d // 2,  # Depth
        ])

        # 拼接skip连接
        x = torch.cat([skip, x], dim=1)

        # DIDC处理
        x = self.didc(x)

        return x


class LMambaNet_Stage1(nn.Module):
    """
    L-MambaNet 第一阶段: DIDC轻量化U-Net

    架构:
    - Encoder: 4层DIDC + Pooling
    - Bottleneck: DIDC (暂时，后续替换为Mamba)
    - Decoder: 4层Upsample + Skip + DIDC
    - Output: 1x1x1 Conv

    预期参数量: < 5M
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_features: int = 32,
    ):
        super().__init__()

        # 验证参数
        if in_channels <= 0:
            raise ValueError(f"Invalid in_channels: {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"Invalid out_channels: {out_channels}")

        # 编码器 - 4层
        self.enc1 = LEncoderBlock(in_channels, init_features)      # 32
        self.enc2 = LEncoderBlock(init_features, init_features * 2)  # 64
        self.enc3 = LEncoderBlock(init_features * 2, init_features * 4)  # 128
        self.enc4 = LEncoderBlock(init_features * 4, init_features * 8)  # 256

        # 瓶颈层 - 使用DIDC (Stage 1)
        # Stage 2将替换为Mamba瓶颈
        self.bottleneck = DIDCModule(init_features * 8, init_features * 16)  # 512

        # 解码器 - 4层
        self.dec4 = LDecoderBlock(init_features * 16, init_features * 8, init_features * 8)
        self.dec3 = LDecoderBlock(init_features * 8, init_features * 4, init_features * 4)
        self.dec2 = LDecoderBlock(init_features * 4, init_features * 2, init_features * 2)
        self.dec1 = LDecoderBlock(init_features * 2, init_features, init_features)

        # 最终输出层
        self.final = nn.Conv3d(init_features, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 4, D, H, W)

        Returns:
            (B, 3, D, H, W)
        """
        # 编码器
        enc1_down, enc1_skip = self.enc1(x)
        enc2_down, enc2_skip = self.enc2(enc1_down)
        enc3_down, enc3_skip = self.enc3(enc2_down)
        enc4_down, enc4_skip = self.enc4(enc3_down)

        # 瓶颈层
        bottleneck = self.bottleneck(enc4_down)

        # 解码器
        dec4 = self.dec4(bottleneck, enc4_skip)
        dec3 = self.dec3(dec4, enc3_skip)
        dec2 = self.dec2(dec3, enc2_skip)
        dec1 = self.dec1(dec2, enc1_skip)

        # 输出
        out = self.final(dec1)

        return out

    def get_num_params(self) -> int:
        """统计总参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size_mb(self) -> float:
        """计算模型大小(MB)"""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        return param_size / (1024 * 1024)


# 别名，方便后续扩展
LMMNet = LMambaNet_Stage1


if __name__ == "__main__":
    # 测试轻量化模型
    print("=" * 70)
    print("L-MambaNet Stage 1 测试")
    print("=" * 70)

    # 创建模型
    model = LMambaNet_Stage1(
        in_channels=4,
        out_channels=3,
        init_features=32,
    )

    # 统计参数
    num_params = model.get_num_params()
    model_size = model.get_model_size_mb()

    print(f"\n📊 模型统计:")
    print(f"   参数量: {num_params:,} ({num_params / 1e6:.2f}M)")
    print(f"   模型大小: {model_size:.2f} MB")

    # 对比Baseline
    baseline_params = 22_583_875  # 之前的baseline
    reduction = (1 - num_params / baseline_params) * 100

    print(f"\n📈 与Baseline对比:")
    print(f"   Baseline参数: {baseline_params:,} ({baseline_params / 1e6:.2f}M)")
    print(f"   L-MambaNet: {num_params:,} ({num_params / 1e6:.2f}M)")
    print(f"   减少: {reduction:.1f}%")

    # 目标检查
    target_params = 3_500_000
    print(f"\n🎯 轻量化目标:")
    if num_params < target_params:
        print(f"   ✅ 达成目标! ({num_params / 1e6:.2f}M < 3.5M)")
    else:
        print(f"   ⚠️  未达标 ({num_params / 1e6:.2f}M > 3.5M)")
        print(f"   建议: 减少init_features或增加reduction_ratio")

    # 测试前向传播
    print(f"\n🔧 测试前向传播...")
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"   Device: {device}")

    model = model.to(device)
    x = torch.randn(1, 4, 128, 128, 128).to(device)

    with torch.no_grad():
        start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

        if start and end:
            start.record()
            out = model(x)
            end.record()
            torch.cuda.synchronize()
            elapsed = start.elapsed_time(end)
        else:
            import time
            t0 = time.time()
            out = model(x)
            elapsed = (time.time() - t0) * 1000

    print(f"   Input:  {x.shape}")
    print(f"   Output: {out.shape}")
    print(f"   推理时间: {elapsed:.2f}ms")

    # 验证输出形状
    assert out.shape == (1, 3, 128, 128, 128), f"输出形状错误: {out.shape}"
    print(f"   ✅ 输出形状正确")

    print("\n" + "=" * 70)
    print("✅ L-MambaNet Stage 1 测试完成!")
    print("=" * 70)
