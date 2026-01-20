"""
U-Mamba Bottleneck Layer for 3D Medical Image Segmentation

将Mamba集成到3D U-Net的瓶颈层，用于捕获全局上下文信息。

参考:
- IDC-MambaUNet
- SegMamba
- LightSegMamba (ToM模块)
"""

import torch
import torch.nn as nn
from einops import rearrange

from src.models.mamba import BidirectionalMamba, MambaBlock


class UMambaBottleneck(nn.Module):
    """
    U-Mamba瓶颈层

    将3D特征图转换为序列，使用Mamba处理全局上下文，再转换回3D。

    架构:
    3D Input (B, C, D, H, W)
        ↓
    Reshape to 2D sequence (B, C, D*H*W)
        ↓
    Bidirectional Mamba
        ↓
    Reshape to 3D (B, C, D, H, W)
        ↓
    3D Output
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_mamba_layers: int = 2,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # 输入投影（调整通道数）
        self.in_proj = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Mamba处理层
        self.mamba_layers = nn.ModuleList([
            BidirectionalMamba(
                d_model=out_channels,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            for _ in range(num_mamba_layers)
        ])

        # 输出投影
        self.out_proj = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W) 3D特征图

        Returns:
            (B, C_out, D, H, W)
        """
        B, C, D, H, W = x.shape

        # 输入投影
        x = self.in_proj(x)  # (B, out_channels, D, H, W)

        # 保存残差
        residual = x

        # 3D -> 2D 序列
        # 重排为 (B, C, D*H*W) 即序列长度 = D*H*W
        x = rearrange(x, "b c d h w -> b (d h w) c")  # (B, L, C)

        # Mamba处理
        for mamba in self.mamba_layers:
            x = mamba(x)  # (B, L, C)

        # 2D序列 -> 3D
        x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # 残差连接
        x = x + residual

        # 输出投影
        x = self.out_proj(x)  # (B, out_channels, D, H, W)

        return x


class EfficientUMambaBottleneck(nn.Module):
    """
    高效U-Mamba瓶颈层

    优化版本，减少内存占用：
    - 单向Mamba (双向可能内存太高)
    - 更少的Mamba层
    - 更小的状态维度
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_state: int = 8,  # 更小的状态维度
        num_mamba_layers: int = 1,  # 单层Mamba
    ):
        super().__init__()

        # 简化的Mamba瓶颈
        self.in_proj = nn.Conv3d(in_channels, out_channels, kernel_size=1)

        # 单个Mamba层
        self.mamba = MambaBlock(
            d_model=out_channels,
            d_state=d_state,
        )

        self.out_proj = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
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

        # 投影
        x = self.in_proj(x)
        residual = x

        # 3D -> 2D
        x = rearrange(x, "b c d h w -> b (d h w) c")

        # Mamba
        x = self.mamba(x)

        # 2D -> 3D
        x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # 残差
        x = x + residual

        # 输出
        x = self.out_proj(x)

        return x


def test_umamba_bottleneck():
    """测试U-Mamba瓶颈层"""
    print("=" * 70)
    print("测试U-Mamba瓶颈层")
    print("=" * 70)

    # 测试输入 (3D特征图)
    x = torch.randn(1, 256, 8, 8, 8)  # (B, C, D, H, W)
    print(f"\n输入: {x.shape}")

    # 测试标准U-Mamba
    print("\n测试 UMambaBottleneck...")
    bottleneck = UMambaBottleneck(
        in_channels=256,
        out_channels=512,
        d_state=16,
        num_mamba_layers=2,
    )
    out = bottleneck(x)
    print(f"输出: {out.shape}")
    assert out.shape == (1, 512, 8, 8, 8)
    print("✅ 通过")

    params = sum(p.numel() for p in bottleneck.parameters() if p.requires_grad)
    print(f"参数量: {params:,}")

    # 测试高效版本
    print("\n测试 EfficientUMambaBottleneck...")
    efficient_bottleneck = EfficientUMambaBottleneck(
        in_channels=256,
        out_channels=512,
        d_state=8,
    )
    out = efficient_bottleneck(x)
    print(f"输出: {out.shape}")
    assert out.shape == (1, 512, 8, 8, 8)
    print("✅ 通过")

    efficient_params = sum(p.numel() for p in efficient_bottleneck.parameters() if p.requires_grad)
    print(f"参数量: {efficient_params:,}")
    print(f"减少: {(1 - efficient_params/params)*100:.1f}%")

    print("\n" + "=" * 70)
    print("✅ 所有测试通过!")
    print("=" * 70)


if __name__ == "__main__":
    test_umamba_bottleneck()
