"""
U-Mamba Bottleneck Layer with Adaptive Mamba

自动检测环境并选择最佳Mamba实现：
- NVIDIA GPU + mamba-ssm → CUDA加速版本 (快10-100倍)
- Mac/CPU → PyTorch fallback版本 (兼容)
"""

import torch
import torch.nn as nn
from einops import rearrange

from src.models.adaptive_mamba import AdaptiveBidirectionalMamba, AdaptiveMambaBlock, get_mamba_info


class AdaptiveUMambaBottleneck(nn.Module):
    """
    自适应U-Mamba瓶颈层

    根据环境自动选择：
    - GPU环境 → mamba-ssm加速
    - Mac/CPU → PyTorch fallback

    3D特征图 → 2D序列 → Mamba → 3D特征图
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_mamba_layers: int = 2,
        use_bidirectional: bool = True,
    ):
        super().__init__()

        # 打印配置信息
        info = get_mamba_info()
        print(f"\n🔧 Adaptive Mamba Bottleneck配置:")
        print(f"   实现: {info['implementation']}")
        print(f"   CUDA可用: {info['cuda_available']}")

        # 输入投影
        self.in_proj = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Mamba层（自适应）
        if use_bidirectional:
            self.mamba_layers = nn.ModuleList([
                AdaptiveBidirectionalMamba(
                    d_model=out_channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                for _ in range(num_mamba_layers)
            ])
        else:
            self.mamba_layers = nn.ModuleList([
                AdaptiveMambaBlock(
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
        residual = x

        # 3D → 2D 序列
        x = rearrange(x, "b c d h w -> b (d h w) c")  # (B, L, C)

        # Mamba处理
        for mamba in self.mamba_layers:
            x = mamba(x)  # (B, L, C)

        # 2D序列 → 3D
        x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        # 残差连接
        x = x + residual

        # 输出投影
        x = self.out_proj(x)  # (B, out_channels, D, H, W)

        return x


# 向后兼容的别名
UMambaBottleneck = AdaptiveUMambaBottleneck
EfficientUMambaBottleneck = AdaptiveUMambaBottleneck


def test_adaptive_umamba():
    """测试自适应U-Mamba瓶颈"""
    print("=" * 70)
    print("测试自适应U-Mamba瓶颈")
    print("=" * 70)

    # 打印Mamba配置
    from src.models.adaptive_mamba import print_mamba_info
    print_mamba_info()

    # 测试输入
    x = torch.randn(1, 256, 8, 8, 8)
    print(f"\n测试输入: {x.shape}")

    # 创建瓶颈层
    bottleneck = AdaptiveUMambaBottleneck(
        in_channels=256,
        out_channels=512,
        d_state=16,
        num_mamba_layers=2,
    )

    out = bottleneck(x)
    print(f"输出: {out.shape}")
    assert out.shape == (1, 512, 8, 8, 8)
    print("✅ 形状正确")

    # 统计参数
    params = sum(p.numel() for p in bottleneck.parameters() if p.requires_grad)
    print(f"参数量: {params:,}")

    print("\n" + "=" * 70)
    print("✅ 测试完成!")
    print("=" * 70)

    print(f"\n💡 使用说明:")
    print(f"   Mac开发: 自动使用PyTorch fallback")
    print(f"   Linux GPU: 运行 'uv sync --all-extras --extra cuda' 安装CUDA版本")
    print(f"   无需修改代码，自动检测并切换")


if __name__ == "__main__":
    test_adaptive_umamba()
