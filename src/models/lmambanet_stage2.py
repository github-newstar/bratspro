"""
L-MambaNet Stage 2: DIDC + Mamba Bottleneck

完整的轻量化混合架构：
- DIDC模块用于编码器/解码器
- Mamba瓶颈层用于全局上下文建模

预期参数量: ~5M (相比Baseline的22.6M减少78%)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.didc import DIDCModule
from src.models.lmamba_net import LEncoderBlock, LDecoderBlock
from src.models.umamba_bottleneck import UMambaBottleneck, EfficientUMambaBottleneck


class LMambaNet_Stage2(nn.Module):
    """
    L-MambaNet 第二阶段: DIDC + Mamba瓶颈

    架构:
    - Encoder: 4层DIDC + Pooling
    - Bottleneck: U-Mamba (全局上下文) ⭐ NEW
    - Decoder: 4层Upsample + Skip + DIDC
    - Output: 1x1x1 Conv

    预期参数量: ~3-5M
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_features: int = 32,
        use_efficient_mamba: bool = True,  # 使用高效Mamba版本
    ):
        super().__init__()

        # 编码器 - 4层 (复用Stage1的DIDC编码器)
        self.enc1 = LEncoderBlock(in_channels, init_features)
        self.enc2 = LEncoderBlock(init_features, init_features * 2)
        self.enc3 = LEncoderBlock(init_features * 2, init_features * 4)
        self.enc4 = LEncoderBlock(init_features * 4, init_features * 8)

        # Mamba瓶颈层 ⭐ NEW
        if use_efficient_mamba:
            # 高效版本 (推荐用于Mac/低内存环境)
            self.bottleneck = EfficientUMambaBottleneck(
                in_channels=init_features * 8,
                out_channels=init_features * 16,
                d_state=8,
            )
        else:
            # 标准版本 (更强但内存更多)
            self.bottleneck = UMambaBottleneck(
                in_channels=init_features * 8,
                out_channels=init_features * 16,
                d_state=16,
                num_mamba_layers=2,
            )

        # 解码器 - 4层 (复用Stage1的DIDC解码器)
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

        # Mamba瓶颈层 ⭐ NEW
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


# 别名
LMMNet2 = LMambaNet_Stage2


def test_lmambanet_stage2():
    """测试L-MambaNet Stage 2"""
    print("=" * 70)
    print("L-MambaNet Stage 2 测试 (DIDC + Mamba)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    # 测试高效版本
    print("\n🔧 创建 L-MambaNet Stage 2 (高效版)...")
    model = LMambaNet_Stage2(
        in_channels=4,
        out_channels=3,
        init_features=32,
        use_efficient_mamba=True,
    ).to(device)

    num_params = model.get_num_params()
    model_size = model.get_model_size_mb()

    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   模型大小: {model_size:.2f} MB")

    # 对比
    print(f"\n📊 与其他版本对比:")
    print(f"   Baseline (标准U-Net):    22.58M 参数")
    print(f"   Stage 1 (DIDC only):      2.97M 参数")
    print(f"   Stage 2 (DIDC + Mamba):   {num_params/1e6:.2f}M 参数 ⭐")

    # 测试前向传播
    print(f"\n🔧 测试前向传播...")
    x = torch.randn(1, 4, 64, 64, 64).to(device)

    import time
    t0 = time.time()
    with torch.no_grad():
        out = model(x)
    elapsed = (time.time() - t0) * 1000

    print(f"   Input:  {x.shape}")
    print(f"   Output: {out.shape}")
    print(f"   推理时间: {elapsed:.2f}ms")

    # 验证输出形状
    assert out.shape == (1, 3, 64, 64, 64)
    print(f"   ✅ 输出形状正确")

    print("\n" + "=" * 70)
    print("✅ L-MambaNet Stage 2 测试完成!")
    print("=" * 70)
    print(f"\n🎯 轻量化目标:")
    print(f"   目标: <3.5M 参数")
    print(f"   当前: {num_params/1e6:.2f}M")
    if num_params < 3.5e6:
        print(f"   状态: ✅ 达成目标!")
    else:
        print(f"   状态: ⚠️  未达标 (建议减少init_features)")

    return {
        "num_params": num_params,
        "model_size_mb": model_size,
    }


if __name__ == "__main__":
    test_lmambanet_stage2()
