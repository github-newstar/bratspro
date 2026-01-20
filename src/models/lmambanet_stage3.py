"""
L-MambaNet Stage 3: DIDC + TriOrientedMamba + AGFM

完整的轻量化混合架构升级版：
- DIDC模块用于编码器/解码器
- TriOrientedMamba用于Bottleneck (替换BidirectionalMamba)
- AGFM用于Skip连接融合

预期参数量: ~3-5M
预期Dice WT: 0.88-0.92

参考:
- exp/src/lmambanet.py (完整实现)
- SegMamba: 三向扫描策略
"""

import torch
import torch.nn as nn

from src.models.didc import DIDCModule
from src.models.tri_oriented_mamba import TriOrientedMamba
from src.models.agfm import AGFM
from src.models.lmamba_net import LEncoderBlock, LDecoderBlock


class LMambaNet_Stage3(nn.Module):
    """
    L-MambaNet 第三阶段: DIDC + TriOrientedMamba + AGFM

    架构:
    - Encoder: 4层DIDC + Pooling
    - Bottleneck: TriOrientedMamba (三向扫描) ⭐ NEW
    - Skip Connection: AGFM融合 ⭐ NEW
    - Decoder: 4层Upsample + Skip + DIDC

    改进:
    - TriOrientedMamba: 三个方向扫描捕获更全面的全局上下文
    - AGFM: 自适应融合CNN局部特征和Mamba全局特征

    预期参数量: ~4M
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_features: int = 32,
        use_agfm: bool = True,
        d_state: int = 16,
    ):
        super().__init__()
        self.use_agfm = use_agfm

        # 编码器 - 4层 (复用Stage1的DIDC编码器)
        self.enc1 = LEncoderBlock(in_channels, init_features)
        self.enc2 = LEncoderBlock(init_features, init_features * 2)
        self.enc3 = LEncoderBlock(init_features * 2, init_features * 4)
        self.enc4 = LEncoderBlock(init_features * 4, init_features * 8)

        # Bottleneck: TriOrientedMamba (三向扫描) ⭐ NEW
        self.bottleneck = nn.Sequential(
            DIDCModule(init_features * 8, init_features * 8),
            TriOrientedMamba(init_features * 8, d_state=d_state),
        )

        # AGFM模块 (可选) ⭐ NEW
        if use_agfm:
            self.agfm4 = AGFM(init_features * 8)
            self.agfm3 = AGFM(init_features * 4)
            self.agfm2 = AGFM(init_features * 2)
            self.agfm1 = AGFM(init_features)

        # 解码器 - 4层
        self.dec4 = LDecoderBlock(init_features * 8, init_features * 8, init_features * 8)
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

        # Bottleneck: TriOrientedMamba
        bottleneck = self.bottleneck(enc4_down)

        # 处理Skip连接 (应用AGFM)
        if self.use_agfm:
            skip4 = self.agfm4(enc4_skip)
            skip3 = self.agfm3(enc3_skip)
            skip2 = self.agfm2(enc2_skip)
            skip1 = self.agfm1(enc1_skip)
        else:
            skip4 = enc4_skip
            skip3 = enc3_skip
            skip2 = enc2_skip
            skip1 = enc1_skip

        # 解码器
        dec4 = self.dec4(bottleneck, skip4)
        dec3 = self.dec3(dec4, skip3)
        dec2 = self.dec2(dec3, skip2)
        dec1 = self.dec1(dec2, skip1)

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
LMMNet3 = LMambaNet_Stage3


def test_lmambanet_stage3():
    """测试L-MambaNet Stage 3"""
    print("=" * 70)
    print("L-MambaNet Stage 3 测试 (DIDC + TriOrientedMamba + AGFM)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    # 测试带AGFM的版本
    print("\n🔧 创建 L-MambaNet Stage 3 (with AGFM)...")
    model = LMambaNet_Stage3(
        in_channels=4,
        out_channels=3,
        init_features=32,
        use_agfm=True,
    ).to(device)

    num_params = model.get_num_params()
    model_size = model.get_model_size_mb()

    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   模型大小: {model_size:.2f} MB")

    # 对比
    print(f"\n📊 版本对比:")
    print(f"   Baseline (标准U-Net):        22.58M 参数")
    print(f"   Stage 1 (DIDC only):          2.97M 参数")
    print(f"   Stage 2 (DIDC + Mamba):       ~3.5M 参数")
    print(f"   Stage 3 (ToM + AGFM):         {num_params/1e6:.2f}M 参数 ⭐")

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

    # 测试不带AGFM的版本
    print(f"\n🔧 测试不带AGFM的版本...")
    model_no_agfm = LMambaNet_Stage3(
        in_channels=4,
        out_channels=3,
        init_features=32,
        use_agfm=False,
    ).to(device)

    num_params_no_agfm = model_no_agfm.get_num_params()
    print(f"   参数量 (no AGFM): {num_params_no_agfm:,} ({num_params_no_agfm/1e6:.2f}M)")
    print(f"   AGFM额外参数: {num_params - num_params_no_agfm:,}")

    with torch.no_grad():
        out_no_agfm = model_no_agfm(x)
    assert out_no_agfm.shape == (1, 3, 64, 64, 64)
    print(f"   ✅ 输出形状正确")

    print("\n" + "=" * 70)
    print("✅ L-MambaNet Stage 3 测试完成!")
    print("=" * 70)
    print(f"\n🎯 性能预期:")
    print(f"   目标Dice (WT): 0.88-0.92")
    print(f"   相比Stage2提升: +3-5%")

    return model


if __name__ == "__main__":
    test_lmambanet_stage3()
