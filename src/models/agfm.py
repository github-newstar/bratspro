"""
Adaptive Gated Fusion Module (AGFM)

自适应门控融合模块，用于融合CNN局部特征和Mamba全局特征。

核心思想:
- CNN分支: 捕获局部多尺度特征 (使用DIDCModule)
- Mamba分支: 捕获全局上下文 (使用TriOrientedMamba)
- 门控融合: sigmoid(local + global) 自适应加权

参考:
- exp/src/lmambanet.py (lines 161-187)
"""

import torch
import torch.nn as nn

from src.models.didc import DIDCModule
from src.models.tri_oriented_mamba import TriOrientedMamba


class AGFM(nn.Module):
    """
    自适应门控融合模块

    融合CNN局部特征和Mamba全局特征:
        ┌─────────────┐
        │     x       │
        └──────┬──────┘
               │
       ┌───────┴───────┐
       │               │
    ┌──┴──┐         ┌──┴──┐
    │ CNN │         │Mamba│
    │Branch│       │Branch│
    └──┬──┘         └──┬──┘
       │               │
    local_feat    global_feat
       │               │
       └───────┬───────┘
               │
          ┌────┴────┐
          │  Gate   │  sigmoid(conv([local, global]))
          └────┬────┘
               │
        gate * local + (1-gate) * global
               │
            Output

    Args:
        channels: 特征通道数
        reduction_ratio: DIDC降维比 (默认1，保持skip connection保真度)
    """

    def __init__(self, channels: int, reduction_ratio: int = 1):
        super().__init__()

        # CNN分支: 使用DIDCModule捕获多尺度局部特征
        self.cnn_branch = DIDCModule(channels, channels, reduction_ratio=reduction_ratio)

        # Mamba分支: 使用TriOrientedMamba捕获全局上下文
        self.mamba_branch = TriOrientedMamba(channels)

        # 门控机制
        self.gate_conv = nn.Conv3d(channels * 2, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W)

        Returns:
            (B, C, D, H, W)
        """
        # CNN分支: 局部多尺度特征
        local_feat = self.cnn_branch(x)

        # Mamba分支: 全局上下文特征
        global_feat = self.mamba_branch(x)

        # 门控融合
        combined = torch.cat([local_feat, global_feat], dim=1)
        gate = self.sigmoid(self.gate_conv(combined))

        # 自适应加权融合
        out = gate * local_feat + (1 - gate) * global_feat

        return out


def test_agfm():
    """测试AGFM模块"""
    print("=" * 70)
    print("AGFM (Adaptive Gated Fusion Module) 测试")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    print("\n🔧 创建 AGFM...")
    model = AGFM(channels=64).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")

    # 测试前向传播
    print(f"\n🔧 测试前向传播...")
    x = torch.randn(1, 64, 32, 32, 32).to(device)

    import time
    t0 = time.time()
    with torch.no_grad():
        out = model(x)
    elapsed = (time.time() - t0) * 1000

    print(f"   Input:  {x.shape}")
    print(f"   Output: {out.shape}")
    print(f"   推理时间: {elapsed:.2f}ms")

    # 验证输出形状
    assert out.shape == x.shape
    print(f"   ✅ 输出形状正确")

    # 测试不同通道数
    print(f"\n🔧 测试不同通道数...")
    for channels in [32, 64, 128]:
        model_test = AGFM(channels=channels).to(device)
        x_test = torch.randn(1, channels, 32, 32, 32).to(device)
        with torch.no_grad():
            out_test = model_test(x_test)
        assert out_test.shape == x_test.shape
        params = sum(p.numel() for p in model_test.parameters())
        print(f"   ✅ channels={channels}: {params:,} 参数")

    print("\n" + "=" * 70)
    print("✅ AGFM 测试完成!")
    print("=" * 70)

    return model


if __name__ == "__main__":
    test_agfm()
