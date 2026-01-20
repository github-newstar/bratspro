"""
MONAI Baseline: SegResNet

使用MONAI库的SegResNet作为基线模型，用于医学图像分割任务的性能对比。

参考:
- MONAI: https://monai.io/
- SegResNet: ResNet-style 3D segmentation network
"""

import torch
import torch.nn as nn


class MonaiSegResNet(nn.Module):
    """
    MONAI SegResNet 封装

    经典的ResNet风格3D分割网络，作为实验baseline。

    参数量: ~2-3M (init_filters=16)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        init_filters: int = 16,
        spatial_dims: int = 3,
    ):
        super().__init__()

        try:
            from monai.networks.nets import SegResNet

            self.model = SegResNet(
                spatial_dims=spatial_dims,
                init_filters=init_filters,
                in_channels=in_channels,
                out_channels=out_channels,
                blocks_down=[1, 2, 2, 4],  # ResNet-style blocks
                blocks_up=[1, 1, 1],
            )
            self.use_monai = True
        except ImportError:
            # Fallback: 创建一个简单的ResNet-style 3D U-Net
            print("⚠️  MONAI未安装，使用fallback实现")
            self.model = self._create_fallback_model(in_channels, out_channels, init_filters)
            self.use_monai = False

    def _create_fallback_model(self, in_channels, out_channels, init_filters):
        """Fallback: 简单的ResNet-style 3D U-Net"""
        return nn.Sequential(
            # Encoder
            nn.Conv3d(in_channels, init_filters, 3, padding=1),
            nn.BatchNorm3d(init_filters),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_filters, init_filters, 3, padding=1),
            nn.BatchNorm3d(init_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            nn.Conv3d(init_filters, init_filters * 2, 3, padding=1),
            nn.BatchNorm3d(init_filters * 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(init_filters * 2, init_filters * 2, 3, padding=1),
            nn.BatchNorm3d(init_filters * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),

            # Bottleneck
            nn.Conv3d(init_filters * 2, init_filters * 4, 3, padding=1),
            nn.BatchNorm3d(init_filters * 4),
            nn.ReLU(inplace=True),

            # Decoder
            nn.ConvTranspose3d(init_filters * 4, init_filters * 2, 2, stride=2),
            nn.Conv3d(init_filters * 2, init_filters * 2, 3, padding=1),
            nn.BatchNorm3d(init_filters * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(init_filters * 2, init_filters, 2, stride=2),
            nn.Conv3d(init_filters, init_filters, 3, padding=1),
            nn.BatchNorm3d(init_filters),
            nn.ReLU(inplace=True),

            # Output
            nn.Conv3d(init_filters, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_num_params(self) -> int:
        """统计总参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_monai_baseline():
    """测试MONAI Baseline"""
    print("=" * 70)
    print("MONAI SegResNet Baseline 测试")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    print("\n🔧 创建 MONAI SegResNet...")
    model = MonaiSegResNet(
        in_channels=4,
        out_channels=3,
        init_filters=16,
    ).to(device)

    num_params = model.get_num_params()
    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")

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
    print("✅ MONAI SegResNet Baseline 测试完成!")
    print("=" * 70)

    return model


if __name__ == "__main__":
    test_monai_baseline()
