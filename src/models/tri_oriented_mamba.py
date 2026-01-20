"""
Tri-Oriented Mamba (ToM) Module

三向扫描Mamba模块，通过从三个不同方向扫描3D体积来建模全局依赖关系。

核心思想:
1. D轴扫描: 标准前向扫描 (D, H, W) -> flatten D
2. H轴扫描: 置换后扫描 (H, D, W) -> flatten H
3. W轴扫描: 置换后扫描 (W, H, D) -> flatten W

自适应fallback:
- 有mamba-ssm时使用CUDA加速版本
- 否则使用三个卷积分支模拟（Mac兼容）

参考:
- SegMamba (arXiv:2401.13560)
- exp/src/lmambanet.py (lines 95-159)
"""

import torch
import torch.nn as nn


class TriOrientedMamba(nn.Module):
    """
    三向扫描Mamba模块

    通过三个方向的序列扫描捕获3D医学图像的全局上下文:
    1. D轴方向: 层面间关系
    2. H轴方向: 垂直方向关系
    3. W轴方向: 水平方向关系

    Args:
        dim: 特征通道数
        d_state: Mamba状态维度 (默认16)
        d_conv: Mamba卷积核大小 (默认4)
        expand: Mamba扩展因子 (默认2)
    """

    def __init__(
        self,
        dim: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.use_mamba = False

        # 尝试导入mamba_ssm (仅Linux GPU)
        try:
            from mamba_ssm import Mamba

            # 三个独立的Mamba编码器用于三个方向
            self.mamba_d = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )  # D轴方向
            self.mamba_h = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )  # H轴方向
            self.mamba_w = Mamba(
                d_model=dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )  # W轴方向

            self.use_mamba = True
            print("✅ Tri-Oriented Mamba initialized (CUDA version).")
        except ImportError:
            # Fallback for Mac/无GPU: 用三个卷积分支模拟
            print("⚠️  mamba_ssm未安装，使用卷积fallback版本")
            self._setup_fallback()

    def _setup_fallback(self):
        """设置卷积fallback版本"""
        # 分支1: 标准3x3x3卷积 (模拟D轴主导方向)
        self.conv_d = nn.Sequential(
            nn.Conv3d(self.dim, self.dim, kernel_size=3, padding=1, groups=self.dim),
            nn.BatchNorm3d(self.dim),
            nn.ReLU(inplace=True),
        )
        # 分支2: 非对称卷积 (1,3,1) 模拟H轴强调
        self.conv_h = nn.Sequential(
            nn.Conv3d(
                self.dim,
                self.dim,
                kernel_size=(1, 3, 1),
                padding=(0, 1, 0),
                groups=self.dim,
            ),
            nn.BatchNorm3d(self.dim),
            nn.ReLU(inplace=True),
        )
        # 分支3: 非对称卷积 (1,1,3) 模拟W轴强调
        self.conv_w = nn.Sequential(
            nn.Conv3d(
                self.dim,
                self.dim,
                kernel_size=(1, 1, 3),
                padding=(0, 0, 1),
                groups=self.dim,
            ),
            nn.BatchNorm3d(self.dim),
            nn.ReLU(inplace=True),
        )
        # 融合三个分支
        self.fusion = nn.Conv3d(self.dim * 3, self.dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W)

        Returns:
            (B, C, D, H, W)
        """
        B, C, D, H, W = x.shape

        if self.use_mamba:
            # === Mamba版本 ===
            # Orientation 1: D轴前向扫描
            # 将D维flatten: (B, C, D, H, W) -> (B, H*W, C) -> (B, L, C)
            x1 = x.flatten(2).transpose(1, 2)  # (B, D*H*W, C)
            out1 = self.mamba_d(x1).transpose(1, 2).view(B, C, D, H, W)

            # Orientation 2: H轴扫描
            # 置换D和H: (B, C, D, H, W) -> (B, C, H, D, W)
            x2 = x.permute(0, 1, 3, 2, 4).flatten(2).transpose(1, 2)
            out2 = self.mamba_h(x2).transpose(1, 2).view(B, C, H, D, W).permute(0, 1, 3, 2, 4)

            # Orientation 3: W轴扫描
            # 置换D和W: (B, C, D, H, W) -> (B, C, W, H, D)
            x3 = x.permute(0, 1, 4, 3, 2).flatten(2).transpose(1, 2)
            out3 = self.mamba_w(x3).transpose(1, 2).view(B, C, W, H, D).permute(0, 1, 4, 3, 2)

            # 求和融合
            return out1 + out2 + out3
        else:
            # === Fallback卷积版本 ===
            o1 = self.conv_d(x)
            o2 = self.conv_h(x)
            o3 = self.conv_w(x)
            return self.fusion(torch.cat([o1, o2, o3], dim=1))


def test_tri_oriented_mamba():
    """测试TriOrientedMamba"""
    print("=" * 70)
    print("Tri-Oriented Mamba 测试")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 Device: {device}")

    print("\n🔧 创建 TriOrientedMamba...")
    model = TriOrientedMamba(dim=64, d_state=16).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"   参数量: {num_params:,} ({num_params/1e6:.2f}M)")
    print(f"   使用Mamba: {model.use_mamba}")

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

    # 测试不同输入尺寸
    print(f"\n🔧 测试不同输入尺寸...")
    for shape in [(1, 32, 64, 64, 64), (2, 128, 48, 48, 48)]:
        x_test = torch.randn(*shape).to(device)
        with torch.no_grad():
            out_test = model(x_test)
        assert out_test.shape == shape
        print(f"   ✅ {shape} -> {out_test.shape}")

    print("\n" + "=" * 70)
    print("✅ TriOrientedMamba 测试完成!")
    print("=" * 70)

    return model


if __name__ == "__main__":
    test_tri_oriented_mamba()
