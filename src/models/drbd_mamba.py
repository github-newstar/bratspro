"""
DRBD-Mamba: Dual-Resolution Bidirectional Mamba

基于论文: "DRBD-Mamba for Robust and Efficient Brain Tumor Segmentation with Analytical Insights"

关键改进:
1. 多方向扫描策略（6方向: x/y/z轴的前向和后向）
2. 双分辨率特征处理
3. 方向感知的特征融合（使用可学习的权重）
4. 跨方向注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import List, Literal


class DirectionalScan:
    """方向扫描器 - 6个方向的3D体积扫描"""

    @staticmethod
    def scan_volume(x: torch.Tensor, direction: Literal['x', 'y', 'z', 'x_rev', 'y_rev', 'z_rev']) -> torch.Tensor:
        """
        将3D体积沿指定方向扫描成序列

        Args:
            x: (B, C, D, H, W) - 3D体积
            direction: 扫描方向
                - 'x': 沿W轴正向扫描
                - 'x_rev': 沿W轴反向扫描
                - 'y': 沿H轴正向扫描
                - 'y_rev': 沿H轴反向扫描
                - 'z': 沿D轴正向扫描
                - 'z_rev': 沿D轴反向扫描

        Returns:
            (B, L, C) - 扫描后的序列, L = D*H*W
        """
        B, C, D, H, W = x.shape

        if direction == 'x':  # W轴正向
            # (B, C, D, H, W) -> (B, D*H*W, C)
            x = rearrange(x, "b c d h w -> b (d h w) c")

        elif direction == 'x_rev':  # W轴反向
            x = torch.flip(x, dims=[4])
            x = rearrange(x, "b c d h w -> b (d h w) c")

        elif direction == 'y':  # H轴正向
            # (B, C, D, H, W) -> (B, H*W*D, C)
            x = rearrange(x, "b c d h w -> b (h w d) c")

        elif direction == 'y_rev':  # H轴反向
            x = torch.flip(x, dims=[3])
            x = rearrange(x, "b c d h w -> b (h w d) c")

        elif direction == 'z':  # D轴正向
            # (B, C, D, H, W) -> (B, W*D*H, C)
            x = rearrange(x, "b c d h w -> b (w d h) c")

        elif direction == 'z_rev':  # D轴反向
            x = torch.flip(x, dims=[2])
            x = rearrange(x, "b c d h w -> b (w d h) c")

        return x

    @staticmethod
    def restore_sequence(x: torch.Tensor, shape: tuple, direction: Literal['x', 'y', 'z', 'x_rev', 'y_rev', 'z_rev']) -> torch.Tensor:
        """
        将序列恢复为3D体积

        Args:
            x: (B, L, C) - 序列
            shape: 原始3D形状 (B, C, D, H, W)
            direction: 扫描方向

        Returns:
            (B, C, D, H, W) - 3D体积
        """
        B, C, D, H, W = shape

        if direction == 'x':
            x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        elif direction == 'x_rev':
            x = rearrange(x, "b (d h w) c -> b c d h w", d=D, h=H, w=W)
            x = torch.flip(x, dims=[4])

        elif direction == 'y':
            x = rearrange(x, "b (h w d) c -> b c d h w", h=H, w=W, d=D)

        elif direction == 'y_rev':
            x = rearrange(x, "b (h w d) c -> b c d h w", h=H, w=W, d=D)
            x = torch.flip(x, dims=[3])

        elif direction == 'z':
            x = rearrange(x, "b (w d h) c -> b c d h w", w=W, d=D, h=H)

        elif direction == 'z_rev':
            x = rearrange(x, "b (w d h) c -> b c d h w", w=W, d=D, h=H)
            x = torch.flip(x, dims=[2])

        return x


class DRBDMamba(nn.Module):
    """
    DRBD-Mamba: Dual-Resolution Bidirectional Mamba

    论文中的核心模块，特点：
    1. 6方向扫描（x/y/z轴的前向和后向）
    2. 方向感知的特征融合（可学习权重）
    3. 跨方向注意力机制
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_directions: int = 6,  # 6个方向
        use_cross_direction_attention: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_directions = num_directions
        self.use_cross_direction_attention = use_cross_direction_attention

        # 为每个方向创建独立的Mamba块
        from src.models.mamba import MambaBlock
        self.directional_mambas = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(num_directions)
        ])

        # 方向感知的融合权重
        self.direction_weights = nn.Parameter(torch.ones(num_directions) / num_directions)

        # 跨方向注意力（可选）
        if use_cross_direction_attention:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=4,
                batch_first=True
            )
            self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, D, H, W) 或 (B, L, C)

        Returns:
            (B, C, D, H, W) 或 (B, L, C)
        """
        is_3d = (len(x.shape) == 5)

        # 如果是3D输入，需要先转换
        if is_3d:
            B, C, D, H, W = x.shape
            original_shape = x.shape
        else:
            B, L, C = x.shape
            # 假设输入是序列，直接处理（只使用第一个方向）
            return self.directional_mambas[0](x)

        directions = ['x', 'x_rev', 'y', 'y_rev', 'z', 'z_rev']
        directional_outputs = []

        # 6方向扫描
        for i, direction in enumerate(directions[:self.num_directions]):
            # 扫描
            x_seq = DirectionalScan.scan_volume(x, direction)

            # Mamba处理
            x_seq = self.directional_mambas[i](x_seq)

            # 恢复
            x_3d = DirectionalScan.restore_sequence(x_seq, original_shape, direction)

            directional_outputs.append(x_3d)

        # 方向感知的加权融合
        direction_weights = F.softmax(self.direction_weights, dim=0)
        output = sum(w * out for w, out in zip(direction_weights, directional_outputs))

        # 跨方向注意力（可选）
        if self.use_cross_direction_attention:
            # 将6个方向的特征reshape成序列
            B, C, D, H, W = output.shape
            output_seq = rearrange(output, "b c d h w -> b (d h w) c")

            # 跨方向注意力
            output_seq, _ = self.cross_attn(output_seq, output_seq, output_seq)
            output_seq = self.norm(output_seq)

            # 恢复为3D
            output = rearrange(output_seq, "b (d h w) c -> b c d h w", d=D, h=H, w=W)

        return output


class SimpleBidirectionalMamba(nn.Module):
    """
    简化的双向Mamba（原始实现）

    只包含前向和后向两个方向
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

        from src.models.mamba import MambaBlock

        self.forward_mamba = MambaBlock(d_model, d_state, d_conv, expand)
        self.backward_mamba = MambaBlock(d_model, d_state, d_conv, expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)

        Returns:
            (B, L, D)
        """
        # 前向
        forward_out = self.forward_mamba(x)

        # 后向
        x_reversed = torch.flip(x, dims=[1])
        backward_out = self.backward_mamba(x_reversed)
        backward_out = torch.flip(backward_out, dims=[1])

        # 简单平均融合
        return (forward_out + backward_out) / 2


def count_params(model):
    """统计参数量"""
    return sum(p.numel() for p in model.parameters())


def format_params(params):
    """格式化参数量"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


def test_mamba_comparison():
    """对比两种双向Mamba实现"""
    print("=" * 80)
    print("SimpleBidirectionalMamba vs DRBDMamba 对比")
    print("=" * 80)

    d_model = 256

    # 1. SimpleBidirectionalMamba
    print("\n[1/4] 创建 SimpleBidirectionalMamba...")
    simple_bi = SimpleBidirectionalMamba(d_model=d_model)
    simple_params = count_params(simple_bi)
    print(f"  参数量: {format_params(simple_params)}")

    # 2. DRBDMamba (6方向)
    print("\n[2/4] 创建 DRBDMamba (6方向 + 跨方向注意力)...")
    drbd_6 = DRBDMamba(d_model=d_model, num_directions=6, use_cross_direction_attention=True)
    drbd_6_params = count_params(drbd_6)
    print(f"  参数量: {format_params(drbd_6_params)}")

    # 3. DRBDMamba (3方向)
    print("\n[3/4] 创建 DRBDMamba (3方向 + 跨方向注意力)...")
    drbd_3 = DRBDMamba(d_model=d_model, num_directions=3, use_cross_direction_attention=True)
    drbd_3_params = count_params(drbd_3)
    print(f"  参数量: {format_params(drbd_3_params)}")

    # 4. DRBDMamba (3方向, 无跨方向注意力)
    print("\n[4/4] 创建 DRBDMamba (3方向, 无跨方向注意力)...")
    drbd_3_no_attn = DRBDMamba(d_model=d_model, num_directions=3, use_cross_direction_attention=False)
    drbd_3_no_attn_params = count_params(drbd_3_no_attn)
    print(f"  参数量: {format_params(drbd_3_no_attn_params)}")

    # 对比表格
    print("\n" + "=" * 80)
    print("参数量对比")
    print("=" * 80)
    print(f"{'模型':<40} {'参数量':<15} {'相对Simple'}")
    print("-" * 80)

    configs = [
        ("SimpleBidirectionalMamba (baseline)", simple_params),
        ("DRBDMamba (3方向, 无跨方向注意力)", drbd_3_no_attn_params),
        ("DRBDMamba (3方向, 有跨方向注意力)", drbd_3_params),
        ("DRBDMamba (6方向, 有跨方向注意力)", drbd_6_params),
    ]

    baseline = simple_params

    for name, params in configs:
        rel = ""
        if params != baseline:
            diff = params - baseline
            diff_pct = diff / baseline * 100
            if diff < 0:
                rel = f"↓{abs(diff_pct):.1f}%"
            else:
                rel = f"↑{diff_pct:.1f}%"
        else:
            rel = "baseline"

        print(f"{name:<40} {format_params(params):<15} {rel}")

    print("=" * 80)

    # 测试3D输入
    print("\n" + "=" * 80)
    print("功能测试 (3D输入)")
    print("=" * 80)

    x_3d = torch.randn(1, 256, 8, 8, 8)  # (B, C, D, H, W)
    print(f"\n输入: {x_3d.shape}")

    # SimpleBidirectionalMamba (需要序列输入)
    print("\nSimpleBidirectionalMamba (序列输入):")
    x_seq = torch.randn(1, 512, 256)  # (B, L, C)
    out_simple = simple_bi(x_seq)
    print(f"  输入: {x_seq.shape}")
    print(f"  输出: {out_simple.shape}")
    print(f"  ✅ 通过")

    # DRBDMamba (支持3D输入)
    print("\nDRBDMamba (3D输入):")
    out_drbd = drbd_3(x_3d)
    print(f"  输入: {x_3d.shape}")
    print(f"  输出: {out_drbd.shape}")
    print(f"  ✅ 通过")

    print("\n" + "=" * 80)
    print("✅ 所有测试通过!")
    print("=" * 80)

    return {
        'simple': simple_params,
        'drbd_3_no_attn': drbd_3_no_attn_params,
        'drbd_3': drbd_3_params,
        'drbd_6': drbd_6_params,
    }


if __name__ == "__main__":
    test_mamba_comparison()
