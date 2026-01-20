"""
Pure PyTorch implementation of Mamba (State Space Model)

这是Mamba的简化实现，不需要CUDA编译，可以在Mac和GPU上运行。

参考:
- Mamba论文: https://arxiv.org/abs/2312.00752
- mamba-ssm官方实现
- 各种开源PyTorch实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class SelectiveSSM(nn.Module):
    """
    选择性状态空间模型 (S6) - Mamba的核心组件

    简化的实现，避免复杂的CUDA算子，使用纯PyTorch。
    """

    def __init__(
        self,
        d_model: int,  # 模型维度
        d_state: int = 16,  # 状态维度
        d_conv: int = 4,  # 卷积核大小
        expand: int = 2,  # 扩展因子
    ):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)

        # 输入投影
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 卷积层 (1D depthwise conv)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,  # depthwise
            bias=True,
        )

        # 选择性参数
        self.x_proj = nn.Linear(self.d_inner, d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, d_state, bias=False)

        # SSM参数投影
        self.A_log = nn.Parameter(torch.randn(d_state, self.d_inner))
        self.D = nn.Parameter(torch.randn(self.d_inner))

        # 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D) where L is sequence length

        Returns:
            (B, L, D)
        """
        B, L, D = x.shape

        # 输入投影并分为两个分支
        xz = self.in_proj(x)  # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)  # each (B, L, d_inner)

        # 1D卷积
        x = rearrange(x, "b l d -> b d l")
        x = self.conv1d(x)[:, :, :L]  # (B, d_inner, L)
        x = rearrange(x, "b d l -> b l d")
        x = F.silu(x)

        # 选择性SSM
        y = self._ssm(x)  # (B, L, d_inner)

        # 门控
        y = y * F.silu(z)  # (B, L, d_inner)

        # 输出投影
        output = self.out_proj(y)  # (B, L, D)

        return output

    def _ssm(self, x: torch.Tensor) -> torch.Tensor:
        """
        简化的SSM计算

        使用递归计算避免复杂的并行scan操作
        """
        B, L, d_inner = x.shape
        d_state = self.d_state

        # 计算选择性参数
        A = -torch.exp(self.A_log.float())  # (d_state, d_inner)
        A = rearrange(A, "d n -> n d")  # (d_inner, d_state)

        # 投影得到B, C, dt
        BC = self.x_proj(x)  # (B, L, 2*d_state)
        dt = F.softplus(self.dt_proj(x))  # (B, L, d_state)

        B_chunk, C_chunk = BC.chunk(2, dim=-1)  # each (B, L, d_state)

        # 简化版本：使用时间步迭代
        # 在GPU上可以进一步优化为并行scan
        h = torch.zeros(B, d_inner, d_state, device=x.device, dtype=x.dtype)

        outputs = []
        for i in range(L):
            # 当前时间步
            x_t = x[:, i, :]  # (B, d_inner)
            B_t = B_chunk[:, i, :]  # (B, d_state)
            C_t = C_chunk[:, i, :]  # (B, d_state)
            dt_t = dt[:, i, :]  # (B, d_state)

            # SSM递归
            # h_t = (1 - dt * A) * h_{t-1} + dt * B * x
            dB = dt_t * B_t  # (B, d_state)
            dA = A.unsqueeze(0) * dt_t.unsqueeze(1)  # (B, d_inner, d_state)

            h = (1 - dA) * h + dB.unsqueeze(1) * x_t.unsqueeze(-1)

            # 输出 - 修复einsum维度
            # h: (B, d_inner, d_state), C_t: (B, d_state)
            y_t = torch.einsum("bdn,bn->bd", h, C_t)  # (B, d_inner)
            y_t = y_t + self.D * x_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=1)  # (B, L, d_inner)
        return y


class MambaBlock(nn.Module):
    """
    Mamba块 - 包含选择性SSM和残差连接
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)

        Returns:
            (B, L, D)
        """
        # 残差 + norm + ssm
        return x + self.ssm(self.norm(x))


class BidirectionalMamba(nn.Module):
    """
    双向Mamba模块

    分别从前向和后向处理序列，然后拼接融合。
    用于捕获全局上下文信息。
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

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

        # 后向 (翻转序列)
        x_reversed = torch.flip(x, dims=[1])
        backward_out = self.backward_mamba(x_reversed)
        backward_out = torch.flip(backward_out, dims=[1])

        # 融合
        return (forward_out + backward_out) / 2


def test_mamba():
    """测试Mamba模块"""
    print("=" * 60)
    print("测试Mamba模块")
    print("=" * 60)

    # 测试参数
    B, L, D = 2, 128, 64  # batch, length, dim

    x = torch.randn(B, L, D)
    print(f"\n输入: {x.shape}")

    # 测试SelectiveSSM
    print("\n测试 SelectiveSSM...")
    ssm = SelectiveSSM(d_model=D, d_state=16)
    out = ssm(x)
    print(f"输出: {out.shape}")
    assert out.shape == x.shape
    print("✅ 通过")

    # 测试MambaBlock
    print("\n测试 MambaBlock...")
    block = MambaBlock(d_model=D)
    out = block(x)
    print(f"输出: {out.shape}")
    assert out.shape == x.shape
    print("✅ 通过")

    # 测试BidirectionalMamba
    print("\n测试 BidirectionalMamba...")
    bi_mamba = BidirectionalMamba(d_model=D)
    out = bi_mamba(x)
    print(f"输出: {out.shape}")
    assert out.shape == x.shape
    print("✅ 通过")

    # 统计参数量
    params = sum(p.numel() for p in bi_mamba.parameters() if p.requires_grad)
    print(f"\n参数量: {params:,}")

    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    test_mamba()
