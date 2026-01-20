"""
自动检测Mamba环境并选择最佳实现

优先级:
1. mamba-ssm (CUDA加速，最快) ← NVIDIA GPU
2. PyTorch fallback (Python循环，兼容) ← Mac/CPU
"""

import torch
import torch.nn as nn


# 尝试导入真正的Mamba
_MAMBA_AVAILABLE = False
_MAMBA_IMPORT_ERROR = None

try:
    from mamba_ssm import Mamba as MambaSSM
    _MAMBA_AVAILABLE = True
    print("✅ 使用 mamba-ssm (CUDA加速版本)")
except ImportError as e:
    _MAMBA_IMPORT_ERROR = str(e)
    print(f"⚠️  mamba-ssm 不可用: {_MAMBA_IMPORT_ERROR[:50]}...")
    print(f"   使用 PyTorch fallback版本 (兼容Mac/CPU)")


class AdaptiveMambaBlock(nn.Module):
    """
    自适应Mamba块 - 自动选择最佳实现

    如果mamba-ssm可用 → 使用CUDA加速版本
    否则 → 使用PyTorch fallback版本
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.use_cuda_mamba = _MAMBA_AVAILABLE

        if _MAMBA_AVAILABLE:
            # 使用真正的mamba-ssm
            self.mamba = MambaSSM(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            print(f"   → CUDA Mamba: d_model={d_model}, d_state={d_state}")
        else:
            # 使用PyTorch fallback
            from src.models.mamba import MambaBlock
            self.mamba = MambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            d_str = f"d_state={d_state}"
            print(f"   → Fallback Mamba: d_model={d_model}, {d_str}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mamba(x)


class AdaptiveBidirectionalMamba(nn.Module):
    """
    自适应双向Mamba
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

        self.forward_mamba = AdaptiveMambaBlock(
            d_model, d_state, d_conv, expand
        )
        self.backward_mamba = AdaptiveMambaBlock(
            d_model, d_state, d_conv, expand
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前向
        forward_out = self.forward_mamba(x)

        # 后向
        x_reversed = torch.flip(x, dims=[1])
        backward_out = self.backward_mamba(x_reversed)
        backward_out = torch.flip(backward_out, dims=[1])

        return (forward_out + backward_out) / 2


def get_mamba_info() -> dict:
    """
    获取当前Mamba配置信息

    Returns:
        dict: {
            'available': bool,
            'implementation': str,
            'device': str,
            'cuda_available': bool,
        }
    """
    cuda_available = torch.cuda.is_available()
    device = torch.cuda.get_device_name(0) if cuda_available else "None"

    return {
        "available": _MAMBA_AVAILABLE,
        "implementation": "mamba-ssm (CUDA)" if _MAMBA_AVAILABLE else "PyTorch Fallback",
        "device": device,
        "cuda_available": cuda_available,
        "import_error": _MAMBA_IMPORT_ERROR,
    }


def print_mamba_info():
    """打印Mamba配置信息"""
    info = get_mamba_info()

    print("\n" + "=" * 60)
    print("Mamba 配置信息")
    print("=" * 60)
    print(f"✅ Mamba可用: {info['available']}")
    print(f"📦 实现: {info['implementation']}")
    print(f"🎮 CUDA: {info['cuda_available']}")
    if info['cuda_available']:
        print(f"🔧 GPU: {info['device']}")
    print("=" * 60)


if __name__ == "__main__":
    # 测试自适应Mamba
    print_mamba_info()

    # 创建测试输入
    x = torch.randn(2, 128, 64)
    print(f"\n测试输入: {x.shape}")

    # 测试自适应块
    print("\n测试 AdaptiveMambaBlock...")
    mamba = AdaptiveMambaBlock(d_model=64)
    out = mamba(x)
    print(f"输出: {out.shape}")
    assert out.shape == x.shape
    print("✅ 通过")

    # 统计参数
    params = sum(p.numel() for p in mamba.parameters() if p.requires_grad)
    print(f"参数量: {params:,}")

    print("\n" + "=" * 60)
    print("✅ 自适应Mamba测试完成!")
    print("=" * 60)
