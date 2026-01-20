#!/usr/bin/env python3
"""归一化快速测试 - 简化版"""

import torch
import torch.nn as nn

print("=" * 60)
print("归一化快速测试")
print("=" * 60)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"\n📱 Device: {device}\n")

# 测试数据
batch_size = 1  # 小batch size (3D医学图像常见情况)
x = torch.randn(batch_size, 64, 32, 32, 32).to(device)

print(f"输入形状: {x.shape}")
print(f"输入统计: mean={x.mean():.4f}, std={x.std():.4f}\n")

# ============ BatchNorm3d 测试 ============
print("【BatchNorm3d】")
bn3d = nn.BatchNorm3d(64).to(device)
bn3d.eval()  # 使用eval模式

with torch.no_grad():
    out_bn = bn3d(x)

print(f"输出统计: mean={out_bn.mean():.6f}, std={out_bn.std():.6f}")
print(f"输出范围: [{out_bn.min():.4f}, {out_bn.max():.4f}]")

# ============ LayerNorm 测试 ============
print("\n【LayerNorm】")
ln = nn.LayerNorm(64).to(device)
ln.eval()

# LayerNorm需要reshape成序列
x_seq = x.flatten(2).transpose(1, 2)  # (B, L, C)
with torch.no_grad():
    out_ln = ln(x_seq)

print(f"输出统计: mean={out_ln.mean():.6f}, std={out_ln.std():.6f}")
print(f"输出范围: [{out_ln.min():.4f}, {out_ln.max():.4f}]")

# ============ GroupNorm 测试 ============
print("\n【GroupNorm】 (BatchNorm3d替代方案)")
gn = nn.GroupNorm(num_groups=8, num_channels=64).to(device)
gn.eval()

with torch.no_grad():
    out_gn = gn(x)

print(f"输出统计: mean={out_gn.mean():.6f}, std={out_gn.std():.6f}")
print(f"输出范围: [{out_gn.min():.4f}, {out_gn.max():.4f}]")

# ============ 分析 ============
print("\n" + "=" * 60)
print("关键发现")
print("=" * 60)

print(f"""
🔍 batch_size={batch_size} 时 (3D医学图像常见情况):

1. BatchNorm3d:
   - 对batch维度统计，batch_size=1时只有1个样本
   - 统计量不稳定，可能导致数值问题
   - 输出标准差: {out_bn.std():.6f}

2. LayerNorm:
   - 对特征维度统计，与batch size无关
   - 统计量稳定，适合序列数据
   - 输出标准差: {out_ln.std():.6f}

3. GroupNorm:
   - 对组内统计，介于BN和LN之间
   - 不依赖batch size，适合3D卷积
   - 输出标准差: {out_gn.std():.6f}

💡 DRBD-Mamba 中 LayerNorm 的作用:
   - 在 MultiheadAttention 之后归一化
   - 适合序列数据 (6个方向的输出reshape成序列)
   - 对小batch size更稳定 (重要！)
""")

print("=" * 60)
print("✅ 测试完成")
print("=" * 60)
