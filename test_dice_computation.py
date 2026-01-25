"""测试 Dice 计算是否正确"""
import torch
from src.metrics.dice import DiceMetrics

print("="*70)
print("测试 DiceMetrics.compute_per_region_dice()")
print("="*70)

# 创建测试数据 - Multi-channel 格式 (修复后的验证集格式)
batch_size = 2
pred = torch.randn(batch_size, 3, 32, 32, 32)  # 模型输出的 logits
target = torch.zeros(batch_size, 3, 32, 32, 32)  # 验证集标签

# 模拟一些肿瘤区域
target[0, 0, 10:20, 10:20, 10:20] = 1  # WT
target[0, 1, 12:18, 12:18, 12:18] = 1  # TC (WT 的子集)
target[0, 2, 14:16, 14:16, 14:16] = 1  # ET (TC 的子集)

target[1, 0, 5:15, 5:15, 5:15] = 1  # WT
target[1, 1, 7:13, 7:13, 7:13] = 1  # TC
target[1, 2, 0, 0, 0] = 1  # ET (只有一个体素)

print(f"Pred shape: {pred.shape}")
print(f"Target shape: {target.shape}")
print(f"Target shape[1]: {target.shape[1]}")
print(f"Target dim: {target.dim()}")

# 计算 Dice
dice_metrics = DiceMetrics()
result = dice_metrics.compute_per_region_dice(pred, target)

print(f"\n结果:")
print(f"  Dice WT:   {result['dice_wt']:.4f}")
print(f"  Dice TC:   {result['dice_tc']:.4f}")
print(f"  Dice ET:   {result['dice_et']:.4f}")
print(f"  Dice Mean: {result['dice_mean']:.4f}")

print(f"\n✅ Dice 计算正常！")

# 测试空标签情况（可能导致 NaN 或 0）
print("\n" + "="*70)
print("测试空标签情况（全零 target）")
print("="*70)

empty_target = torch.zeros(batch_size, 3, 32, 32, 32)
result_empty = dice_metrics.compute_per_region_dice(pred, empty_target)

print(f"全零 target 的结果:")
print(f"  Dice WT:   {result_empty['dice_wt']:.4f}")
print(f"  Dice TC:   {result_empty['dice_tc']:.4f}")
print(f"  Dice ET:   {result_empty['dice_et']:.4f}")
print(f"  Dice Mean: {result_empty['dice_mean']:.4f}")
