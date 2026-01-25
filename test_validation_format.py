"""测试验证数据格式"""
import torch
from pathlib import Path
from monai.data import DataLoader, CacheDataset
from src.data.dataset import get_brats_file_list
from src.data.monai_transforms import get_train_transforms, get_val_transforms

# 获取文件列表（小数据集）
train_files = get_brats_file_list("data/BraTS2023", split="train", seed=42)
val_files = get_brats_file_list("data/BraTS2023", split="val", seed=42)

# 使用 1% 数据
train_subset = max(1, int(len(train_files) * 0.01))
val_subset = max(1, int(len(val_files) * 0.01))
train_files = train_files[:train_subset]
val_files = val_files[:val_subset]

print(f"训练集: {len(train_files)} 样本")
print(f"验证集: {len(val_files)} 样本")

# 创建 transforms
train_transforms = get_train_transforms(
    patch_size=(128, 128, 128),
    num_samples=1,
    use_multi_channel=True,
)

val_transforms = get_val_transforms(
    use_multi_channel=True  # 修复后的设置
)

# 创建数据集
train_ds = CacheDataset(
    data=train_files,
    transform=train_transforms,
    cache_rate=1.0,
    num_workers=0,
)

val_ds = CacheDataset(
    data=val_files,
    transform=val_transforms,
    cache_rate=1.0,
    num_workers=0,
)

# 创建 DataLoader
train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

# 检查训练数据
print("\n" + "="*70)
print("训练集数据格式检查:")
print("="*70)
for batch in train_loader:
    img = batch["image"]
    label = batch["label"]
    print(f"Image shape: {img.shape}")
    print(f"Label shape: {label.shape}")
    print(f"Label dtype: {label.dtype}")
    print(f"Label unique values: {torch.unique(label)}")
    print(f"Label min/max: {label.min().item()}/{label.max().item()}")
    print(f"Label mean: {label.mean().item():.4f}")
    break

# 检查验证数据
print("\n" + "="*70)
print("验证集数据格式检查:")
print("="*70)
for batch in val_loader:
    img = batch["image"]
    label = batch["label"]
    print(f"Image shape: {img.shape}")
    print(f"Label shape: {label.shape}")
    print(f"Label dtype: {label.dtype}")
    print(f"Label unique values: {torch.unique(label)}")
    print(f"Label min/max: {label.min().item()}/{label.max().item()}")
    print(f"Label mean: {label.mean().item():.4f}")
    
    # 检查每个通道
    print(f"\n各个通道的统计:")
    for c in range(label.shape[1]):
        channel_data = label[0, c]
        print(f"  Channel {c}: sum={channel_data.sum().item()}, "
              f"unique={torch.unique(channel_data).tolist()}")
    break

print("\n" + "="*70)
print("数据格式一致性检查:")
print("="*70)
print("✓ 训练集和验证集都应该使用 multi-channel 格式 (B, 3, H, W, D)")
print("✓ Label 值应该是 0 或 1（二值化后）")
print("✓ 三个通道分别对应: WT, TC, ET")
