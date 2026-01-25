"""调试验证过程"""
import torch
from torch.utils.data import DataLoader
from monai.data import CacheDataset
from monai.inferers import sliding_window_inference
from src.data.dataset import get_brats_file_list
from src.data.monai_transforms import get_train_transforms, get_val_transforms
from src.models.baseline_monai import MonaiSegResNet
from src.metrics.dice import DiceMetrics
from src.metrics.hausdorff import HD95Metrics

# 准备数据
print("准备数据...")
train_files = get_brats_file_list("data/BraTS2023", split="train", seed=42)
val_files = get_brats_file_list("data/BraTS2023", split="val", seed=42)

train_subset = max(1, int(len(train_files) * 0.01))
val_subset = max(1, int(len(val_files) * 0.01))
train_files = train_files[:train_subset]
val_files = val_files[:val_subset]

print(f"训练集: {len(train_files)}, 验证集: {len(val_files)}")

# 创建 transforms 和 datasets
train_transforms = get_train_transforms(
    patch_size=(128, 128, 128),
    num_samples=1,
    use_multi_channel=True,
)
val_transforms = get_val_transforms(use_multi_channel=True)

train_ds = CacheDataset(
    data=train_files, transform=train_transforms,
    cache_rate=1.0, num_workers=0
)
val_ds = CacheDataset(
    data=val_files, transform=val_transforms,
    cache_rate=1.0, num_workers=0
)

train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

# 创建模型
print("\n创建模型...")
model = MonaiSegResNet(in_channels=4, out_channels=3)
model.eval()

# 初始化指标计算器
dice_metrics = DiceMetrics()
hd95_metrics = HD95Metrics(spacing=(1.0, 1.0, 1.0))

print("\n开始验证...")
print("="*70)

with torch.no_grad():
    for batch_idx, batch in enumerate(val_loader):
        images = batch["image"]
        labels = batch["label"]
        
        print(f"\nBatch {batch_idx}:")
        print(f"  Image shape: {images.shape}")
        print(f"  Label shape: {labels.shape}")
        print(f"  Label unique: {torch.unique(labels)}")
        print(f"  Label sum per channel: {labels.sum(dim=(0,2,3,4))}")
        
        # 滑动窗口推理
        print("  执行滑动窗口推理...")
        logits = sliding_window_inference(
            inputs=images,
            roi_size=(128, 128, 128),
            sw_batch_size=4,
            predictor=model,
            overlap=0.5,
        )
        
        print(f"  Logits shape: {logits.shape}")
        print(f"  Logits range: [{logits.min():.4f}, {logits.max():.4f}]")
        
        # 应用 sigmoid
        probs = torch.sigmoid(logits)
        print(f"  Probs range: [{probs.min():.4f}, {probs.max():.4f}]")
        
        # 阈值化
        preds_mask = (probs > 0.5).float()
        print(f"  Preds mask sum per channel: {preds_mask.sum(dim=(0,2,3,4))}")
        
        # 计算 Dice
        dice_results = dice_metrics.compute_per_region_dice(logits, labels)
        print(f"\n  Dice 结果:")
        print(f"    WT:   {dice_results['dice_wt']:.4f}")
        print(f"    TC:   {dice_results['dice_tc']:.4f}")
        print(f"    ET:   {dice_results['dice_et']:.4f}")
        print(f"    Mean: {dice_results['dice_mean']:.4f}")
        
        # 计算 HD95
        hd95_results = hd95_metrics.compute_per_region_hd95(logits, labels)
        print(f"\n  HD95 结果:")
        print(f"    WT:   {hd95_results['hd95_wt']:.2f}")
        print(f"    TC:   {hd95_results['hd95_tc']:.2f}")
        print(f"    ET:   {hd95_results['hd95_et']:.2f}")
        print(f"    Mean: {hd95_results['hd95_mean']:.2f}")

print("\n" + "="*70)
print("✅ 验证完成！")
print("\n注意：由于模型是随机初始化的，Dice 会很低。")
print("关键是数据格式正确，且计算过程没有错误。")
