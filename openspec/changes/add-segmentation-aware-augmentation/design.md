# Design Document: 分割感知数据增强

## Context

当前项目使用基础的翻转和旋转增强，这在数据充足时有效，但对于BraTS 2023这种数据集，需要更先进的增强策略来：

1. **增加数据多样性** - 特别是肿瘤边界的多样性
2. **提升泛化能力** - 减少过拟合风险
3. **保持解剖学合理性** - 不破坏正常脑组织结构

**利益相关者**:
- 研究生（开发者）- 需要易于使用和调试的增强模块
- 导师（审核者）- 需要可解释的增强策略和对比实验结果

## Constraints

- **Mac开发环境**: 需要CPU高效的实现（无CUDA依赖）
- **磁盘空间**: 离线增强需要约5倍原始数据集空间
- **训练时间**: 在线增强不应显著增加训练时间
- **兼容性**: 必须与现有`BraTS2023Dataset`和`transforms.py`接口兼容

## Goals / Non-Goals

### Goals
- ✅ 实现Label-Mask Transform（肿瘤区域激进形变）
- ✅ 提供离线增强Pipeline（生成增强数据集）
- ✅ 配置化增强策略（YAML驱动）
- ✅ 对比实验脚本（量化增强效果）
- ✅ 保持向后兼容（不破坏现有训练流程）

### Non-Goals
- ❌ 不实现GAN生成数据（过于复杂）
- ❌ 不修改模型架构（保持模块化）
- ❌ 不依赖TorchIO（保持轻量级，仅用scipy）
- ❌ 不实现混合精度训练增强（数值稳定性问题）

## Decisions

### Decision 1: 使用scipy实现弹性形变

**理由**:
- scipy是标准科学计算库，项目已有依赖
- `scipy.ndimage.map_coordinates`支持3D弹性形变
- CPU实现简单、可调试，适合Mac开发

**实现方案**:
```python
from scipy.ndimage import map_coordinates
import numpy as np

def elastic_deformation_3d(image, label, alpha, sigma):
    """
    3D弹性形变

    Args:
        image: (C, H, W, D) 图像
        label: (H, W, D) 标签
        alpha: 形变强度（越大越激进）
        sigma: 高斯核平滑（控制形变的平滑度）

    Returns:
        变形后的image和label
    """
    # 生成随机位移场
    shape = image.shape[1:]  # (H, W, D)
    dx = gaussian_filter(np.random.randn(*shape), sigma) * alpha
    dy = gaussian_filter(np.random.randn(*shape), sigma) * alpha
    dz = gaussian_filter(np.random.randn(*shape), sigma) * alpha

    # 创建坐标网格并应用位移
    # ... 实现细节 ...
```

**替代方案**:
- TorchIO: 功能强大但增加依赖
- SimpleITK: 更医学图像专用，但API复杂

### Decision 2: Label-Mask形变策略

**核心思想** - 分区域应用不同强度的形变：

```python
def label_mask_elastic_transform(image, label,
                                 tumor_alpha=2000,
                                 brain_alpha=500):
    """
    分割感知的弹性形变

    1. 提取肿瘤区域mask（任意标签>0）
    2. 为肿瘤和脑组织生成不同强度的位移场
    3. 混合位移场：肿瘤区域用激进形变，脑组织用轻微形变
    4. 应用形变到图像和标签
    """
    # 1. 提取肿瘤mask
    tumor_mask = (label > 0).any(axis=0)  # 合并所有类别

    # 2. 生成两套位移场
    tumor_displacement = generate_elastic_field(
        shape=label.shape,
        alpha=tumor_alpha,    # 激进
        sigma=15              # 较大平滑
    )

    brain_displacement = generate_elastic_field(
        shape=label.shape,
        alpha=brain_alpha,    # 轻微
        sigma=25              # 更大平滑
    )

    # 3. 混合位移场
    final_displacement = np.where(
        tumor_mask[..., None],  # 扩展维度
        tumor_displacement,
        brain_displacement
    )

    # 4. 应用形变
    return apply_displacement(image, final_displacement), \
           apply_displacement(label, final_displacement)
```

**关键参数**（基于论文）:
| 参数 | 肿瘤区域 | 正常脑组织 | 效果 |
|------|----------|------------|------|
| alpha | 2000 | 500 | 形变强度 |
| sigma | 15 | 25 | 形变平滑度 |

### Decision 3: 离线 vs 在线增强

**采用策略** - **两种方式都支持**：

| 方式 | 适用场景 | 优点 | 缺点 |
|------|----------|------|------|
| **在线增强** | 快速实验、磁盘受限 | 灵活、省空间 | 训练略慢 |
| **离线增强** | 完整训练、追求最佳性能 | 训练快、可复现 | 占用空间 |

**实现**:
```python
# 在线：在Dataset.__getitem__中应用
class BraTS2023Dataset:
    def __getitem__(self, idx):
        image, label = load_data(idx)
        if self.transform:
            image, label = self.transform(image, label)
        return image, label

# 离线：预先生成并保存到磁盘
def offline_augment(dataset, output_dir, n_augmented=5):
    for idx in range(len(dataset)):
        sample = dataset[idx]
        for i in range(n_augmented):
            aug_sample = augment(sample)
            save(aug_sample, f"{output_dir}/{idx}_{i}.pt")
```

### Decision 4: 配置化增强策略

**YAML配置结构**:
```yaml
# configs/augmentation.yaml

# 预设策略
presets:
  # 基础：仅翻转+旋转
  basic:
    transforms: ["flip", "rotation"]
    probabilities: {flip: 0.5, rotation: 0.5}

  # 标准：添加弹性形变
  standard:
    transforms: ["flip", "rotation", "elastic"]
    probabilities: {flip: 0.5, rotation: 0.5, elastic: 0.3}
    elastic:
      alpha: 500
      sigma: 20

  # 激进：分割感知增强
  aggressive:
    transforms: ["flip", "rotation", "bias_field", "label_mask_elastic"]
    probabilities:
      flip: 0.5
      rotation: 0.5
      bias_field: 0.3
      label_mask_elastic: 1.0  # 确定性应用
    label_mask_elastic:
      tumor_alpha: 2000
      brain_alpha: 500
      tumor_sigma: 15
      brain_sigma: 25

# 训练阶段策略（渐进式）
staged:
  early:   # 0-100 epoch: 强增强
    preset: "aggressive"

  mid:     # 100-200 epoch: 中等增强
    preset: "standard"

  late:    # 200+ epoch: 弱增强（fine-tuning）
    preset: "basic"
```

**使用方式**:
```python
from src.data.transforms import load_transforms_from_config

# 加载预设策略
train_transform = load_transforms_from_config(
    "configs/augmentation.yaml",
    preset="aggressive"
)
```

## Module Structure

```
src/data/
├── transforms.py              # 修改：添加新增强类
│   ├── RandomFlip             # 已有
│   ├── RandomRotation         # 已有
│   ├── RandomElastic          # 新增：标准弹性形变
│   ├── LabelMaskElastic       # 新增：分割感知弹性形变 ⭐
│   ├── RandomBiasField        # 新增：偏置场增强
│   ├── Compose                # 已有（扩展支持）
│   └── load_from_config       # 新增：从YAML加载
│
└── offline_augmentation.py    # 新增：离线增强pipeline
    ├── OfflineAugmentedDataset      # 离线增强数据集类
    ├── generate_offline_augmentation # 生成增强数据
    └── apply_to_dataset             # 批量应用

scripts/
└── compare_augmentation.py    # 新增：对比实验脚本
    ├── train_with_augmentation   # 使用指定增强训练
    ├── evaluate                 # 评估性能
    └── visualize_augmentation    # 可视化增强效果

configs/
└── augmentation.yaml          # 新增：增强策略配置
```

## Data Flow

```
┌─────────────────────────────────────────────────────────────┐
│ 在线增强流程（训练时）                                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  原始数据 → BraTS2023Dataset → __getitem__                 │
│                                   ↓                         │
│                            transforms.py                    │
│                                   ↓                         │
│  ┌──────────────────────────────────────────────┐          │
│  │ Compose([                                    │          │
│  │   RandomFlip(p=0.5),                        │          │
│  │   RandomRotation(p=0.5),                    │          │
│  │   RandomBiasField(p=0.3),                   │          │
│  │   LabelMaskElastic(tumor_alpha=2000) ⭐      │          │
│  │ ])                                          │          │
│  └──────────────────────────────────────────────┘          │
│                                   ↓                         │
│                            增强后的batch                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 离线增强流程（预生成）                                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  原始数据集 → offline_augmentation.py                      │
│                   ↓                                         │
│  对每个样本生成N个增强版本（默认N=5）                         │
│                   ↓                                         │
│  保存到磁盘 (data/BraTS2023_augmented/)                     │
│                   ↓                                         │
│  训练时直接加载增强数据（无需实时变换）                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Risks / Trade-offs

| Risk | 概率 | 影响 | 缓解措施 |
|------|------|------|----------|
| 弹性形变破坏标签连续性 | 中 | 中 | 使用阶跃插值(`order=0`)处理标签 |
| 肿瘤区域检测失败 | 低 | 低 | 使用`any(label>0)`合并所有类别 |
| 离线增强占用大量磁盘 | 高 | 中 | 提供在线/离线两种模式 |
| 增强过度导致训练困难 | 中 | 中 | 提供多级预设（basic/standard/aggressive） |
| Mac上CPU计算慢 | 中 | 低 | 可选使用更小sigma参数 |

## Migration Plan

**无需迁移** - 这是新增功能，不破坏现有代码。

**向后兼容**:
```python
# 现有代码继续工作
from src.data.transforms import get_train_transforms
transform = get_train_transforms(p=0.5)  # 仍然有效

# 新代码使用增强功能
from src.data.transforms import load_from_config
transform = load_from_config("aggressive")  # 新功能
```

## Open Questions

### Q1: 弹性形变的参数范围？

**论文参考**:
- 肿瘤alpha: 2000（激进）
- 脑组织alpha: 500（轻微）
- sigma: 15-25（控制平滑度）

**可配置范围**:
```yaml
elastic:
  alpha_range: [200, 2000]   # 根据数据集调整
  sigma_range: [10, 30]
```

### Q2: 离线增强的倍数？

**论文使用**: 5倍（60样本 → 300样本）

**推荐**:
- 快速验证: 2-3倍
- 标准训练: 5倍
- 数据极小: 10倍

### Q3: 是否需要实现Affine变换？

**论文包含**: Affine是TorchIO的一部分（旋转、缩放、平移）

**当前状态**: 项目已有`RandomRotation`

**决策**: **暂不实现** - 保持简单，现有增强已足够。如果后续需要，可添加`RandomAffine`类。

## Performance Considerations

### 计算开销

| 操作 | CPU时间 (128³) | GPU时间 | 备注 |
|------|----------------|---------|------|
| Flip | ~1ms | ~0.1ms | 极快 |
| Rotation | ~5ms | ~0.5ms | 快 |
| Elastic (scipy) | ~50-100ms | ~10ms | 中等 |
| Label-Mask Elastic | ~100-200ms | ~20ms | 较慢 |

**优化建议**:
- 离线增强：预先计算，训练时直接加载
- 在线增强：仅在训练时应用，验证时禁用
- 多进程：`num_workers>0`时在worker中并行执行

### 磁盘空间

```
原始数据集（假设100个cases）:
- 每个case ~200MB (4模态 + label)
- 总计: ~20GB

离线增强（5倍）:
- 增强后: ~100GB
- 需要确保足够磁盘空间
```

## Testing Strategy

### 单元测试
```python
def test_label_mask_elastic():
    """测试Label-Mask弹性形变"""
    image = torch.randn(4, 128, 128, 128)
    label = torch.zeros(128, 128, 128)
    label[50:70, 50:70, 50:70] = 1  # 模拟肿瘤

    transform = LabelMaskElastic(tumor_alpha=2000, brain_alpha=500)
    aug_image, aug_label = transform(image, label)

    # 验证
    assert aug_image.shape == image.shape
    assert aug_label.shape == label.shape
    assert aug_label.max() <= 3  # 标签值未超出范围
```

### 对比实验
```python
# 实验1: 标准增强 vs 分割感知增强
# 实验2: 不同alpha参数的影响
# 实验3: 离线 vs 在线增强性能
```

## Implementation Phases

**Phase 1: 基础弹性形变** (1-2天)
- 实现`RandomElastic`类
- 单元测试

**Phase 2: Label-Mask Transform** (2-3天)
- 实现`LabelMaskElastic`类
- 可视化验证效果

**Phase 3: 离线增强Pipeline** (1-2天)
- 实现`offline_augmentation.py`
- 支持生成增强数据集

**Phase 4: 配置化** (1天)
- 实现`load_from_config`
- 创建YAML配置文件

**Phase 5: 对比实验** (2-3天)
- 实现对比脚本
- 运行实验并记录结果

**总计**: 7-11天
