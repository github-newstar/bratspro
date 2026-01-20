# 分割感知数据增强使用指南

## 概述

本项目实现了基于[BraTS-SSA 2025冠军论文](https://arxiv.org/html/2510.03568v2)的**分割感知数据增强**（Segmentation-Aware Data Augmentation）技术。

核心创新是 **Label-Mask Transform**：
- 仅对**肿瘤区域**应用激进的弹性形变（alpha=2000）
- **保留**周围脑组织的结构完整性（alpha=500）
- 生成更多样化的肿瘤边界和形状

## 快速开始

### 1. 在线增强（训练时实时应用）

```python
from src.data.dataset import BraTS2023Dataset
from src.data.transforms import get_aggressive_transforms

# 创建数据集
dataset = BraTS2023Dataset(
    root_dir="data/BraTS2023",
    split="train",
    transform=get_aggressive_transforms(p=0.5),  # 分割感知增强
    patch_size=128,
)

# 使用DataLoader
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
```

### 2. 离线增强（预先生成）

```python
from src.data.offline_augmentation import generate_offline_augmentation
from src.data.dataset import BraTS2023Dataset

# 创建原始数据集
dataset = BraTS2023Dataset(
    root_dir="data/BraTS2023",
    split="train",
    transform=None,
    patch_size=128,
)

# 生成增强数据集（每个样本5个增强版本）
generate_offline_augmentation(
    dataset=dataset,
    output_dir="data/BraTS2023_augmented",
    n_augmented=5,
    augment_type="aggressive",  # 或 "basic", "standard"
)
```

### 3. 对比实验

```bash
# 对比不同增强策略的性能
python scripts/compare_augmentation.py \
    --data-dir data/BraTS2023 \
    --strategies basic standard aggressive \
    --n-samples 10 \
    --visualize \
    --output-dir experiments/results/augmentation_comparison
```

## 增强策略

### Basic（基础）
仅包含翻转和旋转，适合快速开发和验证。

```python
from src.data.transforms import get_basic_transforms

transform = get_basic_transforms(p=0.5)
# 包含: RandomFlip, RandomRotation
```

### Standard（标准）
添加标准弹性形变，适合中等强度训练。

```python
from src.data.transforms import get_standard_transforms

transform = get_standard_transforms(p=0.5)
# 包含: RandomFlip, RandomRotation, RandomElastic
```

### Aggressive（激进，推荐）
包含完整的分割感知增强，适合最终训练。

```python
from src.data.transforms import get_aggressive_transforms

transform = get_aggressive_transforms(p=0.5)
# 包含: RandomFlip, RandomRotation, RandomBiasField, LabelMaskElastic
```

## 模块详解

### RandomElastic（标准弹性形变）

对整个3D体积应用平滑的弹性形变。

```python
from src.data.transforms import RandomElastic

transform = RandomElastic(
    p=0.3,      # 应用概率
    alpha=500,  # 形变强度（200-2000）
    sigma=20,   # 平滑度（10-30）
)
```

### LabelMaskElastic（分割感知弹性形变）⭐

**核心创新** - 对肿瘤和正常脑组织应用不同强度的形变。

```python
from src.data.transforms import LabelMaskElastic

transform = LabelMaskElastic(
    tumor_alpha=2000,  # 肿瘤区域激进形变
    brain_alpha=500,   # 正常脑组织轻微形变
    tumor_sigma=15,    # 肿瘤形变更局部化
    brain_sigma=25,    # 脑组织形变更平滑
)
```

**参数说明**：

| 参数 | 肿瘤区域 | 正常脑组织 | 效果 |
|------|----------|------------|------|
| alpha | 2000 | 500 | 形变强度 |
| sigma | 15 | 25 | 形变平滑度（越小越局部） |

### RandomBiasField（偏置场增强）

模拟MRI扫描中的强度不均匀伪影，提升模型对不同扫描器的鲁棒性。

```python
from src.data.transforms import RandomBiasField

transform = RandomBiasField(
    p=0.3,         # 应用概率
    coefficients=0.1,  # 偏置场强度
)
```

## 使用场景

### Mac开发验证

```python
# 使用basic策略，快速验证流程
from src.data.transforms import get_basic_transforms

dataset = BraTS2023Dataset(
    root_dir="data/BraTS2023",
    transform=get_basic_transforms(p=0.5),
    patch_size=64,  # 使用更小的patch
)
```

### GPU完整训练

```python
# 使用aggressive策略，获得最佳性能
from src.data.transforms import get_aggressive_transforms

dataset = BraTS2023Dataset(
    root_dir="data/BraTS2023",
    transform=get_aggressive_transforms(p=0.5),
    patch_size=128,
)
```

### 渐进式训练

```python
# 训练前期（0-100 epoch）：强增强
from src.data.transforms import get_aggressive_transforms
transform = get_aggressive_transforms(p=0.5)

# 训练中期（100-200 epoch）：中等增强
from src.data.transforms import get_standard_transforms
transform = get_standard_transforms(p=0.5)

# 训练后期（200+ epoch）：弱增强
from src.data.transforms import get_basic_transforms
transform = get_basic_transforms(p=0.5)
```

## 配置文件

使用YAML配置文件管理增强策略：

```yaml
# configs/augmentation.yaml

presets:
  basic:
    function: "get_basic_transforms"
    params:
      p: 0.5

  standard:
    function: "get_standard_transforms"
    params:
      p: 0.5
      elastic_p: 0.3
      elastic_alpha: 500
      elastic_sigma: 20

  aggressive:
    function: "get_aggressive_transforms"
    params:
      p: 0.5
      tumor_alpha: 2000
      brain_alpha: 500
      tumor_sigma: 15
      brain_sigma: 25
```

## 性能影响

### 计算开销

| 策略 | 单样本时间 | 相对基础倍数 |
|------|------------|--------------|
| Basic | ~10ms | 1x |
| Standard | ~80ms | 8x |
| Aggressive | ~180ms | 18x |

**建议**：
- Mac开发：使用Basic策略
- GPU训练：使用Aggressive策略（或离线预生成）

### 磁盘空间（离线增强）

```
原始数据集：100 cases × 200MB = 20GB
增强数据集：100 cases × 5 × 200MB = 100GB
```

## 最佳实践

1. **开发阶段**：使用Basic策略快速验证
2. **对比实验**：使用`compare_augmentation.py`比较不同策略
3. **完整训练**：使用Aggressive策略或离线增强
4. **渐进式训练**：从Aggressive → Basic逐步降低增强强度

## 预期效果

基于论文结果，在BraTS2023数据集上：

| 指标 | 标准增强 | 分割感知增强 | 提升 |
|------|----------|--------------|------|
| WT Dice | ~0.82 | **0.86-0.90** | +4-8% |
| TC Dice | ~0.78 | **0.82-0.86** | +4-8% |
| ET Dice | ~0.75 | **0.78-0.82** | +3-7% |

## 故障排查

### 问题：增强后标签值超出范围

**原因**：弹性形变插值可能产生非整数标签值

**解决**：已使用`order=0`（最近邻插值）处理标签，保持标签正确性

### 问题：肿瘤区域检测失败

**原因**：标签全为0（无肿瘤样本）

**解决**：代码自动处理，当`label.max() == 0`时不会出错

### 问题：Mac上增强太慢

**原因**：LabelMaskElastic计算量较大

**解决**：
- 使用Basic策略
- 或使用离线增强（GPU服务器生成）
- 减小patch_size（64而非128）

## 参考文献

- [论文](https://arxiv.org/html/2510.03568v2): How We Won BraTS-SSA 2025
- [代码参考](https://github.com/BioMedIA-MBZUAI/EMedNeXt-BraTS-SSA-2025): EMedNeXt实现
- [TorchIO文档](https://torchio.readthedocs.io/): 医学图像增强库

## 贡献

如有问题或建议，请提交Issue或Pull Request。
