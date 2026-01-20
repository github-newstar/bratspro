# Change: On-the-Fly 数据增强框架

## Why

当前项目的数据增强采用**离线预生成**模式（`add-segmentation-aware-augmentation`），需要5倍磁盘空间且缺乏训练时的动态变化。根据 [BraTS 2025 Task 1 冠军论文](https://arxiv.org/abs/2509.24973)，**on-the-fly 数据增强**可以：

1. **零额外存储开销** - 训练时动态生成，无需预存储
2. **更高数据多样性** - 每个 epoch 看到不同的增强版本
3. **专门针对小肿瘤优化** - 通过标签缩放和类别适配提升小病灶敏感性

论文核心创新：
- **Label Modifier**: 以 p=0.7 概率适配肿瘤类别（SNFH→ET, ET→NETC）
- **Label Scaling**: 缩放肿瘤区域（0.1-0.8倍）以增强小肿瘤检测
- **Multi-tumor Insertion**: 以 p=0.4 概率在同一样本中插入多个肿瘤（最多2个）

## What Changes

### 新增功能

1. **OnTheFlyAugmentor 类**
   - 可插拔的增强器接口，集成到 `Dataset.__getitem__`
   - 支持概率性增强（每次 `__getitem__` 调用时随机应用）
   - 无 GAN 依赖（先实现几何变换，GAN 可选后续添加）

2. **LabelScaling Transform**
   - 缩放肿瘤标签区域（scale_range: 0.1-0.8）
   - 对应缩放图像中的肿瘤区域强度
   - 保持周围组织不变

3. **ClassAdaptation Transform**
   - 以配置概率（默认 p=0.7）随机改变肿瘤子类标签
   - 支持的适配：SNFH(2)→ET(3), ET(3)→NETC(1)
   - 提升模型对类别边界的泛化能力

4. **MultiTumorInsertion Transform**
   - 从数据集中随机选取另一个样本的肿瘤区域
   - 以配置概率（默认 p=0.4）插入到当前样本的非肿瘤区域
   - 最多插入 max_tumors=2 个额外肿瘤

5. **配置扩展**
   - 扩展 `configs/augmentation.yaml` 支持 on-the-fly 模式
   - 新增 `onthefly` 预设策略

### 代码变更

| 文件 | 操作 | 说明 |
|------|------|------|
| `src/data/transforms.py` | 修改 | 添加 LabelScaling, ClassAdaptation 类 |
| `src/data/onthefly_augmentation.py` | 新增 | OnTheFlyAugmentor, MultiTumorInsertion |
| `src/data/dataset.py` | 修改 | 集成 OnTheFlyAugmentor 到 BraTS2023Dataset |
| `configs/augmentation.yaml` | 修改 | 添加 onthefly 预设配置 |
| `scripts/train_onthefly.py` | 新增 | On-the-fly 增强训练脚本 |

### 不涉及的部分

- **不依赖 GAN** - 使用几何变换，避免 GliGAN 等复杂依赖
- **不修改模型架构** - 仅影响数据管道
- **不破坏现有功能** - 离线增强仍可用

## Impact

### 影响的规范

- **`data-augmentation`** (修改) - 扩展支持 on-the-fly 模式

### 影响的代码

**直接修改**:
- `src/data/transforms.py` - 添加新 transform 类
- `src/data/dataset.py` - 集成动态增强器

**新增文件**:
- `src/data/onthefly_augmentation.py`
- `scripts/train_onthefly.py`

**间接影响**:
- 训练脚本可选择使用 on-the-fly 增强

### 环境依赖

**无新增依赖** - 使用现有的 numpy, scipy, torch

### 预期效果

基于论文结果（BraTS 2025 Task 1 第一名）：

| 方法 | Lesion-wise Dice | 排名 |
|------|------------------|------|
| Baseline nnU-Net | 0.72 | - |
| + On-the-fly Aug | **0.78** | **1st** |

**保守估计**：在 BraTS2023 上预期 Dice 提升 **3-5%**，特别是对小肿瘤的检测率显著提升。

---

## References

- **论文**: [On-the-Fly Data Augmentation for Brain Lesion Segmentation](https://arxiv.org/abs/2509.24973)
- **竞赛**: BraTS 2025 Challenge Task 1 - 冠军方案
- **作者**: Ishika Jain et al. (imec & UAntwerp)
