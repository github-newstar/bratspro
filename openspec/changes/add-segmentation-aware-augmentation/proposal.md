# Change: 分割感知数据增强模块

## Why

当前项目使用基础的几何数据增强（翻转、旋转），这对提升模型泛化能力有限。根据[BraTS-SSA 2025冠军论文](https://arxiv.org/html/2510.03568v2)，**分割感知的数据增强**（Segmentation-Aware Data Augmentation）可以显著提升脑肿瘤分割性能，特别是在数据量有限的情况下。

该论文的核心创新是 **Label-Mask Transform**：
- 仅对**肿瘤区域**应用激进的弹性形变
- **保留**周围脑组织的结构完整性
- 生成更多样化的肿瘤边界和形状

这比传统的全脑增强更有效，因为它：
1. **增强肿瘤边界多样性** - 模型学习到更多肿瘤形态变化
2. **保持解剖学合理性** - 正常脑组织结构不被破坏
3. **提升小样本性能** - 在有限数据上获得更好的泛化

## What Changes

### 新增功能

1. **Label-Mask Transform**
   - 检测肿瘤区域（任意标签>0的体素）
   - 对肿瘤区域应用激进弹性形变（alpha=2000）
   - 对正常脑组织应用轻微形变（alpha=500）
   - 同步变换图像和标签，保持一致性

2. **离线数据增强Pipeline**
   - 支持离线生成增强数据集
   - 可配置每个样本的增强倍数（默认5倍）
   - 链式组合多种变换：affine → flip → bias_field → elastic → label_mask

3. **配置化增强策略**
   - 支持通过YAML配置选择增强模式
   - 提供`basic`、`standard`、`aggressive`三种预设
   - 可按训练阶段动态调整增强强度（早期强、后期弱）

4. **对比实验脚本**
   - 对比标准增强 vs 分割感知增强
   - 记录Dice、HD95等指标差异
   - 可视化增强效果

### 代码变更

| 文件 | 操作 | 说明 |
|------|------|------|
| `src/data/transforms.py` | 修改 | 添加LabelMaskElasticTransform类 |
| `src/data/transforms.py` | 修改 | 添加Affine、BiasField等增强 |
| `src/data/offline_augmentation.py` | 新增 | 离线数据增强pipeline |
| `scripts/compare_augmentation.py` | 新增 | 增强效果对比实验 |
| `configs/augmentation.yaml` | 新增 | 增强策略配置文件 |

### 不涉及的部分

- **不修改**模型架构
- **不修改**训练流程（仅替换transforms）
- **不修改**数据集加载器（保持接口兼容）

## Impact

### 影响的规范

- **`data-augmentation`** (新增) - 分割感知数据增强能力
- **`brats-dataset`** (修改) - 支持离线增强数据集

### 影响的代码

**直接修改**:
- `src/data/transforms.py` - 扩展增强类集合
- `src/data/dataset.py` - 添加离线增强数据集类

**新增文件**:
- `src/data/offline_augmentation.py`
- `scripts/compare_augmentation.py`
- `configs/augmentation.yaml`

**间接影响**:
- `scripts/train*.py` - 可选使用新的增强配置
- `experiments/` - 新增增强对比实验结果

### 环境依赖

**新增Python包**:
```toml
# 可选（仅用于高级增强）
scipy = ">=1.10.0"  # 用于弹性形变
```

**计算资源**:
- 离线增强需要额外磁盘空间（约5倍原始数据集）
- 弹性形变计算开销中等（可用CPU并行）

### 预期效果

基于论文结果：

| 指标 | 标准增强 | 分割感知增强 | 提升 |
|------|----------|--------------|------|
| WT Dice | 0.823 | **0.912** | +0.089 |
| TC Dice | 0.770 | 0.835 | +0.065 |
| ET Dice | 0.835 | 0.870 | +0.035 |
| 平均NSD | 0.809 | **0.815** | +0.006 |

**保守估计**：在BraTS2023数据集上，预期**平均Dice提升2-5%**。

---

## References

- **论文**: [How We Won BraTS-SSA 2025: Segmentation-Aware Data Augmentation](https://arxiv.org/html/2510.03568v2)
- **代码参考**: [EMedNeXt-BraTS-SSA-2025](https://github.com/BioMedIA-MBZUAI/EMedNeXt-BraTS-SSA-2025)
- **TorchIO文档**: [https://torchio.readthedocs.io/](https://torchio.readthedocs.io/)（医学图像增强库）
