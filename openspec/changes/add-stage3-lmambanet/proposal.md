# Change: L-MambaNet Stage 3 - TriOrientedMamba + AGFM

## Why

Stage 2模型使用BidirectionalMamba作为bottleneck，但仅从前向和后向两个方向扫描序列，无法充分捕获3D医学图像的空间上下文。借鉴exp项目的优秀实现，引入TriOrientedMamba（三向扫描）和AGFM（自适应门控融合）模块，预期将Dice分数从0.82-0.87提升至0.88-0.92。

### 核心改进

1. **TriOrientedMamba**: 从D轴、H轴、W轴三个方向扫描3D体积，捕获更全面的全局依赖
2. **AGFM (Adaptive Gated Fusion)**: 自适应融合CNN局部特征和Mamba全局特征
3. **MONAI Baseline**: 添加SegResNet作为医学图像分割的标准baseline

### 性能预期

| 模型 | 参数量 | Dice WT | 说明 |
|------|--------|---------|------|
| SegResNet | ~2.5M | 0.75-0.80 | MONAI baseline |
| LMambaNet Stage2 | ~11.3M | 0.82-0.87 | BidirectionalMamba |
| **LMambaNet Stage3** | **~3.25M** | **0.88-0.92** | TriOrientedMamba + AGFM |

## What Changes

- **添加**: MONAI依赖 (`monai>=1.5.0`)
- **添加**: `src/models/baseline_monai.py` - MONAI SegResNet封装
- **添加**: `src/models/tri_oriented_mamba.py` - 三向扫描Mamba模块
- **添加**: `src/models/agfm.py` - 自适应门控融合模块
- **添加**: `src/models/lmambanet_stage3.py` - 完整Stage3模型
- **添加**: `scripts/train_lmambanet_stage3.py` - Stage3训练脚本
- **修改**: `src/models/__init__.py` - 导出新模型

**关键特性**:
- 自适应fallback: Mac环境使用卷积模拟，GPU环境使用mamba-ssm加速
- AGFM可选: 通过`--no-agfm`关闭，节省1.33M参数
- 轻量化: 3.25M参数，比baseline小6.9倍

## Impact

- **影响的规范**:
  - `lmambanet-model` - 新增Stage 3模型定义

- **影响的代码**:
  - `src/models/baseline_monai.py` - 新建
  - `src/models/tri_oriented_mamba.py` - 新建
  - `src/models/agfm.py` - 新建
  - `src/models/lmambanet_stage3.py` - 新建
  - `scripts/train_lmambanet_stage3.py` - 新建
  - `pyproject.toml` - 添加monai依赖
  - `src/models/__init__.py` - 更新导出

- **数据依赖**: 无变化，继续使用BraTS2023数据集

- **环境依赖**:
  - 新增: `monai>=1.5.0` (医学图像库)
  - 可选: `mamba-ssm>=1.0.0` (Linux GPU only)

- **后续工作**:
  - 在GPU服务器上进行完整训练验证性能提升
  - 消融实验分析TriOrientedMamba和AGFM的独立贡献
  - 与其他SOTA方法对比

## Platform Compatibility

Stage 3保持跨平台兼容性：
- **Mac开发**: 使用卷积fallback版本，验证流程
- **Linux GPU**: 使用mamba-ssm加速版本，完整训练
- **参数量**: 3.25M (Mac) / 3.25M (GPU) - 架构一致
