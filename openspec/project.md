# Project Context

## Purpose
开发一个兼具**高精度、高效率、强泛化能力**的轻量化3D脑肿瘤分割深度学习框架，用于MRI脑肿瘤图像的自动分割。这是湖北大学电子信息专业硕士学位论文研究项目，目标是在保持临床可用性能的同时，将模型参数量控制在300万左右，实现真实的临床部署可能。

### 三阶段开发策略
1. **Mac M1/M2** - 流程验证（数据加载、模型架构、训练循环）
2. **Linux 3080** - 中等验证（CUDA兼容性、小批量训练）
3. **A100/3090云服务器** - 完整训练（获得有竞争力的结果）

### 当前开发状态
- ✅ **阶段1完成** - Mac上流程验证通过，所有模块可用
- 🔄 **阶段2进行中** - 准备迁移到GPU进行完整训练
- 📋 **阶段3规划中** - A100/3090云服务器训练配置

## Tech Stack

### 核心框架
- **Python 3.10+** - 主要开发语言
- **PyTorch 2.0+** - 深度学习框架
- **PyTorch Lightning 2.0+** - 训练循环抽象
- **mamba-ssm** - Mamba状态空间模型实现（可选，仅Linux GPU）

### 医学图像处理
- **Nibabel 5.0+** - NIfTI医学图像格式读取
- **SimpleITK 2.0+** - 医学图像预处理与增强
- **MONAI 1.5+** - 医学图像分割工具库
- **Torchio** - 3D医学图像数据增强（备选）

### 实验与评估
- **NumPy 1.24+ / SciPy 1.10+** - 数值计算
- **Pandas 2.0+** - 实验结果记录与分析
- **Matplotlib 3.7+ / seaborn 0.12+** - 可视化
- **tensorboard 2.12+** - 训练监控
- **einops 0.6+** - 张量操作，用于Mamba序列处理

### 开发工具
- **uv** - 依赖管理（替代pip/poetry）
- **pytest 7.4+** - 单元测试
- **black 23.0+ / isort 5.12+** - 代码格式化
- **ruff 0.1+** - 快速代码检查
- **pre-commit 3.5+** - Git提交钩子

### 数据集
- **BraTS 2023** - 主要数据集（本地已下载）
  - 位置: `/Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
  - 解压至: `data/BraTS2023/`

## Project Conventions

### Code Style
- **命名规范**:
  - 模块/文件: `snake_case.py` (e.g., `didc.py`, `drbd_mamba.py`)
  - 类: `PascalCase` (e.g., `DIDCModule`, `DRBDMamba`, `AGFM`)
  - 函数/变量: `snake_case` (e.g., `forward_pass`, `learning_rate`)
  - 常量: `UPPER_SNAKE_CASE` (e.g., `BATCH_SIZE`, `LEARNING_RATE`)

- **导入顺序**: 1) 标准库, 2) 第三方库, 3) 本地模块
  ```python
  # 标准库
  import os
  from pathlib import Path
  from typing import Any, Dict

  # 第三方库
  import torch
  import torch.nn as nn
  from einops import rearrange

  # 本地模块
  from src.models.didc import DIDCModule
  from src.models.drbd_mamba import DRBDMamba
  from src.utils.metrics import dice_score
  ```

- **类型注解**: 所有公开函数必须添加类型注解
  ```python
  def compute_dice(pred: torch.Tensor, target: torch.Tensor) -> float:
      """计算Dice系数"""
      ...
  ```

- **文档字符串**: 使用Google风格
  ```python
  def forward(self, x: torch.Tensor) -> torch.Tensor:
      """
      前向传播.

      Args:
          x: 输入张量，形状 (B, C, D, H, W)

      Returns:
          输出张量，形状与输入相同
      """
      ...
  ```

### Architecture Patterns

#### 目录结构
```
ccexp/
├── src/
│   ├── models/              # 模型架构定义
│   │   ├── modular_unet3d.py     # 模块化U-Net框架 ⭐
│   │   ├── didc.py              # DIDC轻量级模块
│   │   ├── drbd_mamba.py        # DRBD方向感知Mamba
│   │   ├── tri_oriented_mamba.py # 三向扫描Mamba
│   │   ├── agfm.py              # 自适应门控融合
│   │   ├── umamba_bottleneck.py # U-Mamba瓶颈层
│   │   ├── lmambanet_stage2.py  # Stage2: 双向Mamba
│   │   ├── lmambanet_stage3.py  # Stage3: 三向+AGFM
│   │   ├── baseline_monai.py    # MONAI SegResNet baseline
│   │   └── ...
│   ├── data/                # 数据加载与处理
│   │   ├── dataset.py          # BraTS数据集
│   │   └── transforms.py       # 数据增强
│   ├── training/            # 训练逻辑
│   │   ├── trainer.py         # Lightning训练器
│   │   └── losses.py          # 损失函数
│   ├── metrics/             # 评估指标
│   │   ├── dice.py            # Dice系数
│   │   └── hausdorff.py       # HD95距离
│   └── utils/               # 工具函数
│       ├── checkpoint.py     # 模型保存/加载
│       └── visualization.py  # 可视化
├── configs/                 # 训练配置 ⭐
│   ├── train_production.yaml  # 生产环境配置
│   └── train_braTS_full.yaml  # BraTS完整训练配置
├── scripts/                 # 训练/评估脚本
│   ├── train.py               # 通用训练脚本
│   ├── train_mamba_comparison.py  # Mamba模型对比
│   ├── train_modular_comparison.py # 模块对比
│   ├── evaluate.py            # 评估脚本
│   └── visualize_*.py         # 可视化脚本
├── experiments/             # 实验结果
│   ├── checkpoints/          # 模型检查点
│   ├── configs/             # 实验配置存档
│   ├── results/             # 实验结果记录
│   └── figures/             # 可视化图表
├── tests/                   # 单元测试
├── docs/                    # 文档
│   ├── normalization_analysis.md         # 归一化分析
│   └── normalization_training_comparison.md # 训练对比
└── openspec/                # 项目规范与变更提案
```

#### 模块设计原则
- **单一职责**: 每个模块只负责一个明确的功能
- **可组合性**: 模块之间通过标准接口组合（ModuleFactory模式）
- **可测试性**: 每个模块可独立测试
- **模块化架构**: 支持Encoder/Bottleneck/Skip/Decoder灵活组合

#### 当前可用模块

**编码器 (Encoder)**:
- `StandardConvEncoder` - 标准卷积编码器
- `DIDCEncoder` - DIDC轻量级编码器

**解码器 (Decoder)**:
- `StandardConvDecoder` - 标准卷积解码器
- `DIDCDecoder` - DIDC轻量级解码器

**瓶颈层 (Bottleneck)** - 核心可变部分:
- `StandardConvBottleneck` - 纯CNN baseline
- `BidirectionalMambaBottleneck` - 双向Mamba (Stage2)
- `TriOrientedMambaBottleneck` - 三向扫描Mamba (Stage3)
- `DRBDMambaBottleneck` - 方向感知Mamba (3/6方向可配置)

**跳跃连接 (Skip)**:
- `DirectSkip` - 直接拼接
- `AGFMSkip` - 自适应门控融合

#### 模型组合树

```
ModularUNet3D
    │
    ├── Encoder → DIDCEncoder (轻量级)
    │
    ├── Bottleneck (核心可变!)
    │   ├── Standard Conv           → Exp1: Baseline
    │   ├── Bidirectional Mamba     → Exp2: Stage2
    │   ├── TriOriented Mamba       → Exp3: Stage3
    │   └── DRBD Mamba (3/6方向)    → Exp4-5: DRBD variants
    │
    ├── Skip → Direct / AGFM
    │
    └── Decoder → DIDCDecoder (轻量级)
```

#### 模块工厂模式

```python
# 模块化配置示例
config = {
    'encoder': {'type': 'didc'},
    'bottleneck': {'type': 'drbd_mamba', 'num_directions': 6},
    'skip': {'type': 'agfm'},
    'decoder': {'type': 'didc'},
}

# 通过工厂创建
encoder = ModuleFactory.create_encoder(config['encoder'], ...)
bottleneck = ModuleFactory.create_bottleneck(config['bottleneck'], ...)
```

### Testing Strategy

#### 测试层次
1. **单元测试** (`tests/unit/`):
   - 每个模块的核心函数
   - 输入输出形状验证
   - 边界条件测试

2. **集成测试** (`tests/integration/`):
   - 完整的前向传播
   - 数据加载流程
   - 训练循环验证

3. **回归测试** (`tests/regression/`):
   - 固定随机种子的输出一致性
   - 模型性能基准

#### 测试覆盖目标
- 核心模型模块: >80% 覆盖率
- 关心工具函数: >90% 覆盖率

### Git Workflow

#### 分支策略
- `master` - 主分支，稳定代码
- `dev-*` - 开发分支 (如 `dev-didc`, `dev-agfm`)
- `exp-*` - 实验分支 (如 `exp-learning-rate`)

#### 提交信息规范
```
<type>(<scope>): <subject>

<body>

<footer>
```

**类型 (type)**:
- `feat`: 新功能
- `fix`: Bug修复
- `refactor`: 代码重构
- `docs`: 文档更新
- `test`: 测试相关
- `exp`: 实验性更改

**示例**:
```
feat(models): implement DRBD-Mamba with 6-directional scanning

- Add directional scan module (x, x_rev, y, y_rev, z, z_rev)
- Implement cross-direction attention with LayerNorm
- Support configurable number of directions (3/6)

Closes #1
```

#### Code Review要求
- 所有代码必须经过至少一次self-review
- 关键模块需要室友/导师review
- 通过所有测试和格式检查

## Domain Context

### 医学图像分割术语
- **WT (Whole Tumor)**: 全肿瘤区域
- **TC (Tumor Core)**: 肿瘤核心区域
- **ET (Enhancing Tumor)**: 增强肿瘤区域
- **Dice系数**: 分割重叠度指标 (0-1, 越高越好)
- **HD95**: 95%豪斯多夫距离，边界准确性指标 (mm, 越低越好)

### BraTS数据集规范
- **输入**: 4模态MRI (T1, T1c, T2, FLAIR)
- **分辨率**: 通常重采样到 1×1×1 mm³
- **输入尺寸**: 128×128×128 (patch-based) 或 64×64×64
- **输出**: 3类分割 (背景=0, WT=1, TC=2, ET=3)

### 模型效率指标
- **参数量 (Params)**: 目标 < 3.5M
- **FLOPs**: 目标 < 100G
- **推理时间**: 目标 < 0.5s/样本 (GPU)
- **显存占用**: 目标 < 12GB (训练)

### 归一化策略（重要设计决策）

**混合归一化架构**:
- **CNN层** → BatchNorm3d (3D卷积标准)
- **Attention层** → LayerNorm (Transformer标准)

**关键发现**:
- BatchNorm3d在batch_size=1时不稳定 (std≈0.03)
- LayerNorm对小batch稳定 (std≈1.0)
- 3D医学图像通常batch_size=1-2，LayerNorm更合适

**模块归一化分布**:
| 模块 | 归一化 | 理由 |
|------|--------|------|
| DIDCModule | BatchNorm3d | 3D卷积标准 |
| TriOrientedMamba (fallback) | BatchNorm3d | 深度可分离卷积 |
| **DRBDMamba** | **LayerNorm** ⭐ | Attention层 |
| AGFM | 继承自子模块 | 无直接归一化 |

详见: `docs/normalization_analysis.md`

## Important Constraints

### 资源限制（三阶段）
| 阶段 | 硬件 | 用途 | 限制 |
|------|------|------|------|
| 1️⃣ 开发 | Mac M1/M2 (16-32GB) | 流程验证 | MPS加速，低显存 |
| 2️⃣ 验证 | RTX 3080 (10GB) | CUDA兼容 | 中等batch size |
| 3️⃣ 训练 | A100/3090 (40/24GB) | 完整训练 | 大batch size |

- **训练时间**: 单次完整训练 < 48小时（云服务器）

### 性能目标
- **Dice指标** (BraTS 2023):
  - WT: > 0.90
  - TC: > 0.86
  - ET: > 0.82
- **HD95指标**:
  - WT: < 5mm
  - TC: < 7mm
  - ET: < 8mm

### 当前模型配置

| 实验ID | 配置 | 参数量 | 预期Dice | 特点 |
|--------|------|--------|----------|------|
| Exp1 | Standard+Standard+Direct+Standard | 0.8M | 0.75-0.78 | 纯CNN baseline |
| Exp2 | DIDC+Standard+Direct+DIDC | 1.1M | 0.78-0.82 | Stage1: 轻量 |
| Exp3 | DIDC+BiMamba+Direct+DIDC | 2.9M | 0.82-0.86 | Stage2: 双向 |
| Exp4 | DIDC+TriOri+Direct+DIDC | 2.6M | 0.84-0.88 | Stage3: 三向 |
| Exp5 | DIDC+TriOri+AGFM+DIDC | 2.6M | 0.86-0.90 | Stage3+融合 ⭐ |
| Exp6 | DIDC+DRBD-3+Direct+DIDC | 3.1M | 0.85-0.89 | 方向感知 |
| Exp7 | DIDC+DRBD-3+AGFM+DIDC | 3.1M | 0.87-0.91 | DRBD+融合 |
| Exp8 | DIDC+DRBD-6+Direct+DIDC | 3.6M | 0.87-0.91 | 完整6方向 |
| Exp9 | DIDC+DRBD-6+AGFM+DIDC | 3.6M | 0.89-0.93 | Stage4: 最强 ⭐⭐ |

### 学术约束
- 必须与Baseline模型 (3D U-Net, MONAI SegResNet等) 进行对比
- 必须进行消融实验验证各模块贡献
- 实验结果必须可复现 (固定随机种子)

### 临床部署约束
- 模型必须支持单样本推理 (不需要batch)
- 推理速度必须满足临床实时性要求
- 模型大小必须适合边缘设备部署

## External Dependencies

### PyPI包依赖
| 包名 | 版本要求 | 用途 |
|------|----------|------|
| torch | >=2.0 | 深度学习框架 |
| pytorch-lightning | >=2.0 | 训练框架 |
| nibabel | >=5.0 | NIfTI读取 |
| SimpleITK | >=2.0 | 医学图像处理 |
| monai | >=1.5 | 医学图像分割工具 |
| einops | >=0.6 | 张量操作 |
| tensorboard | >=2.12 | 训练监控 |
| numpy | >=1.24 | 数值计算 |
| scipy | >=1.10 | 科学计算 |
| pandas | >=2.0 | 数据分析 |
| matplotlib | >=3.7 | 可视化 |
| seaborn | >=0.12 | 统计可视化 |

### 可选依赖 (CUDA)
| 包名 | 版本要求 | 用途 |
|------|----------|------|
| mamba-ssm | >=1.0 | CUDA加速Mamba |
| causal-conv1d | >=1.0 | Mamba依赖 |

### 数据源
- **本地已下载**: `/Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
- **在线备份**: https://www.synapse.org/SYN5298622 (BraTS 2023)
- **参考数据**: https://www.med.upenn.edu/cbica/brats2021/data.html (BraTS 2021)

### 参考实现
- LIU-Net: https://github.com/rehanrazaa/LIU-Net-Lightweight_Inception_U-Net_Brain_Tumor_Segmentation_BraTS2021
- SegMamba: https://github.com/ge-xing/SegMamba
- nnU-Net: https://github.com/MIC-DKFZ/nnUNet
- Mamba: https://github.com/state-spaces/mamba

### 潜在风险依赖
- **mamba-ssm**: 需要CUDA环境，Mac上使用卷积fallback
  - **缓解措施**: 实现了TriOrientedMamba的fallback版本
  - **状态**: ✅ Mac兼容性已解决

## Key References

### 核心文献
1. Bibi K et al. (2025) - AI脑肿瘤分割综述
2. Shahid G e S et al. (2025) - LIU-Net轻量化架构
3. Gu & Dao (2023) - Mamba状态空间模型
4. Xing Z et al. (2024) - SegMamba (MICCAI)
5. Sun Y C et al. (2025) - IDC-MambaUNet
6. Jain I et al. (2025) - BraTS 2025冠军 (即时增强)
7. Isensee F et al. (2021) - nnU-Net自配置框架

详见: `开题报告/参考文献详细综述.md`

## Parallel Experiment Strategy

### 三阶段实验计划

**阶段1: 快速验证** (~30分钟)
- 目的: 用少量数据和epoch快速筛选方向
- 配置: subset=0.01, epochs=5, batch=1
- 实验: Exp1-3 (Baseline, Stage1, Stage2)

**阶段2: 中等规模** (~6小时)
- 目的: 用更多数据和epoch确定最优配置
- 配置: subset=0.1, epochs=50, batch=2
- 实验: Exp4-6 (Stage3 variants)

**阶段3: 完整训练** (~72小时)
- 目的: 全量数据训练最优模型
- 配置: full data, epochs=300, batch=2
- 实验: Exp7-9 (Final models)

### 推荐实验路径
```
快速验证 → 选择最优 → 完整训练
   ↓           ↓           ↓
 Exp1-3    →  Exp5     →  Exp9
(30分钟)     (2小时)     (24小时)
```

详见: `experiments/figures/module_combination_tree.png`

## Current Status

### 已完成
- ✅ 模块化U-Net框架实现
- ✅ 所有核心模块 (DIDC, DRBD, TriOriented, AGFM)
- ✅ Mac上训练流程验证
- ✅ 归一化策略分析与测试
- ✅ 模块组合可视化

### 进行中
- 🔄 GPU环境准备
- 🔄 完整数据集训练准备

### 待完成
- 📋 阶段2中等规模实验
- 📋 阶段3完整训练
- 📋 论文实验结果整理
