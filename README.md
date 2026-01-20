# CCEXP - 3D Brain Tumor Segmentation

**Lightweight 3D Brain Tumor Segmentation with Dynamic Data Augmentation**


## 项目概述

本项目旨在开发一个兼具**高精度、高效率、强泛化能力**的轻量化3D脑肿瘤分割深度学习框架，用于MRI脑肿瘤图像的自动分割。

### 研究目标

- **精度**: Dice WT > 0.90 on BraTS 2023
- **效率**: 参数量 < 3.5M，推理时间 < 0.5s
- **泛化**: 通过动态数据增强提升鲁棒性

### 三阶段开发策略

| 阶段 | 硬件 | 目的 |
|------|------|------|
| 1️⃣ Mac M3Pro | 流程验证 | 数据加载、模型架构验证 |
| 2️⃣ RTX 3080 | 中等验证 | CUDA兼容性测试 |
| 3️⃣ A100/3090 | 完整训练 | 获得有竞争力的结果 |

## 当前状态

**MVP Baseline 已完成** ✅

- [x] 3D U-Net模型实现 (22.6M参数)
- [x] BraTS2023数据加载器 (1251样本)
- [x] 训练和评估流程
- [x] Mac流程验证 (MPS加速)
- [x] **BraTS2023真实数据训练完成 (1 epoch)**

### 已验证功能

| 功能 | 状态 |
|------|------|
| 模型前向传播 | ✅ 通过 |
| 损失计算 | ✅ 通过 |
| MPS加速 | ✅ 通过 |
| 端到端训练 | ✅ 通过 |
| 真实数据训练 | ✅ 完成 (Dice WT: 0.62) |

### 训练结果

| 指标 | 训练集 | 验证集 |
|------|--------|--------|
| Loss | 0.8119 | 0.8737 |
| Dice WT | - | 0.6195 |
| Dice Mean | 0.2950 | 0.2461 |

详见:
- [experiments/results/training_report.md](experiments/results/training_report.md)
- [experiments/results/baseline_performance.md](experiments/results/baseline_performance.md)

## 项目结构

```
ccexp/
├── src/                    # 源代码
│   ├── models/            # 模型架构
│   ├── data/              # 数据加载
│   ├── training/          # 训练逻辑
│   ├── metrics/           # 评估指标
│   └── utils/             # 工具函数
├── scripts/               # 训练/评估脚本
├── experiments/           # 配置和结果
│   ├── configs/           # 超参数配置
│   └── results/           # 实验结果
├── tests/                 # 测试代码
├── docs/                  # 文档
├── openspec/              # OpenSpec规范
└── 开题报告/               # 论文相关文档
```

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ (GPU训练)
- [uv](https://github.com/astral-sh/uv) 包管理器

### 安装

```bash
# 安装uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 安装依赖
uv sync

# 安装开发依赖
uv sync --all-extras
```

### 数据准备

```bash
# BraTS 2023 数据集
# 已下载到: /Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip
# 解压到: data/BraTS2023/
unzip ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip -d data/
```

### 训练

```bash
# 1. 快速验证（使用合成数据）
uv run python scripts/verify_training.py

# 2. 真实数据训练（需要BraTS2023数据集）
uv run python scripts/train.py
```

### 评估

```bash
uv run python scripts/evaluate.py --checkpoint experiments/checkpoints/best.ckpt
```

## 代码规范

项目使用以下工具确保代码质量：

```bash
# 代码格式化
uv run black .
uv run isort .

# 代码检查
uv run ruff check .

# 运行测试
uv run pytest
```

## 配置文件

- `pyproject.toml` - 项目依赖和工具配置
- `experiments/configs/mvp.yaml` - MVP训练配置
- `experiments/configs/mvp-mac.yaml` - Mac专用配置
- `experiments/configs/mvp-cuda.yaml` - GPU专用配置

## 实验追踪

使用TensorBoard追踪训练进度：

```bash
# 启动TensorBoard
uv run tensorboard --logdir experiments/logs

# 浏览器访问
http://localhost:6006
```

## 评估指标

| 指标 | 说明 | 目标 |
|------|------|------|
| Dice WT | 全肿瘤重叠度 | > 0.90 |
| Dice TC | 肿瘤核心重叠度 | > 0.86 |
| Dice ET | 增强肿瘤重叠度 | > 0.82 |
| HD95 WT | 全肿瘤边界误差 | < 5mm |

## 开源参考

本项目基于以下开源工作：

- [LIU-Net](https://github.com/rehanrazaa/LIU-Net-Lightweight_Inception_U-Net_Brain_Tumor_Segmentation_BraTS2021)
- [SegMamba](https://github.com/ge-xing/SegMamba)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)

## 许可证

MIT License
