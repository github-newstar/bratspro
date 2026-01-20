# Design Document: MVP Baseline

## Context
这是项目的第一个可运行版本，采用**三阶段硬件策略**进行渐进式验证。MVP的价值在于：

1. **跨平台验证**: 证明代码可以在Mac(MPS)、Linux(CUDA)和云服务器上运行
2. **流程验证**: 在Mac上快速验证数据加载、模型架构、训练循环的正确性
3. **基础设施**: 为后续DIDC、Mamba、AGFM模块提供可复用基础

**利益相关者**: 研究生（开发者）、导师（审核者）

## Constraints
- **硬件环境**:
  - **当前**: Mac M3Pro (MPS加速，32GB统一内存)
  - **后续**: RTX 3080 Linux (10GB VRAM)
  - **最终**: A100/3090云服务器 (40-24GB VRAM)
- **数据集**:
  - 本地BraTS2023已下载: `/Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
  - 需要解压和组织数据结构
- **时间**: 1-2周完成MVP

## Goals / Non-Goals

### Goals
- ✅ 代码可在Mac上运行并完成前向传播（CPU或MPS）
- ✅ 数据加载流程可正确处理BraTS2023格式
- ✅ 训练循环可执行1个iteration（验证无bug）
- ✅ 使用uv管理依赖，支持跨平台迁移
- ✅ 代码结构清晰，易于在不同硬件间切换

### Non-Goals (MVP阶段)
- ❌ 不追求Mac上的训练性能（仅验证流程）
- ❌ 不在Mac上完成完整训练（使用云服务器）
- ❌ 不追求SOTA性能（这是后续优化的目标）
- ❌ 不实现复杂的损失函数或数据增强

## Decisions

### Decision 1: 使用uv替代pip/poetry
**理由**:
- uv比pip快10-100倍（Rust实现）
- 自动生成`uv.lock`确保依赖可复现
- 支持跨平台依赖管理（Mac/Linux的差异自动处理）
- 类似npm/yarn的体验，更现代

**实现**:
```bash
# 初始化项目
uv init(已完成)

# 添加依赖
uv add torch pytorch-lightning nibabel SimpleITK tensorboard

# 在不同平台安装（自动处理差异）
uv sync  # Mac
uv sync  # Linux - 自动使用CUDA版本的PyTorch
```

**替代方案**:
- pip: 速度慢，无锁文件
- poetry: 兼容性问题，速度较慢

### Decision 2: 三阶段硬件策略
**理由**:
- Mac方便快速迭代，但显存有限且训练慢
- 需要在NVIDIA GPU上验证CUDA兼容性
- 完整训练需要租用高性能GPU

**阶段划分**:

| 阶段 | 硬件 | 目的 | 验收标准 |
|------|------|------|----------|
| 1️⃣ Mac | M3pro + MPS | 验证流程 | 数据可加载、模型可前向传播 |
| 2️⃣ Linux | 3080 + CUDA | 中等验证 | 可训练小批量，验证CUDA兼容性 |
| 3️⃣ 云 | A100/3090 | 完整训练 | 获得有竞争力的Dice指标 |

### Decision 3: 设备自动检测与回退
**理由**:
- 代码需要在三种硬件上无缝运行
- 不应每次都手动修改代码切换设备

**实现**:
```python
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')
```

### Decision 4: BraTS2023替代BraTS2021
**理由**:
- 本地已有BraTS2023数据集
- BraTS2023是BraTS2021的升级版，格式类似
- 后续实验也需要在2023上验证

**差异处理**:
- 文件命名略有不同，但数据结构一致
- 标签格式相同（WT/TC/ET）
- 模态相同（T1, T1c, T2, FLAIR）

### Decision 5: 简化的3D U-Net架构（4层）
**理由**:
- 4层编码器-解码器平衡了性能和显存占用
- Mac上显存有限，4层可验证流程
- 最终在云服务器上可扩展到更深网络

**架构参数**:
```
输入: (4, 128, 128, 128) - 4模态MRI
编码器: [32, 64, 128, 256] 通道
瓶颈: 512 通道
解码器: [256, 128, 64, 32] 通道
输出: (3, 128, 128, 128) - WT/TC/ET分割
```

### Decision 6: 配置驱动的设备选择
**理由**:
- 不同环境可能需要不同配置（batch_size等）
- 不应硬编码设备参数

**实现**:
```yaml
# experiments/configs/mvp.yaml
device: auto  # auto/cpu/cuda/mps
batch_size: 2  # Mac: 2, GPU: 4-8
num_workers: 0  # Mac: 0, Linux: 4
```

### Decision 7: Docker容器化部署
**理由**:
- 云服务器环境各异，手动配置CUDA/PyTorch容易出错
- 不同GPU服务器需要相同的训练环境
- 需要快速在新服务器上开始训练

**实现**:
```dockerfile
# Dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# 安装Python 3.10
RUN apt-get update && apt-get install -y python3.10 python3-pip

# 安装uv
RUN pip install uv

# 复制项目文件
COPY . /app
WORKDIR /app

# 安装依赖
RUN uv sync

# 暴露TensorBoard端口
EXPOSE 6006

# 训练入口
CMD ["uv", "run", "python", "scripts/train.py"]
```

**docker-compose.yml**:
```yaml
version: '3.8'
services:
  training:
    build: .
    volumes:
      - ./data:/app/data
      - ./experiments:/app/experiments
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ports:
      - "6006:6006"  # TensorBoard
```

**Docker优势**:
| 传统部署 | Docker部署 |
|----------|------------|
| 手动安装CUDA/驱动 | 镜像已包含所有依赖 |
| Python版本冲突 | 容器内隔离环境 |
| 不同服务器配置不同 | 完全一致的运行环境 |
| 需要调试环境问题 | 开箱即用 |

**替代方案**:
- Conda环境: 较慢，仍需配置CUDA
- 虚拟机: 资源占用大，启动慢
- 手动配置: 易出错，难以复现

## Module Structure

```
src/
├── models/
│   └── unet3d.py          # 3D U-Net实现
├── data/
│   ├── dataset.py         # BraTS数据集（支持2023格式）
│   └── transforms.py      # 数据增强
├── training/
│   ├── trainer.py         # Lightning训练器
│   └── losses.py          # 损失函数
├── metrics/
│   └── dice.py            # Dice指标
└── utils/
    ├── device.py          # 设备检测工具
    └── checkpoint.py      # 模型保存
```

## Data Flow (三阶段)

```
┌─────────────────────────────────────────────────────────┐
│ 阶段1: Mac验证                                           │
├─────────────────────────────────────────────────────────┤
│ BraTS2023 Zip → 解压 → 数据加载器                        │
│     ↓                                                   │
│ CPU/MPS前向传播 → 验证输出形状正确                       │
│     ↓                                                   │
│ ✅ 代码可运行，无错误                                    │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ 阶段2: Linux 3080验证                                    │
├─────────────────────────────────────────────────────────┤
│ 同上代码（无需修改） → CUDA设备自动检测                  │
│     ↓                                                   │
│ 小批量训练（batch=2） → 验证梯度反向传播                  │
│     ↓                                                   │
│ ✅ CUDA兼容性确认                                       │
└─────────────────────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────┐
│ 阶段3: 云服务器完整训练                                   │
├─────────────────────────────────────────────────────────┤
│ 同上代码 → A100/3090自动检测                            │
│     ↓                                                   │
│ 完整训练（100+ epochs） → 获得最终指标                   │
│     ↓                                                   │
│ ✅ 有竞争力的Dice分数                                   │
└─────────────────────────────────────────────────────────┘
```

## Risks / Trade-offs

| Risk | 概率 | 影响 | 缓解措施 |
|------|------|------|----------|
| Mac MPS兼容性问题 | 中 | 低 | 降级到CPU验证 |
| BraTS2023格式差异 | 低 | 中 | 适配代码，参考2023文档 |
| uv依赖冲突 | 低 | 低 | uv自动处理平台差异 |
| 云服务器环境差异 | 中 | 中 | 使用Docker或uv.lock确保一致 |
| 3080显存不足 | 中 | 中 | 减小batch_size或patch尺寸 |

## Migration Plan
MVP是新系统，无需迁移。但需要确保代码可在三个阶段间无缝迁移：

1. **Mac → Linux**: 设备检测自动切换，uv处理依赖差异
2. **Linux → 云**: 代码无需修改，仅需调整配置文件
3. **数据迁移**: 需要将数据集打包上传到云服务器

## Open Questions
- **Q1**: BraTS2023的具体目录结构是什么？
  - **A**: 需要解压zip文件观察结构，然后适配dataset.py
- **Q2**: Mac上MPS训练速度如何？
  - **A**: 不关注性能，仅验证流程，可接受较慢速度
- **Q3**: 云服务器的选择？
  - **A**: 可考虑AutoDL、恒源云等国内GPU租赁平台

## Performance Targets (分阶段)

| 阶段 | 目标 | 验收标准 |
|------|------|----------|
| **Mac** | 流程验证 | 前向传播成功，输出形状正确 |
| **3080** | 兼容性验证 | 可训练1个epoch，无CUDA错误 |
| **云服务器** | 性能目标 | Dice WT > 0.85 (baseline) |

## Platform-Specific Notes

### Mac (M1/M2)
```yaml
device: mps  # Metal Performance Shaders
batch_size: 1-2  # 统一内存限制
num_workers: 0  # 多进程在Mac上有问题
pin_memory: false
```

### Linux (3080)
```yaml
device: cuda
batch_size: 4-8
num_workers: 4
pin_memory: true
mixed_precision: true  # FP16/BF16
```

### Cloud (A100/3090)
```yaml
device: cuda
batch_size: 8-16
num_workers: 8
pin_memory: true
mixed_precision: true
```
