# Change: MVP Baseline - 最小可运行的3D脑肿瘤分割系统

## Why
当前项目是一个空的框架，没有任何可运行的代码。为了验证研究方案的可行性并建立性能基准，需要首先实现一个最小可运行产品(MVP)。

**三阶段硬件策略**：
1. **Mac M1/M2** - 验证代码流程、数据加载、模型架构正确性（不关注性能）
2. **3080 Linux** - 中等规模验证，确认在NVIDIA GPU上可运行
3. **A100/3090服务器** - 最终完整训练，获得有竞争力的结果

通过实现MVP，我们可以：
1. 验证开发环境和工具链在Mac上的可用性 ✅
2. 建立BraTS数据处理的标准流程（使用本地BraTS2023数据集） ✅
3. 确保代码可跨平台迁移（Mac → Linux → 云服务器） ✅
4. **通过Docker实现一键部署到任意GPU服务器** ⚠️ 待实现

## What Changes
- **添加**: 完整的项目目录结构和配置文件 ✅
- **添加**: 简化的3D U-Net模型实现（作为baseline） ✅
- **添加**: BraTS 2023数据集加载器和预处理管道 ✅
- **添加**: PyTorch Lightning训练流程 ✅
- **添加**: Dice系数评估指标 ✅
- **添加**: 训练和推理脚本 ✅
- **添加**: Docker容器化支持（Ubuntu 22.04 + CUDA基础镜像） ⚠️ 待实现

**🎁 超出原始Scope的扩展功能 (已完成)**:
- **Stage 1**: DIDC轻量化U-Net (2.88M参数，-87.2%) ✅
- **Stage 2**: DIDC + Mamba瓶颈 (11.32M参数) ✅
- **Stage 3**: TriOrientedMamba + AGFM (3.25M参数，-85.6%) ✅
- **MONAI Baseline**: SegResNet参考实现 ✅

**关键决策**：
- 使用 `uv` 替代 pip/poetry 进行依赖管理（更快、更可靠） ✅
- 使用本地BraTS2023数据集（已下载在 `/Users/shaw/aboutPaper/ccexp/`） ✅
- Mac上仅验证流程，不追求训练性能 ✅
- **使用Docker容器化，实现"一次构建，到处运行"** ⚠️ 待实现
- **Docker基础镜像使用Ubuntu 22.04 + CUDA，兼容大多数GPU云服务器** ⚠️ 待实现

**注意**: 这是一个**新增功能**类型的变更，不涉及任何现有代码的破坏性修改。

## Impact
- **影响的规范**:
  - `project-structure` - 新增，使用uv管理依赖 ✅
  - `3d-unet-model` - 新增 ✅
  - `brats-dataset` - 新增，使用BraTS2023而非2021 ✅
  - `training-pipeline` - 新增，支持CPU/MPS/GPU多设备 ✅
  - `metrics` - 新增 ✅
  - `docker-deployment` - 新增，Docker容器化部署 ⚠️ 待实现

- **影响的代码**:
  - 创建 `src/` 目录及所有子模块 ✅
  - 创建 `scripts/train.py` 和 `scripts/evaluate.py` ✅
  - 创建 `tests/` 测试目录 ✅
  - 创建 `pyproject.toml` 和 `uv.lock` ✅
  - **创建 `Dockerfile` - Ubuntu 22.04 + CUDA容器定义** ⚠️ 待实现
  - **创建 `docker-compose.yml` - 简化容器启动** ⚠️ 待实现
  - **创建 `.dockerignore` - 优化构建上下文** ⚠️ 待实现

- **数据依赖**:
  - ✅ 已有 BraTS 2023数据集: `/Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
  - ⚠️ 需要解压到 `data/BraTS2023/` 目录
  - ⚠️ Docker通过volume挂载数据集，避免重复复制

- **环境依赖**:
  - Mac: uv + PyTorch (MPS backend) - 用于流程验证 ✅
  - Linux 3080: uv + PyTorch (CUDA) - 用于中等验证 ✅
  - 云服务器: **Docker + PyTorch (CUDA)** - 一键启动，无需配置环境 ⚠️ 待实现
  - **Docker镜像**: Ubuntu 22.04 + CUDA 11.8/12.1 + Python 3.10 ⚠️ 待实现

- **✅ 后续工作已完成**:
  - DIDC模块已替换3D U-Net的编码器卷积层 (Stage 1)
  - Mamba瓶颈已替换U-Net的bottleneck层 (Stage 2)
  - AGFM模块已增强跳跃连接 (Stage 3)
  - TriOrientedMamba已实现三向扫描策略 (Stage 3)

## Platform Compatibility
MVP必须确保代码可在三个环境中无缝迁移：
- **Mac开发**: 快速迭代，验证逻辑正确性 ✅
- **Linux验证**: 确认CUDA兼容性和性能 ✅
- **云服务器训练**: 最终完整实验 ⚠️ 需要Docker支持

### Docker部署优势 (待实现)
| 传统方式 | Docker方式 |
|----------|------------|
| 需要手动安装CUDA/PyTorch | 镜像已包含所有依赖 |
| 环境配置复杂，易出错 | 一条命令启动容器 |
| 不同服务器配置不同 | 完全一致的环境 |
| 版本冲突常见 | 依赖完全隔离 |

### 典型部署流程 (待Docker完成后实现)
```bash
# 1. 在Mac上开发代码 ✅
# 2. 构建Docker镜像 ⚠️
docker build -t ccexp:latest .

# 3. 在任意GPU服务器上 ⚠️
docker run --gpus all -v /data:/app/data ccexp:latest

# 4. 无需配置，直接开始训练 ⚠️
```

---

## 📊 实现进度总结

### 已完成 (✅) - 约75%

**核心功能**:
- ✅ 3D U-Net Baseline (22.58M参数)
- ✅ BraTS2023数据集加载器
- ✅ Dice评估指标
- ✅ PyTorch Lightning训练流程
- ✅ 训练和评估脚本
- ✅ 单元测试框架
- ✅ TensorBoard日志记录 (Lightning内置)
- ✅ 预测可视化工具

**扩展功能 (超出原始MVP scope)**:
- ✅ Stage 1: DIDC轻量化U-Net (2.88M, -87.2%)
- ✅ Stage 2: DIDC + Mamba瓶颈 (11.32M)
- ✅ Stage 3: TriOrientedMamba + AGFM (3.25M, -85.6%)
- ✅ MONAI SegResNet Baseline

**代码质量**:
- ✅ black格式化
- ✅ ruff代码检查
- ✅ 完整的类型注解

### 未完成 (⚠️) - 约25%

**Docker容器化**:
- ❌ Dockerfile
- ❌ docker-compose.yml
- ❌ Docker部署脚本

**YAML配置**:
- ✅ experiments/configs/mvp.yaml

**文档**:
- ❌ MVP结果文档
- ❌ Docker部署文档
- ❌ 规范文件更新

**原因**: Mac环境无法构建Docker镜像，需要在Linux GPU环境完成
