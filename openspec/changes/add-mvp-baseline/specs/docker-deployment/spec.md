## ADDED Requirements

### Requirement: Dockerfile Definition
The project MUST include a Dockerfile for containerized deployment on GPU servers.

#### Scenario: Dockerfile存在且可构建
- **GIVEN** 项目根目录包含Dockerfile
- **WHEN** 执行 `docker build -t ccexp:latest .`
- **THEN** 应成功构建Docker镜像
- **AND** 镜像应基于Ubuntu 22.04
- **AND** 应包含CUDA 11.8支持
- **AND** 应包含Python 3.10

#### Scenario: 基础镜像选择
- **WHEN** 查看Dockerfile的FROM指令
- **THEN** 应使用 `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`
- **AND** 应支持NVIDIA GPU运行时

#### Scenario: 依赖安装
- **WHEN** Docker构建执行到依赖安装步骤
- **THEN** 应安装uv包管理器
- **AND** 应使用uv安装pyproject.toml中的所有依赖
- **AND** 应验证PyTorch可检测到CUDA

### Requirement: Docker Compose Configuration
The project SHALL provide docker-compose.yml for simplified container management.

#### Scenario: 容器启动
- **GIVEN** docker-compose.yml配置正确
- **WHEN** 执行 `docker-compose up -d`
- **THEN** 应在后台启动训练容器
- **AND** 应正确挂载数据卷
- **AND** 应分配所有可用GPU

#### Scenario: Volume挂载
- **GIVEN** 本地数据目录位于 `./data`
- **WHEN** 容器启动
- **THEN** 数据目录应挂载到容器的 `/app/data`
- **AND** 容器内代码可读取数据文件
- **AND** 训练结果应保存到宿主机 `./experiments/`

#### Scenario: GPU资源分配
- **GIVEN** 宿主机有NVIDIA GPU
- **WHEN** 容器启动
- **THEN** 应使用 `nvidia` 运行时
- **AND** 应分配所有可用GPU (`--gpus all`)
- **AND** PyTorch应可检测到所有GPU

### Requirement: 端口映射
The Docker container MUST expose TensorBoard web interface.

#### Scenario: TensorBoard访问
- **GIVEN** 容器内TensorBoard运行在6006端口
- **WHEN** 容器启动时配置端口映射 `-p 6006:6006`
- **THEN** 应可通过宿主机 `http://localhost:6006` 访问TensorBoard
- **AND** 应实时显示训练指标

### Requirement: Docker Ignore File
The project MUST include .dockerignore to optimize build context.

#### Scenario: 排除不必要文件
- **WHEN** 查看.dockerignore
- **THEN** 应排除 `.git/` 目录
- **AND** 应排除 `data/` 大文件
- **AND** 应排除 `experiments/results/` 训练结果
- **AND** 应排除 `__pycache__/` 等缓存
- **AND** 应排除 `.venv/` 虚拟环境

#### Scenario: 构建上下文优化
- **GIVEN** .dockerignore正确配置
- **WHEN** 执行Docker构建
- **THEN** 构建上下文大小应 < 50MB
- **AND** 构建时间应 < 5分钟

### Requirement: 容器入口点
The Docker container MUST have a well-defined entry point for training.

#### Scenario: 默认训练命令
- **WHEN** 容器启动且无命令覆盖
- **THEN** 应执行 `uv run python scripts/train.py`
- **AND** 应使用 `experiments/configs/mvp.yaml` 作为默认配置

#### Scenario: 命令覆盖支持
- **GIVEN** 容器已构建
- **WHEN** 执行 `docker run ccexp:latest uv run python scripts/evaluate.py`
- **THEN** 应运行评估脚本而非训练脚本
- **AND** 应支持任意Python命令执行

### Requirement: 构建脚本
The project SHALL provide shell scripts to simplify Docker operations.

#### Scenario: 一键构建脚本
- **GIVEN** `scripts/docker-build.sh` 存在
- **WHEN** 执行该脚本
- **THEN** 应执行Docker镜像构建
- **AND** 应标记镜像为 `ccexp:latest`
- **AND** 应显示构建进度

#### Scenario: 一键运行脚本
- **GIVEN** `scripts/docker-run.sh` 存在
- **WHEN** 执行该脚本
- **THEN** 应启动Docker容器
- **AND** 应正确配置所有volume挂载
- **AND** 应正确配置GPU分配

### Requirement: 跨平台兼容性
Docker镜像 MUST work across different GPU cloud providers.

#### Scenario: AutoDL云服务器
- **GIVEN** AutoDL提供的GPU服务器（预装Docker）
- **WHEN** 加载项目镜像并运行
- **THEN** 应无需额外配置即可训练
- **AND** 应正确识别GPU

#### Scenario: 恒源云等其他平台
- **GIVEN** 其他GPU云服务器
- **WHEN** 使用相同Docker镜像
- **THEN** 应无需修改代码或配置
- **AND** 应获得一致的训练结果

### Requirement: 镜像优化
The Docker image MUST be optimized for size and build speed.

#### Scenario: 多阶段构建
- **WHEN** 查看Dockerfile
- **THEN** 应考虑使用多阶段构建减小镜像大小
- **AND** 最终镜像大小应 < 5GB

#### Scenario: 层缓存优化
- **GIVEN** 代码修改但依赖未变
- **WHEN** 重新构建镜像
- **THEN** 依赖安装层应使用缓存
- **AND** 构建时间应 < 2分钟
