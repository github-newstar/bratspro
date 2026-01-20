## ADDED Requirements

### Requirement: Standard Directory Layout
The project SHALL follow standard Python project directory structure to support modular development and testing.

#### Scenario: 验证目录结构存在
- **WHEN** 开发者克隆项目仓库
- **THEN** 项目应包含以下顶级目录:
  - `src/` - 源代码
  - `tests/` - 测试代码
  - `scripts/` - 可执行脚本
  - `experiments/` - 实验配置和结果
  - `docs/` - 文档

#### Scenario: 源代码模块组织
- **WHEN** 查看 `src/` 目录
- **THEN** 应包含以下子目录:
  - `models/` - 模型架构定义
  - `data/` - 数据加载和预处理
  - `training/` - 训练逻辑
  - `metrics/` - 评估指标
  - `utils/` - 工具函数

### Requirement: UV Package Management
The project MUST use `uv` for dependency management instead of pip or poetry.

#### Scenario: UV项目初始化
- **WHEN** 初始化项目
- **THEN** 应生成 `pyproject.toml` 配置文件
- **AND** 应生成 `uv.lock` 锁文件
- **AND** 应创建 `.python-version` 指定Python版本

#### Scenario: UV依赖安装
- **WHEN** 执行 `uv sync`
- **THEN** 应根据 `pyproject.toml` 安装所有依赖
- **AND** 应根据 `uv.lock` 确保版本一致性
- **AND** 应自动创建虚拟环境

#### Scenario: 跨平台依赖管理
- **GIVEN** Mac上生成的 `uv.lock`
- **WHEN** 在Linux上执行 `uv sync`
- **THEN** uv应自动处理平台差异（如CUDA vs CPU PyTorch）
- **AND** 应安装对应平台优化的依赖版本

#### Scenario: 添加新依赖
- **WHEN** 执行 `uv add <package>`
- **THEN** 应更新 `pyproject.toml`
- **AND** 应更新 `uv.lock`
- **AND** 应立即安装新依赖

### Requirement: Python Package Configuration
The project MUST define all dependencies in `pyproject.toml` with proper metadata.

#### Scenario: 生产依赖定义
- **WHEN** 查看 `pyproject.toml`
- **THEN** dependencies应包含:
  - torch >= 2.0
  - pytorch-lightning >= 2.0
  - nibabel >= 5.0
  - SimpleITK >= 2.0
  - tensorboard >= 2.12

#### Scenario: 开发依赖定义
- **WHEN** 查看 `pyproject.toml`
- **THEN** [project.optional-dependencies.dev]应包含:
  - pytest
  - black
  - isort
  - ruff

### Requirement: Code Formatting Configuration
The project SHALL configure automatic code formatting tools to ensure consistent code style.

#### Scenario: Black格式化
- **WHEN** 运行 `black .`
- **THEN** 所有Python文件应按Black默认规则格式化
- **AND** 行长度限制为100字符

#### Scenario: Import排序
- **WHEN** 运行 `isort .`
- **THEN** 所有import语句应按标准库、第三方库、本地模块的顺序排列

### Requirement: Git Ignore Configuration
The project MUST configure `.gitignore` to exclude unnecessary files from version control.

#### Scenario: 排除Python缓存
- **WHEN** 查看 `.gitignore`
- **THEN** 应包含 `__pycache__/`, `*.pyc`, `.pytest_cache/`

#### Scenario: 排除实验数据和模型
- **WHEN** 查看 `.gitignore`
- **THEN** 应排除 `data/`, `experiments/results/`, `*.ckpt`

#### Scenario: 排除UV虚拟环境
- **WHEN** 查看 `.gitignore`
- **THEN** 应排除 `.venv/`, `uv.lock`（可选，根据团队策略）

### Requirement: Platform Compatibility
The project SHALL support seamless execution across Mac, Linux, and cloud environments.

#### Scenario: 配置文件管理平台差异
- **GIVEN** 不同硬件平台（Mac MPS, Linux CUDA, 云GPU）
- **WHEN** 加载配置文件
- **THEN** 应支持通过配置切换设备参数
- **AND** 应支持调整batch_size和num_workers

#### Scenario: 设备自动检测
- **WHEN** 代码初始化
- **THEN** 应自动检测可用设备（CUDA > MPS > CPU）
- **AND** 应在不支持的平台上优雅降级
