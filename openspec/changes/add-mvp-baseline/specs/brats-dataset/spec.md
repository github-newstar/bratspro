## ADDED Requirements

### Requirement: BraTS2023 Data Loading
The system SHALL load BraTS 2023 GLI Challenge dataset MRI images and segmentation labels from NIfTI files.

#### Scenario: 单个样本加载
- **GIVEN** BraTS2023数据路径位于 `/Users/shaw/aboutPaper/ccexp/data/BraTS2023/`
- **WHEN** 访问数据集的第i个样本
- **THEN** 应返回包含以下字段的字典:
  - `image`: (4, H, W, D) 形状的MRI张量（4模态）
  - `label`: (H, W, D) 形状的分割标签
- **AND** 所有模态应已正确对齐

#### Scenario: 数据集大小验证
- **WHEN** 初始化BraTS2023数据集
- **THEN** 应正确检测到训练样本数量
- **AND** 应排除损坏或缺失的文件

#### Scenario: 数据集路径配置
- **GIVEN** 数据集zip文件位于 `/Users/shaw/aboutPaper/ccexp/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip`
- **WHEN** 首次使用数据集
- **THEN** 应自动解压到 `data/BraTS2023/` 目录
- **OR** 应支持从已解压的目录加载

### Requirement: NIfTI File Reading
The system MUST use Nibabel library to read NIfTI format medical image files.

#### Scenario: 读取多模态MRI
- **GIVEN** BraTS2023样本包含4个模态文件
- **WHEN** 读取这些文件
- **THEN** 每个模态应加载为NumPy数组
- **AND** 数组形状应一致
- **AND** 数组方向信息应被保留

#### Scenario: 读取分割标签
- **GIVEN** BraTS2023分割标签NIfTI文件
- **WHEN** 读取该文件
- **THEN** 应返回整数标签数组
- **AND** 标签值应包含 BraTS标准标签 {0: 背景, 1: WT, 2: TC, 4: ET}
- **AND** 标签4应被重新映射为3以保持连续性

### Requirement: Data Preprocessing
Loaded data MUST undergo standardized preprocessing to match model input requirements.

#### Scenario: 重采样到统一分辨率
- **GIVEN** 原始MRI具有不同体素间距
- **WHEN** 执行预处理
- **THEN** 所有图像应重采样到1×1×1 mm³
- **AND** 插值方法应使用线性（图像）和最近邻（标签）

#### Scenario: 强度归一化
- **GIVEN** MRI强度值范围各异
- **WHEN** 执行归一化
- **THEN** 每个模态应独立进行Z-score标准化
- **AND** 均值和标准差应基于脑区计算

#### Scenario: 裁剪到感兴趣区域
- **GIVEN** 完整的MRI体积包含大量背景
- **WHEN** 执行裁剪
- **THEN** 应移除纯背景的边缘切片
- **AND** 保留包含肿瘤的最小边界框

### Requirement: Patch Extraction
The system MUST extract fixed-size patches from large volumes for training.

#### Scenario: 随机Patch提取
- **GIVEN** 数据形状大于 (128, 128, 128)
- **WHEN** 提取训练patch
- **THEN** 应返回 (128, 128, 128) 大小的随机crop
- **AND** patch应优先包含肿瘤区域

#### Scenario: 中心Patch提取（推理）
- **GIVEN** 推理时的完整体积
- **WHEN** 提取推理patch
- **THEN** 应使用滑动窗口策略覆盖整个体积
- **AND** 相邻patch应有重叠区域以避免边界伪影

### Requirement: Data Augmentation
The system SHALL support basic geometric data augmentation to improve model generalization.

#### Scenario: 随机翻转
- **WHEN** 应用数据增强
- **THEN** 应以0.5概率沿H、W、D轴随机翻转
- **AND** 图像和标签应同步变换

#### Scenario: 随机旋转
- **WHEN** 应用数据增强
- **THEN** 应在[-90°, 90°]范围内随机旋转
- **AND** 应使用插值保持图像质量

### Requirement: Data Batching
The system MUST support efficient batched data loading with platform-specific optimizations.

#### Scenario: 批量数据组装
- **GIVEN** batch_size=2
- **WHEN** 从DataLoader获取一个batch
- **THEN** 应返回形状为 (2, 4, 128, 128, 128) 的图像batch
- **AND** 应返回形状为 (2, 128, 128, 128) 的标签batch

#### Scenario: Mac平台数据加载
- **GIVEN** 运行在Mac平台
- **WHEN** 创建DataLoader
- **THEN** num_workers应设为0（避免多进程问题）
- **AND** pin_memory应设为false

#### Scenario: Linux平台数据加载
- **GIVEN** 运行在Linux平台
- **WHEN** 创建DataLoader
- **THEN** num_workers应设为4或更高
- **AND** pin_memory应设为true以加速GPU传输

### Requirement: BraTS2023 Format Adaptation
The system SHALL adapt to BraTS2023 specific file naming and organization.

#### Scenario: 文件命名适配
- **GIVEN** BraTS2023的文件命名约定
- **WHEN** 扫描数据目录
- **THEN** 应正确识别4模态MRI文件
- **AND** 应正确识别分割标签文件

#### Scenario: 数据集版本兼容
- **GIVEN** 代码同时需要支持BraTS2021和2023
- **WHEN** 初始化数据集
- **THEN** 应通过配置参数指定版本
- **AND** 应自动适配文件路径格式
