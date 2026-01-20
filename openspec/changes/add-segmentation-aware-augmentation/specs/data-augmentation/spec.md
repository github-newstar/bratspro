## ADDED Requirements

### Requirement: Label-Mask Transform
The system SHALL implement segmentation-aware elastic deformation that applies aggressive deformation to tumor regions while preserving normal brain tissue structure.

#### Scenario: 肿瘤区域检测
- **GIVEN** 分割标签包含多个类别（WT=1, TC=2, ET=3）
- **WHEN** 检测肿瘤区域
- **THEN** 应将所有非零标签合并为tumor_mask
- **AND** tumor_mask应覆盖所有肿瘤子区域

#### Scenario: 双强度弹性形变
- **GIVEN** tumor_alpha=2000（激进）和 brain_alpha=500（轻微）
- **WHEN** 生成位移场
- **THEN** 肿瘤区域应使用tumor_alpha参数
- **AND** 正常脑组织应使用brain_alpha参数
- **AND** 两个位移场应在边界处平滑过渡

#### Scenario: 图像标签同步变换
- **WHEN** 应用Label-Mask Transform
- **THEN** 图像应使用线性插值（order=1）
- **AND** 标签应使用最近邻插值（order=0）
- **AND** 变换后图像和标签的空间应对齐

### Requirement: Random Elastic Deformation
The system SHALL support standard 3D elastic deformation as a configurable augmentation transform.

#### Scenario: 弹性形变参数配置
- **GIVEN** alpha参数控制形变强度，sigma参数控制平滑度
- **WHEN** 创建RandomElastic实例
- **THEN** alpha应支持200-2000范围
- **AND** sigma应支持10-30范围
- **AND** 默认值应为alpha=500, sigma=20

#### Scenario: 概率性应用
- **GIVEN** p=0.3的应用概率
- **WHEN** 处理100个样本
- **THEN** 大约30个样本应应用弹性形变
- **AND** 每次调用应独立随机决定

### Requirement: Bias Field Augmentation
The system SHALL support MRI intensity bias field simulation to improve robustness against scanner variations.

#### Scenario: 偏置场生成
- **GIVEN** 3D MRI图像张量
- **WHEN** 应用RandomBiasField变换
- **THEN** 应生成平滑的强度偏置场
- **AND** 偏置场应在空间上连续
- **AND** 偏置系数应可配置（默认0.1）

#### Scenario: 多模态一致性
- **GIVEN** 4模态MRI图像（T1, T1c, T2, FLAIR）
- **WHEN** 应用偏置场增强
- **THEN** 同一偏置场应应用于所有模态
- **AND** 模态间的相对强度关系应保持

### Requirement: Offline Augmentation Pipeline
The system SHALL support pre-generating augmented datasets to disk for training efficiency.

#### Scenario: 离线增强数据生成
- **GIVEN** 原始数据集和增强倍数n=5
- **WHEN** 执行离线增强
- **THEN** 应为每个原始样本生成n个增强版本
- **AND** 增强样本应保存到指定输出目录
- **AND** 文件名应包含原始样本ID和增强索引

#### Scenario: 增强数据加载
- **GIVEN** 离线增强数据集目录
- **WHEN** 创建OfflineAugmentedDataset实例
- **THEN** 应能够加载所有增强样本
- **AND** 应支持混合原始和增强数据
- **AND** 数据加载接口应与BraTS2023Dataset一致

### Requirement: Configurable Augmentation Strategies
The system SHALL support YAML-based configuration for different augmentation presets and training phases.

#### Scenario: 预设策略加载
- **GIVEN** augmentation.yaml包含basic/standard/aggressive三种预设
- **WHEN** 加载"aggressive"预设
- **THEN** 应启用LabelMaskElastic、BiasField等所有增强
- **AND** 每个增强的概率和参数应按配置设置
- **AND** 应返回可调用的transform对象

#### Scenario: 训练阶段策略
- **GIVEN** staged配置定义early/mid/late阶段
- **WHEN** 当前epoch<100
- **THEN** 应使用"early"阶段的增强配置
- **WHEN** 当前epoch在100-200之间
- **THEN** 应使用"mid"阶段的增强配置
- **WHEN** 当前epoch>200
- **THEN** 应使用"late"阶段的增强配置

### Requirement: Augmentation Comparison
The system SHALL provide tools to compare different augmentation strategies through controlled experiments.

#### Scenario: 对比实验训练
- **GIVEN** 两种增强策略A和B
- **WHEN** 运行对比实验
- **THEN** 应使用相同的随机种子
- **AND** 应使用相同的数据子集
- **AND** 应记录训练过程中的所有指标

#### Scenario: 结果对比报告
- **WHEN** 对比实验完成
- **THEN** 应生成包含Dice、HD95指标的对比表
- **AND** 应可视化增强效果对比
- **AND** 应输出Markdown格式的报告

### Requirement: Backward Compatibility
The augmentation system SHALL maintain backward compatibility with existing training code.

#### Scenario: 现有代码兼容
- **GIVEN** 使用现有get_train_transforms()的代码
- **WHEN** 升级到新版本
- **THEN** 代码应无需修改即可运行
- **AND** 返回的transform应包含原有的翻转和旋转

#### Scenario: 可选升级
- **GIVEN** 用户想使用新的增强功能
- **WHEN** 调用load_transforms_from_config()
- **THEN** 应返回包含新增强的transform
- **AND** 旧的get_train_transforms()应继续工作
