## ADDED Requirements

### Requirement: PyTorch Lightning Training Module
The system SHALL implement standardized training workflow using PyTorch Lightning.

#### Scenario: 训练步骤执行
- **GIVEN** 批量的图像和标签数据
- **WHEN** 执行训练步骤
- **THEN** 应执行前向传播计算损失
- **AND** 应执行反向传播更新梯度
- **AND** 应记录损失到日志

#### Scenario: 验证步骤执行
- **GIVEN** 验证集数据
- **WHEN** 执行验证步骤
- **THEN** 应计算验证损失和指标
- **AND** 不应更新模型参数
- **AND** 应记录验证指标

### Requirement: Loss Function Computation
The system MUST use combined loss function to optimize segmentation performance.

#### Scenario: Dice损失计算
- **GIVEN** 预测logits和真实标签
- **WHEN** 计算Dice损失
- **THEN** 应对每个类别独立计算Dice系数
- **AND** 应返回 1 - Dice作为损失值
- **AND** 应平滑处理避免除零

#### Scenario: 组合损失计算
- **WHEN** 计算总损失
- **THEN** 应返回 `dice_loss + 0.5 * ce_loss`
- **AND** 交叉熵损失应忽略背景类别

### Requirement: Optimizer Configuration
The system MUST configure appropriate optimizer and learning rate scheduler.

#### Scenario: Adam优化器初始化
- **WHEN** 初始化训练器
- **THEN** 应使用Adam优化器
- **AND** 初始学习率应为1e-3
- **AND** 权重衰减应为1e-5

#### Scenario: 学习率调度
- **WHEN** 验证指标停滞
- **THEN** 应降低学习率
- **AND** 应使用ReduceLROnPlateau调度器
- **AND** patience应为3个epoch

### Requirement: Model Checkpointing
The system SHALL automatically save and restore model checkpoints.

#### Scenario: 最佳模型保存
- **GIVEN** 验证Dice指标改善
- **WHEN** epoch结束时
- **THEN** 应保存模型权重到文件
- **AND** 文件名应包含epoch和指标值

#### Scenario: 训练恢复
- **GIVEN** 存在的检查点文件
- **WHEN** 重新开始训练
- **THEN** 应从检查点恢复模型权重
- **AND** 应恢复优化器状态
- **AND** 应恢复训练epoch数

### Requirement: Training Logging
The system MUST log key metrics during training process.

#### Scenario: TensorBoard日志
- **WHEN** 训练进行中
- **THEN** 应记录每步的损失值
- **AND** 应记录每epoch的学习率
- **AND** 应记录验证集的Dice指标

#### Scenario: 控制台输出
- **WHEN** 训练进行中
- **THEN** 应每N个batch输出一次进度
- **AND** 应显示当前epoch、batch、损失值
- **AND** 应显示预计剩余时间

### Requirement: Hardware Acceleration
The system MUST support GPU training and mixed precision.

#### Scenario: GPU设备选择
- **WHEN** 初始化训练器
- **THEN** 应自动检测并使用可用GPU
- **AND** 如无GPU应降级到CPU训练

#### Scenario: 混合精度训练
- **GIVEN** 支持CUDA的GPU
- **WHEN** 启用混合精度
- **THEN** 应使用BF16或FP16精度
- **AND** 应减少显存占用
- **AND** 不应显著影响模型精度

### Requirement: Training Configuration
The system MUST manage training hyperparameters through configuration files.

#### Scenario: YAML配置加载
- **GIVEN** 配置文件 `mvp.yaml`
- **WHEN** 加载配置
- **THEN** 应解析batch_size、learning_rate等参数
- **AND** 配置值应覆盖默认值

#### Scenario: 命令行参数覆盖
- **GIVEN** 配置文件和命令行参数
- **WHEN** 启动训练
- **THEN** 命令行参数应优先级高于配置文件
