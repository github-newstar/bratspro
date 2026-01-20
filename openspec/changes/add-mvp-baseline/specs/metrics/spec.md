## ADDED Requirements

### Requirement: Dice Coefficient Computation
The system MUST compute Dice similarity coefficient to evaluate segmentation overlap.

#### Scenario: 单类别Dice计算
- **GIVEN** 预测掩码和真实标签（二值化）
- **WHEN** 计算Dice系数
- **THEN** 应返回 `2 * |P ∩ G| / (|P| + |G|)`
- **AND** 结果应在[0, 1]范围内
- **AND** 1表示完全重叠，0表示无重叠

#### Scenario: 多类别平均Dice
- **GIVEN** 包含WT/TC/ET三个类别的预测和标签
- **WHEN** 计算整体Dice
- **THEN** 应分别计算每个类别的Dice
- **AND** 应返回三个类别Dice的平均值

#### Scenario: 空集处理
- **GIVEN** 预测和标签都为空（无肿瘤）
- **WHEN** 计算Dice
- **THEN** 应返回1.0（完美匹配）
- **AND** 不应产生除零错误

### Requirement: Per-Region Dice Evaluation
The system SHALL evaluate segmentation performance for different tumor regions separately.

#### Scenario: Whole Tumor (WT) Dice
- **GIVEN** 标签中 WT = TC ∪ ET ∪ edema
- **WHEN** 计算WT Dice
- **THEN** 应将标签{1,2,4}合并为前景
- **AND** 预测应按相同规则合并

#### Scenario: Tumor Core (TC) Dice
- **GIVEN** 标签中 TC = ET ∩ necrotic core
- **WHEN** 计算TC Dice
- **THEN** 应将标签{1,4}合并为前景
- **AND** 应排除edema区域

#### Scenario: Enhancing Tumor (ET) Dice
- **GIVEN** 标签中 ET 为标签4
- **WHEN** 计算ET Dice
- **THEN** 应仅比较标签4的区域
- **AND** 其他区域应视为背景

### Requirement: Batch Metric Computation
The system MUST efficiently compute metrics for batched data.

#### Scenario: Batch Dice聚合
- **GIVEN** 包含N个样本的batch
- **WHEN** 计算batch Dice
- **THEN** 应先计算每个样本的Dice
- **AND** 应返回N个样本的平均值
- **AND** 不应在batch维度上进行全局平均

### Requirement: Metric Logging
The system SHALL record and display evaluation metrics.

#### Scenario: 指标字典返回
- **WHEN** 完成验证集评估
- **THEN** 应返回包含以下键的字典:
  - `dice_wt`: 全肿瘤Dice
  - `dice_tc`: 肿瘤核心Dice
  - `dice_et`: 增强肿瘤Dice
  - `dice_mean`: 平均Dice

#### Scenario: TensorBoard记录
- **WHEN** 计算指标
- **THEN** 应自动记录到TensorBoard
- **AND** 应区分训练和验证集指标

### Requirement: Numerical Stability
Metrics computation MUST remain numerically stable in edge cases.

#### Scenario: 小区域处理
- **GIVEN** 极小的肿瘤区域（<10体素）
- **WHEN** 计算Dice
- **THEN** 应添加平滑项避免除零
- **AND** 结果应保持合理范围

#### Scenario: 标签类型转换
- **GIVEN** 不同数据类型的输入（int/float/bool）
- **WHEN** 计算Dice
- **THEN** 应内部转换为兼容类型
- **AND** 不应产生类型错误

### Requirement: Metric API Design
The metrics module SHALL provide simple and easy-to-use API.

#### Scenario: 函数式调用
- **GIVEN** 预测和标签张量
- **WHEN** 调用 `compute_dice(pred, label)`
- **THEN** 应直接返回标量Dice值
- **AND** 不需要复杂的初始化

#### Scenario: 类实例化
- **GIVEN** 创建 `DiceMetric` 实例
- **WHEN** 多次调用 `update(pred, label)`
- **THEN** 应累积所有batch的结果
- **AND** `compute()` 应返回累积平均值
