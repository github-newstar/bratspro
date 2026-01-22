## ADDED Requirements

### Requirement: 训练后HD95评估
系统MUST在模型训练完成后提供独立的HD95评估功能，使用从NIfTI头信息读取的真实spacing数据。

#### Scenario: 训练完成后评估HD95
- **WHEN** 用户运行`python scripts/evaluate_hd95.py --checkpoint best.ckpt`
- **THEN** 系统应当加载最佳checkpoint并在完整验证集上推理
- **AND** 使用从NIfTI头信息读取的真实spacing计算HD95
- **AND** 输出包含WT/TC/ET三个区域的HD95数值和平均值

#### Scenario: 生成多格式评估报告
- **WHEN** HD95评估完成
- **THEN** 系统应当生成JSON格式的机器可读结果
- **AND** 生成Markdown格式的人类可读报告
- **AND** 在控制台显示表格化的摘要信息

#### Scenario: 快速验证模式
- **WHEN** 用户指定`--subset 0.1`参数
- **THEN** 系统应当在10%的验证集上计算HD95
- **AND** 在结果中明确标注评估的是子集而非完整数据集

## MODIFIED Requirements

### Requirement: 验证阶段性能优化
训练过程中的验证阶段MUST NOT计算HD95指标，以提升训练速度。验证阶段SHALL只计算Dice指标和Loss。

#### Scenario: 验证阶段只计算Dice和Loss
- **WHEN** 训练进入验证阶段
- **THEN** 系统应当只计算Dice指标和Loss
- **AND** 不应计算HD95指标
- **AND** 验证速度应提升至少2倍

#### Scenario: 保持训练日志兼容性
- **WHEN** 训练完成后查看TensorBoard日志
- **THEN** 应当看到完整的Dice和Loss曲线
- **AND** 不应有HD95的日志（因为训练后评估）

## REMOVED Requirements

### Requirement: 训练过程中实时HD95监控
**Reason**: HD95计算成本过高，且训练时Dice指标已足够反映收敛状态
**Migration**: 使用训练后评估脚本获得准确的HD95数值

#### Scenario: 旧行为（将被移除）
- **WHEN** 训练的每个validation step执行
- **THEN** 系统会计算HD95并记录到日志
- **AND** 这会显著拖慢验证速度
