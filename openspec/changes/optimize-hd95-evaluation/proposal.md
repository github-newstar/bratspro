# Change: HD95评估优化 - 训练后单次评估与真实Spacing支持

## Why

当前HD95指标在训练过程中**每个validation step都计算**，存在以下问题：

1. **性能问题**：HD95计算涉及形态学腐蚀、表面点提取和KD树搜索，计算成本高，显著拖慢验证速度（估计增加2-5倍验证时间）
2. **Spacing硬编码**：当前使用`spacing=(1.0, 1.0, 1.0)`，但BraTS 2023数据集的实际spacing通常是各向异性的，导致HD95数值不准确，失去临床意义
3. **训练阶段不需要HD95**：训练时关注loss和Dice即可，HD95只在模型训练完成后进行最终评估时才有意义

## What Changes

- **移除**: 训练过程中的HD95计算（`validation_step`中的HD95计算）
- **添加**: 训练完成后的单次HD95评估（新增`evaluate_hd95.py`脚本）
- **修改**: `BraTS2023Dataset`添加`get_spacing()`方法，从NIfTI头信息读取真实spacing
- **修改**: `HD95Metrics`初始化支持从数据集读取spacing

## Impact

- **影响的规范**:
  - `metrics` - 修改HD95计算时机和方式
  - `brats-dataset` - 添加spacing读取功能
  - `evaluation` - 新增训练后评估脚本

- **影响的代码**:
  - `src/training/trainer.py` - 移除validation_step中的HD95计算
  - `src/data/dataset.py` - 添加get_spacing()方法
  - `src/metrics/hausdorff.py` - 支持动态spacing配置
  - `scripts/evaluate_hd95.py` - 新建独立的HD95评估脚本

- **性能影响**:
  - ✅ 验证阶段速度提升2-5倍
  - ✅ 训练阶段内存占用降低
  - ✅ HD95评估更加准确（使用真实spacing）

- **工作流变化**:
  - 训练：只记录Dice和Loss（更快速）
  - 训练后：运行`python scripts/evaluate_hd95.py --checkpoint best.ckpt`获得准确的HD95报告

## Breaking Changes

**无** - 这是对现有功能的优化，不改变任何公共API
