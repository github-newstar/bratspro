# Implementation Tasks

## 1. 依赖管理
- [x] 1.1 添加MONAI依赖到pyproject.toml (`monai>=1.5.0`)
- [x] 1.2 验证uv sync无冲突

## 2. MONAI Baseline
- [x] 2.1 实现 `src/models/baseline_monai.py` - MonaiSegResNet封装
- [x] 2.2 实现fallback版本 (MONAI未安装时)
- [x] 2.3 添加单元测试

## 3. TriOrientedMamba模块
- [x] 3.1 实现 `src/models/tri_oriented_mamba.py` - 三向扫描Mamba
- [x] 3.2 实现D轴扫描 (flatten D, keep H*W)
- [x] 3.3 实现H轴扫描 (permute D,H)
- [x] 3.4 实现W轴扫描 (permute D,W)
- [x] 3.5 实现卷积fallback版本 (Mac兼容)
- [x] 3.6 添加单元测试

## 4. AGFM模块
- [x] 4.1 实现 `src/models/agfm.py` - 自适应门控融合
- [x] 4.2 集成DIDCModule作为CNN分支
- [x] 4.3 集成TriOrientedMamba作为Mamba分支
- [x] 4.4 实现门控融合 (sigmoid(local + global))
- [x] 4.5 添加单元测试

## 5. LMambaNet_Stage3模型
- [x] 5.1 实现 `src/models/lmambanet_stage3.py` - 完整Stage3模型
- [x] 5.2 复用LEncoderBlock/LDecoderBlock
- [x] 5.3 使用TriOrientedMamba替换Bottleneck
- [x] 5.4 在Skip连接上应用AGFM
- [x] 5.5 支持AGFM开关 (use_agfm参数)
- [x] 5.6 添加单元测试

## 6. 模型导出
- [x] 6.1 更新 `src/models/__init__.py`
- [x] 6.2 导出TriOrientedMamba
- [x] 6.3 导出AGFM
- [x] 6.4 导出MonaiSegResNet
- [x] 6.5 导出LMambaNet_Stage3

## 7. 训练脚本
- [x] 7.1 实现 `scripts/train_lmambanet_stage3.py`
- [x] 7.2 支持AGFM开关 (--no-agfm)
- [x] 7.3 支持数据子集训练 (--subset)
- [x] 7.4 实现梯度裁剪 (防止AGFM训练不稳定)
- [x] 7.5 支持多epoch训练
- [x] 7.6 实现最佳模型保存

## 8. 验证测试
- [x] 8.1 测试TriOrientedMamba前向传播
- [x] 8.2 测试AGFM前向传播
- [x] 8.3 测试LMambaNet_Stage3完整模型
- [x] 8.4 验证参数量符合预期 (~3.25M)
- [x] 8.5 对比Baseline性能指标

## 9. 文档
- [x] 9.1 更新提案进度
- [x] 9.2 记录参数量对比结果
