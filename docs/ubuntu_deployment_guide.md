# Ubuntu服务器部署指南

PyTorch 2.8 + CUDA + 3D脑肿瘤分割项目

---

## 📋 前提条件检查

### 1. 系统要求
```bash
# 检查Ubuntu版本
cat /etc/os-release

# 检查Python版本 (需要 >= 3.10)
python3 --version

# 检查CUDA (需要 >= 11.8)
nvidia-smi
```

### 2. GPU检查
```bash
# 查看GPU信息
nvidia-smi

# 预期输出示例：
# +-----------------------------------------------------------------------------+
# | NVIDIA-SMI 535.x.x    Driver Version: 535.x.x    CUDA Version: 12.2     |
# |-------------------------------+----------------------+----------------------+
# | GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
# | Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
# |===============================+======================+======================|
# |   0  NVIDIA GeForce ...  Off  | 00000000:01:00.0 Off |                  N/A |
# | 30%   42C    P2    60W / 350W |      0MiB / 10240MiB |      0%      Default |
# +-------------------------------+----------------------+----------------------+
```

---

## 🚀 部署步骤

### 步骤1: 安装系统依赖

```bash
# 更新系统包
sudo apt update && sudo apt upgrade -y

# 安装基础工具
sudo apt install -y git curl wget htop vim tmux build-essential

# 安装Python依赖
sudo apt install -y python3-dev python3-pip python3-venv

# 安装CUDA相关库 (如果PyTorch Docker镜像没有包含)
sudo apt install -y cuda-toolkit-12-x libcudnn8 libcudnn8-dev
```

---

### 步骤2: 安装uv包管理器

```bash
# 安装uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 重新加载shell配置
source $HOME/.bashrc

# 验证安装
uv --version
```

---

### 步骤3: 克隆项目代码

```bash
# 克隆仓库 (替换为你的实际仓库地址)
git clone <your-repo-url> ccexp
cd ccexp

# 或者使用rsync从本地同步
# 在Mac上执行:
# rsync -avz --exclude 'data/' --exclude '.venv/' --exclude 'experiments/*/logs/' \
#   /Users/shaw/aboutPaper/ccexp/ user@server:/path/to/ccexp/
```

---

### 步骤4: 创建Python环境

```bash
# 创建虚拟环境 (Python 3.10+)
uv venv --python 3.10

# 激活环境
source .venv/bin/activate

# 安装项目依赖
uv pip install -e .

# 或者安装所有依赖（包括开发工具）
uv pip install -e ".[dev,cuda]"
```

---

### 步骤5: 验证PyTorch CUDA支持

```bash
# 创建测试脚本
cat > test_cuda.py << 'EOF'
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"GPU名称: {torch.cuda.get_device_name(0)}")
    print(f"当前GPU: {torch.cuda.current_device()}")
    # 测试CUDA操作
    x = torch.randn(1000, 1000).cuda()
    y = torch.randn(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"CUDA矩阵乘法测试: ✅ 成功")
EOF

# 运行测试
python test_cuda.py

# 预期输出:
# PyTorch版本: 2.8.0
# CUDA可用: True
# CUDA版本: 12.1
# GPU数量: 1
# GPU名称: NVIDIA GeForce RTX 3080
# 当前GPU: 0
# CUDA矩阵乘法测试: ✅ 成功
```

---

### 步骤6: 准备数据集

#### 选项A: 使用符号链接 (推荐)
```bash
# 如果数据在服务器其他位置
mkdir -p data
ln -s /path/to/BraTS2023 data/BraTS2023

# 验证链接
ls -lh data/BraTS2023 | head -5
```

#### 选项B: 从Mac同步
```bash
# 在Mac上执行rsync (压缩传输)
rsync -avz --progress \
  /Users/shaw/aboutPaper/exp/data/BraTS2023_Real/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/ \
  user@server:/path/to/ccexp/data/BraTS2023/

# 预计时间: 30-60分钟 (取决于网络速度)
```

#### 选项C: 从官方下载
```bash
# 在服务器上直接下载
cd data
wget https://github.com/brats-competition/...

# 或使用Synapse API
pip install synapseclient
python download_brats.py
```

---

### 步骤7: 验证数据加载

```bash
# 创建数据测试脚本
cat > test_data.py << 'EOF'
from src.data.dataset import BraTS2023Dataset

# 测试数据加载
dataset = BraTS2023Dataset(
    root_dir="data/BraTS2023",
    split="train",
    patch_size=128
)

print(f"数据集大小: {len(dataset)}")

# 加载一个样本
sample = dataset[0]
print(f"图像形状: {sample['image'].shape}")
print(f"标签形状: {sample['label'].shape}")
print("✅ 数据加载正常")
EOF

# 运行测试
python test_data.py
```

---

### 步骤8: 运行冒烟测试

```bash
# 运行Exp0冒烟测试 (1%数据, 5 epochs, ~5分钟)
python scripts/smoke_test/exp0_smoke.py

# 预期输出:
# ========================================================================
# 🔥 Exp0 冒烟测试: MONAI SegResNet
# ========================================================================
# ...
# ✅ 冒烟测试通过!
# ========================================================================
```

---

## 🔧 配置tmux (长时间训练)

```bash
# 创建tmux会话
tmux new -s training

# 在tmux中运行训练
python scripts/smoke_test/run_all_smoke.py

# 分离会话: Ctrl+B, D
# 重新连接: tmux attach -t training
# 列出会话: tmux ls
```

---

## 📊 监控训练进度

### 方法1: TensorBoard
```bash
# 在本地Mac上建立SSH隧道
ssh -L 6006:localhost:6006 user@server

# 在服务器上启动TensorBoard
tensorboard --logdir experiments/ --port 6006

# 在Mac浏览器访问
# http://localhost:6006
```

### 方法2: WandB
```bash
# 登录WandB
wandb login

# 训练时自动上传到云端
# 访问 https://wandb.ai 查看实时进度
```

### 方法3: 监控GPU使用
```bash
# 实时监控GPU
watch -n 1 nvidia-smi

# 或使用gpustat
pip install gpustat
gpustat -i 1
```

---

## 🎯 运行完整实验

### 阶段2: 中等规模验证
```bash
# 10%数据, 50 epochs, ~6小时
python scripts/exp0_monai_baseline.py \
  --data_subset 0.1 \
  --max_epochs 50 \
  --batch_size 2
```

### 阶段3: 完整训练
```bash
# 100%数据, 300 epochs, ~72小时
nohup python scripts/exp0_monai_baseline.py \
  --data_subset 1.0 \
  --max_epochs 300 \
  --batch_size 2 \
  > training_exp0.log 2>&1 &

# 查看日志
tail -f training_exp0.log
```

---

## 🐛 常见问题排查

### 问题1: CUDA Out of Memory
```bash
# 解决方案: 减小batch_size或patch_size
python scripts/exp0_smoke.py --batch_size 1 --patch_size 96
```

### 问题2: mamba-ssm安装失败
```bash
# 方案A: 使用PyTorch fallback (自动)
# mamba-ssm不可用时自动使用fallback版本

# 方案B: 手动安装 (如果需要CUDA加速)
pip install mamba-ssm==1.2.0 --no-cache-dir
```

### 问题3: 数据加载慢
```bash
# 增加num_workers
export OMP_NUM_THREADS=4
python scripts/train.py --num_workers 4
```

### 问题4: 权限错误
```bash
# 修复目录权限
chmod -R 755 data/
chown -R $USER:$USER data/
```

---

## 📝 实验管理

### 创建实验目录结构
```bash
mkdir -p experiments/{smoke_test,stage1,stage2,stage3}
mkdir -p experiments/checkpoints
mkdir -p experiments/logs
```

### 清理旧实验
```bash
# 删除epoch checkpoints，只保留best
find experiments/ -name "checkpoint_epoch_*.pth" -delete

# 清理日志
find experiments/ -name "events.out.tfevents.*" -mtime +7 -delete
```

---

## 🔄 持续集成 (可选)

### 设置git hooks
```bash
# 安装pre-commit
pip install pre-commit
pre-commit install

# 运行检查
pre-commit run --all-files
```

---

## 📞 获取帮助

```bash
# 查看所有训练脚本
ls scripts/*.py

# 查看帮助信息
python scripts/exp0_monai_baseline.py --help
```

---

## ✅ 部署检查清单

- [ ] CUDA驱动正常 (nvidia-smi)
- [ ] Python 3.10+已安装
- [ ] uv包管理器已安装
- [ ] 项目依赖已安装
- [ ] PyTorch CUDA支持已验证
- [ ] 数据集已准备
- [ ] 数据加载测试通过
- [ ] 冒烟测试通过
- [ ] TensorBoard可访问
- [ ] tmux会话已配置

准备就绪后，可以开始完整训练！🚀
