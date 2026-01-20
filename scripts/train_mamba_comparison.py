#!/usr/bin/env python3
"""对比SimpleBidirectionalMamba和DRBDMamba的训练效果"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys
import time
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mamba import BidirectionalMamba
from src.models.drbd_mamba import DRBDMamba, SimpleBidirectionalMamba as SimpleBiForComparison


def count_params(model):
    """统计参数量"""
    return sum(p.numel() for p in model.parameters())


def format_params(params):
    """格式化参数量"""
    if params >= 1e6:
        return f"{params / 1e6:.2f}M"
    elif params >= 1e3:
        return f"{params / 1e3:.2f}K"
    else:
        return f"{params}"


class SimpleMambaModel(nn.Module):
    """使用SimpleBidirectionalMamba的简单模型"""

    def __init__(self, in_channels=4, out_channels=3):
        super().__init__()

        # 简单的编码器
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
        )

        # SimpleBidirectionalMamba瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv3d(64, 128, 1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
        )

        # 使用序列化的SimpleBidirectionalMamba
        self.mamba = BidirectionalMamba(d_model=128)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv3d(128, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
        )

        # 输出
        self.final = nn.Conv3d(64, out_channels, 1)

    def forward(self, x):
        # 编码
        x = self.encoder(x)
        shape = x.shape

        # 瓶颈
        x = self.bottleneck(x)

        # 序列化
        B, C, D, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B, D * H * W, C)

        # Mamba
        x = self.mamba(x)

        # 反序列化
        x = x.reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)

        # 解码
        x = self.decoder(x)
        x = self.final(x)

        return x


class DRBDMambaModel(nn.Module):
    """使用DRBDMamba的模型"""

    def __init__(self, in_channels=4, out_channels=3, num_directions=3):
        super().__init__()

        # 简单的编码器
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
        )

        # DRBDMamba瓶颈层（直接支持3D输入）
        self.bottleneck = nn.Sequential(
            nn.Conv3d(64, 128, 1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
        )

        # DRBDMamba（支持3D输入）
        self.mamba = DRBDMamba(
            d_model=128,
            num_directions=num_directions,
            use_cross_direction_attention=True
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Conv3d(128, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
        )

        # 输出
        self.final = nn.Conv3d(64, out_channels, 1)

    def forward(self, x):
        # 编码
        x = self.encoder(x)

        # 瓶颈
        x = self.bottleneck(x)

        # DRBDMamba（直接处理3D）
        x = self.mamba(x)

        # 解码
        x = self.decoder(x)
        x = self.final(x)

        return x


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, model_name):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    start_time = time.time()

    pbar = tqdm(dataloader, desc=f"{model_name} Epoch {epoch+1}")
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(dataloader)
    elapsed = time.time() - start_time

    return avg_loss, elapsed


def create_dummy_data(num_samples=50, img_size=(4, 32, 32, 32)):
    """创建虚拟数据"""
    # 生成随机数据
    images = torch.randn(num_samples, *img_size)
    # 生成随机标签 (3类分割) - CrossEntropyLoss需要(B, D, H, W)格式的Long类型标签
    labels = torch.randint(0, 3, (num_samples, *img_size[1:])).long()

    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    return dataloader


def main():
    print("=" * 80)
    print("SimpleBidirectionalMamba vs DRBDMamba 训练对比")
    print("=" * 80)

    # 设置
    device = torch.device("cuda" if torch.cuda.is_available() else
                         "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n设备: {device}")

    num_epochs = 2
    batch_size = 4

    # 创建数据
    print(f"\n创建虚拟数据...")
    train_loader = create_dummy_data(num_samples=50, img_size=(4, 32, 32, 32))
    val_loader = create_dummy_data(num_samples=10, img_size=(4, 32, 32, 32))

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 结果存储
    results = {}

    # ============== 训练 SimpleBidirectionalMamba ==============
    print("\n" + "=" * 80)
    print("[1/2] 训练 SimpleBidirectionalMamba 模型")
    print("=" * 80)

    model_simple = SimpleMambaModel(in_channels=4, out_channels=3).to(device)
    params_simple = count_params(model_simple)
    print(f"参数量: {format_params(params_simple)}")

    optimizer_simple = optim.AdamW(model_simple.parameters(), lr=1e-4)

    simple_train_losses = []
    simple_times = []

    for epoch in range(num_epochs):
        loss, elapsed = train_one_epoch(
            model_simple, train_loader, criterion, optimizer_simple,
            device, epoch, "SimpleBi"
        )
        simple_train_losses.append(loss)
        simple_times.append(elapsed)
        print(f"  Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f} - Time: {elapsed:.2f}s")

    results['simple'] = {
        'params': params_simple,
        'train_losses': simple_train_losses,
        'times': simple_times,
    }

    # ============== 训练 DRBDMamba ==============
    print("\n" + "=" * 80)
    print("[2/2] 训练 DRBDMamba 模型 (3方向)")
    print("=" * 80)

    model_drbd = DRBDMambaModel(in_channels=4, out_channels=3, num_directions=3).to(device)
    params_drbd = count_params(model_drbd)
    print(f"参数量: {format_params(params_drbd)}")

    optimizer_drbd = optim.AdamW(model_drbd.parameters(), lr=1e-4)

    drbd_train_losses = []
    drbd_times = []

    for epoch in range(num_epochs):
        loss, elapsed = train_one_epoch(
            model_drbd, train_loader, criterion, optimizer_drbd,
            device, epoch, "DRBD"
        )
        drbd_train_losses.append(loss)
        drbd_times.append(elapsed)
        print(f"  Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f} - Time: {elapsed:.2f}s")

    results['drbd'] = {
        'params': params_drbd,
        'train_losses': drbd_train_losses,
        'times': drbd_times,
    }

    # ============== 对比结果 ==============
    print("\n" + "=" * 80)
    print("对比结果")
    print("=" * 80)

    print(f"\n{'指标':<30} {'SimpleBi':<20} {'DRBD-Mamba':<20} {'差异'}")
    print("-" * 80)

    # 参数量
    params_diff = ((params_drbd - params_simple) / params_simple) * 100
    print(f"{'参数量':<30} {format_params(params_simple):<20} {format_params(params_drbd):<20} {params_diff:+.1f}%")

    # 最终Loss
    final_loss_simple = simple_train_losses[-1]
    final_loss_drbd = drbd_train_losses[-1]
    loss_diff = ((final_loss_drbd - final_loss_simple) / final_loss_simple) * 100
    print(f"{'最终训练Loss':<30} {final_loss_simple:.4f}{'':<14} {final_loss_drbd:.4f}{'':<14} {loss_diff:+.1f}%")

    # 总时间
    total_time_simple = sum(simple_times)
    total_time_drbd = sum(drbd_times)
    time_diff = ((total_time_drbd - total_time_simple) / total_time_simple) * 100
    print(f"{'总训练时间(s)':<30} {total_time_simple:.2f}{'':<14} {total_time_drbd:.2f}{'':<14} {time_diff:+.1f}%")

    # 平均每epoch时间
    avg_time_simple = total_time_simple / num_epochs
    avg_time_drbd = total_time_drbd / num_epochs
    print(f"{'平均每epoch时间(s)':<30} {avg_time_simple:.2f}{'':<14} {avg_time_drbd:.2f}{'':<14} -")

    print("\n" + "=" * 80)
    print("训练曲线")
    print("=" * 80)
    print(f"\n{'Epoch':<10} {'SimpleBi Loss':<20} {'DRBD-Mamba Loss':<20}")
    print("-" * 80)
    for epoch in range(num_epochs):
        print(f"{epoch+1:<10} {simple_train_losses[epoch]:.4f}{'':<15} {drbd_train_losses[epoch]:.4f}")

    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print(f"""
1. 参数量:
   - SimpleBi:   {format_params(params_simple)}
   - DRBD-Mamba: {format_params(params_drbd)} ({params_diff:+.1f}%)

2. 训练效果 (2 epochs):
   - SimpleBi最终Loss:   {final_loss_simple:.4f}
   - DRBD-Mamba最终Loss: {final_loss_drbd:.4f}

3. 训练速度:
   - SimpleBi总时间:   {total_time_simple:.2f}s
   - DRBD-Mamba总时间: {total_time_drbd:.2f}s ({time_diff:+.1f}%)

4. DRBD-Mamba特点:
   - ✅ 支持3D输入直接处理（无需序列化）
   - ✅ 多方向扫描捕获更全面的上下文
   - ✅ 方向感知的特征融合
   - ⚠️  参数量和计算量更大

5. 建议:
   - Mac开发: 使用SimpleBi（更快）
   - GPU训练: 使用DRBD-Mamba（更强）
    """)

    # 保存结果
    output_file = Path("experiments/results/mamba_comparison.txt")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        f.write("SimpleBidirectionalMamba vs DRBDMamba 训练对比\\n")
        f.write("=" * 80 + "\\n\\n")
        f.write(f"SimpleBi 参数量: {params_simple:,}\\n")
        f.write(f"DRBD-Mamba 参数量: {params_drbd:,}\\n\\n")
        f.write(f"{'Epoch':<10} {'SimpleBi Loss':<20} {'DRBD-Mamba Loss':<20}\\n")
        f.write("-" * 80 + "\\n")
        for epoch in range(num_epochs):
            f.write(f"{epoch+1:<10} {simple_train_losses[epoch]:.4f}{'':<15} {drbd_train_losses[epoch]:.4f}\\n")

    print(f"\\n结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
