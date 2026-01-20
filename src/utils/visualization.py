"""
预测可视化工具

用于保存3D医学图像分割预测的切片可视化。
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


class PredictionVisualizer:
    """
    3D分割预测可视化工具

    功能:
    - 保存3D体积的中心切片
    - 对比ground truth和预测
    - 支持多通道标签可视化 (ET, TC, WT)
    """

    def __init__(
        self,
        save_dir: str | Path = "experiments/visualizations",
        dpi: int = 100,
        figsize: tuple[int, int] = (15, 5),
    ):
        """
        初始化可视化工具

        Args:
            save_dir: 保存目录
            dpi: 图像分辨率
            figsize: 图像大小 (宽, 高)
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.figsize = figsize

    def save_prediction_slice(
        self,
        image: torch.Tensor | np.ndarray,
        label: torch.Tensor | np.ndarray,
        pred: torch.Tensor | np.ndarray,
        slice_idx: Optional[int] = None,
        patient_id: str = "sample",
        view: str = "axial",
    ) -> Path:
        """
        保存预测切片的可视化

        Args:
            image: 输入图像 (C, D, H, W) 或 (D, H, W)
            label: Ground truth标签 (C, D, H, W) 或 (D, H, W)
            pred: 预测标签 (C, D, H, W) 或 (D, H, W)
            slice_idx: 切片索引，None表示中心切片
            patient_id: 患者ID
            view: 视图方向 ('axial', 'sagittal', 'coronal')

        Returns:
            保存的图像路径
        """
        # 转换为numpy
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        # 移除batch维度
        if image.ndim == 5:  # (B, C, D, H, W)
            image = image[0]
        if label.ndim == 5:
            label = label[0]
        if pred.ndim == 5:
            pred = pred[0]

        # 移除channel维度 (取第一个通道用于显示)
        if image.ndim == 4:  # (C, D, H, W)
            image = image[0]  # T1c
        if label.ndim == 4:
            label = label[0]  # ET label
        if pred.ndim == 4:
            pred = pred[0]  # ET pred

        D, H, W = image.shape

        # 确定切片索引
        if slice_idx is None:
            if view == "axial":
                slice_idx = D // 2
            elif view == "sagittal":
                slice_idx = W // 2
            elif view == "coronal":
                slice_idx = H // 2
            else:
                raise ValueError(f"Unknown view: {view}")

        # 提取切片
        if view == "axial":
            img_slice = image[slice_idx, :, :]
            label_slice = label[slice_idx, :, :]
            pred_slice = pred[slice_idx, :, :]
        elif view == "sagittal":
            img_slice = image[:, :, slice_idx]
            label_slice = label[:, :, slice_idx]
            pred_slice = pred[:, :, slice_idx]
        elif view == "coronal":
            img_slice = image[:, slice_idx, :]
            label_slice = label[:, slice_idx, :]
            pred_slice = pred[:, slice_idx, :]
        else:
            raise ValueError(f"Unknown view: {view}")

        # 创建图像
        fig, axes = plt.subplots(1, 3, figsize=self.figsize)

        # 输入图像
        axes[0].imshow(img_slice, cmap="gray")
        axes[0].set_title(f"Input ({view.title()} slice {slice_idx})")
        axes[0].axis("off")

        # Ground truth
        axes[1].imshow(img_slice, cmap="gray")
        axes[1].imshow(label_slice, cmap="jet", alpha=0.3)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")

        # 预测
        axes[2].imshow(img_slice, cmap="gray")
        axes[2].imshow(pred_slice, cmap="jet", alpha=0.3)
        axes[2].set_title("Prediction")
        axes[2].axis("off")

        plt.tight_layout()

        # 保存
        filename = self.save_dir / f"{patient_id}_{view}_slice{slice_idx}.png"
        plt.savefig(filename, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        return filename

    def save_all_regions(
        self,
        image: torch.Tensor | np.ndarray,
        label: torch.Tensor | np.ndarray,
        pred: torch.Tensor | np.ndarray,
        patient_id: str = "sample",
        view: str = "axial",
    ) -> list[Path]:
        """
        保存所有肿瘤区域 (ET, TC, WT) 的可视化

        Args:
            image: 输入图像 (C, D, H, W) 或 (D, H, W)
            label: Ground truth (3, D, H, W) - ET, TC, WT
            pred: 预测 (3, D, H, W) - ET, TC, WT
            patient_id: 患者ID
            view: 视图方向

        Returns:
            保存的图像路径列表
        """
        # 转换为numpy
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()

        # 移除batch维度
        if image.ndim == 5:
            image = image[0]
        if label.ndim == 5:
            label = label[0]
        if pred.ndim == 5:
            pred = pred[0]

        region_names = ["ET", "TC", "WT"]
        paths = []

        # 为每个区域创建可视化
        for i, region_name in enumerate(region_names):
            label_region = label[i]  # (D, H, W)
            pred_region = pred[i]

            # 取第一个模态用于显示背景
            if image.ndim == 4:
                background = image[0]
            else:
                background = image

            # 创建图像
            fig, axes = plt.subplots(1, 3, figsize=self.figsize)

            # 确定切片
            if view == "axial":
                slice_idx = background.shape[0] // 2
                bg_slice = background[slice_idx, :, :]
                label_slice = label_region[slice_idx, :, :]
                pred_slice = pred_region[slice_idx, :, :]
            elif view == "sagittal":
                slice_idx = background.shape[2] // 2
                bg_slice = background[:, :, slice_idx]
                label_slice = label_region[:, :, slice_idx]
                pred_slice = pred_region[:, :, slice_idx]
            elif view == "coronal":
                slice_idx = background.shape[1] // 2
                bg_slice = background[:, slice_idx, :]
                label_slice = label_region[:, slice_idx, :]
                pred_slice = pred_region[:, slice_idx, :]
            else:
                raise ValueError(f"Unknown view: {view}")

            # 输入图像
            axes[0].imshow(bg_slice, cmap="gray")
            axes[0].set_title(f"Input - {region_name}")
            axes[0].axis("off")

            # Ground truth
            axes[1].imshow(bg_slice, cmap="gray")
            axes[1].imshow(label_slice, cmap="jet", alpha=0.3)
            axes[1].set_title(f"GT - {region_name}")
            axes[1].axis("off")

            # 预测
            axes[2].imshow(bg_slice, cmap="gray")
            axes[2].imshow(pred_slice, cmap="jet", alpha=0.3)
            axes[2].set_title(f"Pred - {region_name}")
            axes[2].axis("off")

            plt.tight_layout()

            # 保存
            filename = self.save_dir / f"{patient_id}_{region_name}_{view}_slice{slice_idx}.png"
            plt.savefig(filename, dpi=self.dpi, bbox_inches="tight")
            plt.close()
            paths.append(filename)

        return paths


def visualize_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    preds: torch.Tensor,
    save_dir: str | Path = "experiments/visualizations",
    num_samples: int = 4,
) -> list[Path]:
    """
    可视化一个batch的预测

    Args:
        images: 输入图像 (B, C, D, H, W)
        labels: Ground truth (B, 3, D, H, W)
        preds: 预测 (B, 3, D, H, W)
        save_dir: 保存目录
        num_samples: 可视化样本数

    Returns:
        保存的图像路径列表
    """
    visualizer = PredictionVisualizer(save_dir=save_dir)
    paths = []

    num_samples = min(num_samples, images.shape[0])

    for i in range(num_samples):
        # 保存每个区域的轴向切片
        region_paths = visualizer.save_all_regions(
            image=images[i],
            label=labels[i],
            pred=preds[i],
            patient_id=f"batch_{i}",
            view="axial",
        )
        paths.extend(region_paths)

    return paths


# 便捷函数
def save_prediction_comparison(
    image: torch.Tensor,
    label: torch.Tensor,
    pred: torch.Tensor,
    save_path: str | Path,
    slice_idx: Optional[int] = None,
) -> Path:
    """
    快速保存单张预测对比图

    Args:
        image: 输入图像
        label: Ground truth
        pred: 预测
        save_path: 保存路径
        slice_idx: 切片索引

    Returns:
        保存的图像路径
    """
    visualizer = PredictionVisualizer(
        save_dir=Path(save_path).parent,
    )

    patient_id = Path(save_path).stem

    return visualizer.save_prediction_slice(
        image=image,
        label=label,
        pred=pred,
        slice_idx=slice_idx,
        patient_id=patient_id,
    )
