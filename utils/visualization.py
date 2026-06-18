import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.ticker import MaxNLocator

__all__ = ["plot_confusion_matrix", "plot_learning_curves", "plot_classification_map"]

# 高光谱标准配色卡 (第0个是黑色背景，后面16个是类别颜色)
HSI_COLORS = [
    '#000000',  # 0: Background (Black)
    '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
    '#800000', '#008000', '#000080', '#808000', '#800080', '#008080',
    '#FFA500', '#A52A2A', '#808080', '#D3D3D3', '#FFC0CB', '#F5DEB3'
]


def plot_confusion_matrix(matrix_path: str, save_path: str, class_names: list = None):
    """
    绘制并保存混淆矩阵热力图。
    建议 save_path 以 .pdf 或 .svg 结尾以获得矢量图。
    """
    if not os.path.exists(matrix_path):
        print(f"[ERROR] Cannot find {matrix_path}")
        return

    cm = np.load(matrix_path)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    if class_names is None:
        class_names = [str(i) for i in range(1, cm.shape[0] + 1)]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Recall'},
                annot_kws={"size": 9})

    plt.title('Normalized Confusion Matrix', fontsize=14, pad=15)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()

    # 自动识别后缀保存（支持 .pdf, .svg, .eps, .png 等）
    plt.savefig(save_path, bbox_inches='tight', dpi=600)
    plt.close()
    print(f"[INFO] Confusion matrix saved to {save_path}")


def plot_learning_curves(csv_path: str, save_dir: str):
    """
    绘制 Loss 和 Accuracy 收敛曲线，并同时保存 PDF 和 SVG 格式。
    """
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    epochs = df['epoch']

    # ================= 绘制 Accuracy 曲线 =================
    plt.figure(figsize=(8, 6))
    ax_acc = plt.gca()
    plt.plot(epochs, df['train_acc'], label='Train Accuracy', color='#1f77b4', linewidth=2)
    plt.plot(epochs, df['test_acc'], label='Test Accuracy', color='#ff7f0e', linewidth=2)
    plt.title('Model Accuracy over Epochs', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)

    ax_acc.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    # 同时保存两种高清格式
    plt.savefig(os.path.join(save_dir, 'accuracy_curve.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'accuracy_curve.svg'), bbox_inches='tight')
    plt.close()

    # ================= 绘制 Loss 曲线 =================
    plt.figure(figsize=(8, 6))
    ax_loss = plt.gca()
    plt.plot(epochs, df['train_loss'], label='Train Loss', color='#1f77b4', linewidth=2)
    plt.plot(epochs, df['test_loss'], label='Test Loss', color='#ff7f0e', linewidth=2)
    plt.title('Model Loss over Epochs', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)

    ax_loss.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    # 同时保存两种高清格式
    plt.savefig(os.path.join(save_dir, 'loss_curve.pdf'), bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'loss_curve.svg'), bbox_inches='tight')
    plt.close()
    print(f"[INFO] Learning curves saved as PDF and SVG in {save_dir}")


def plot_classification_map(map_array: np.ndarray, save_path: str, num_classes: int, title: str = ""):
    """
    绘制地物分类全图并上色。
    对于分类图，由于像素较多，建议 save_path 使用 .pdf 或 .png (DPI=600)。
    """
    colors = HSI_COLORS[:num_classes + 1]
    cmap = mcolors.ListedColormap(colors)
    bounds = np.arange(len(colors) + 1) - 0.5
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    plt.figure(figsize=(8, 8))
    plt.imshow(map_array, cmap=cmap, norm=norm, interpolation='none')
    plt.axis('off')
    if title:
        plt.title(title, fontsize=16, pad=10)

    plt.tight_layout()
    # 增加 dpi 以确保 PDF 内部的像素渲染也足够清晰
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.05, dpi=600)
    plt.close()
    print(f"[INFO] Classification map saved to {save_path}")