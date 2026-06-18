# CGMF-Net: Center-Guided Masked Filtering Network for Hyperspectral Image Classification

[English](#english) | [中文](#chinese)

---

<a id="english"></a>
## English

### Introduction

Hyperspectral image (HSI) classification plays a vital role in earth observation, yet it remains fundamentally challenging under real-world constraints: limited labeled samples, mixed pixels, background interference, high-dimensional spectral redundancy, and—most critically—the contamination of center-pixel labels by unreliable neighboring pixels. While existing patch-based methods implicitly assume that surrounding contexts are beneficial, in practice neighbors can act as noise sources that degrade classification at object boundaries.

**CGMF-Net** addresses this problem not by further expanding receptive fields or stacking multi-scale branches, but by establishing a **reliable selective focusing mechanism centered on the target pixel**. The core idea is simple yet effective: *before aggregating spatial–spectral context, first filter out untrustworthy neighbors*.

CGMF-Net introduces a **dual-mask generation** module that simultaneously produces a spatial mask and a spectral mask, followed by element-wise **masked filtering** on the feature map. This center-guided design selectively suppresses irrelevant or misleading signals while preserving discriminative information, yielding significant accuracy gains especially at class boundaries and in small-sample regimes.

### Key Innovations

- **Center-Guided Selective Focusing**: A masking mechanism that evaluates spatial and spectral relevance relative to the center pixel, filtering out contaminating neighbors before context aggregation.
- **Dual-Mask Architecture**: Independent spatial and spectral mask branches work in parallel, each specialized in capturing different dimensions of feature reliability.
- **Optimal Accuracy–Efficiency Trade-off**: Despite a modest computational overhead (~7.07 ms/patch) introduced by the sophisticated masking mechanism, CGMF-Net remains well within the real-time processing threshold while achieving superior overall accuracy, particularly at challenging boundary regions.

### Supported Models

CGMF-Net serves as the flagship model, with six strong baselines available for comparison:

| Model | Paper / Source | Key Trait |
|---|---|---|
| **CGMFNet** | Ours | Center-guided dual-mask filtering |
| **MSNCA** | — | Multi-scale neighbor correlation attention |
| **HybridSN** | IEEE GRSL (2020) | Hybrid 3D-2D CNN for HSI |
| **A2S2KResNet** | IEEE TGRS (2021) | Adaptive spectral-spatial kernels with ResNet |
| **DAMNet** | — | Dual-attention mechanism |
| **CTMixer** | — | CNN-Transformer hybrid mixer |
| **SSFTTnet** | — | Spectral-spatial feature tokenized transformer |

### Supported Datasets

| Dataset | Abbrev. | Spatial Size | Bands | Classes |
|---|---|---|---|---|
| Indian Pines | IP | 145 × 145 | 200 | 16 |
| Pavia University | PU | 610 × 340 | 103 | 9 |
| Salinas | SA | 512 × 217 | 204 | 16 |
| WHU-Hi-LongKou | WLK | 550 × 400 | 270 | 9 |

### Environment

- **Python** ≥ 3.8
- **PyTorch** ≥ 1.10 (CUDA recommended)
- **numpy**, **scipy**, **scikit-learn**
- **einops**, **thop** (for FLOPs computation)
- **seaborn**, **matplotlib** (for visualization)

Install dependencies:

```bash
pip install torch numpy scipy scikit-learn einops thop seaborn matplotlib tqdm pandas
```

### Quick Start

#### 1. Data Preparation

Place the `.mat` dataset files under `data/`. The directory should contain:

```
data/
├── Indian_pines_corrected.mat
├── Indian_pines_gt.mat
├── PaviaU.mat
├── PaviaU_gt.mat
├── Salinas_corrected.mat
├── Salinas_gt.mat
├── WHU_Hi_LongKou.mat
└── WHU_Hi_LongKou_gt.mat
```

#### 2. Train a Single Model

Train CGMFNet on the default dataset (Salinas):

```bash
python train.py --dataset SA --model_name CGMFNet
```

Override key hyperparameters:

```bash
python train.py --dataset IP --model_name CGMFNet \
    --epochs 50 --batch_size 64 --lr 0.001 \
    --window_size 15 --reduction_method fa --num_components 3
```

#### 3. Generate Full-Scene Classification Maps

After training, generate classification maps for the entire HSI scene:

```bash
python generate_maps.py --dataset SA --model_name CGMFNet
```

#### 4. Run Batch Experiments

Run multiple model × dataset combinations automatically:

```bash
python run_experiments.py
```

### Configuration

All parameters are centralized in `config.py` using Python dataclasses. Key configuration options:

| Parameter | Default | Description |
|---|---|---|
| `dataset` | `"SA"` | Dataset: `IP`, `PU`, `SA`, `WLK` |
| `model_name` | `"CGMFNet"` | Model to train |
| `window_size` | `15` | Spatial patch size (odd) |
| `reduction_method` | `"fa"` | Dimensionality reduction: `fa`, `pca`, `none` |
| `num_components` | `3` | Reduced spectral components |
| `test_ratio` | `0.97` | Ratio of test samples |
| `epochs` | `30` | Training epochs |
| `batch_size` | `64` | Batch size |
| `lr` | `1e-3` | Learning rate |
| `seed` | `42` | Random seed |

Parameters can also be overridden via command-line arguments (see `train.py --help`).

### Project Structure

```
CGMFNet/
├── config.py              # Centralized configuration
├── train.py               # Training script
├── generate_maps.py       # Full-scene classification map generation
├── run_experiments.py     # Batch experiment runner
├── models/
│   ├── __init__.py        # Model registry & build_model()
│   ├── cgmf_net.py        # CGMFNet implementation
│   ├── msnca.py           # MSNCA baseline
│   ├── HybridSN.py        # HybridSN baseline
│   ├── A2S2KResNet.py     # A2S2KResNet baseline
│   ├── DAMNet.py          # DAMNet baseline
│   ├── CTMixer.py         # CTMixer baseline
│   └── SSFTTnet.py        # SSFTTnet baseline
├── units/
│   └── Preprocessing.py   # HSI data loading, preprocessing, patch extraction
├── utils/
│   ├── __init__.py
│   ├── metrics.py         # OA, AA, Kappa, per-class accuracy
│   ├── visualization.py   # Classification map rendering
│   ├── seed.py            # Deterministic random seeding
│   └── efficiency.py      # FLOPs, parameter count, latency measurement
├── data/                  # Datasets (.mat files)
├── .gitignore
└── README.md
```

### Citation

If you find this work useful, please cite:

```
@article{cgmfnet2025,
  title     = {CGMF-Net: Center-Guided Masked Filtering Network for Hyperspectral Image Classification},
  author    = {},
  journal   = {},
  year      = {2025}
}
```

### License

This project is released under the [MIT License](LICENSE).

---

<a id="chinese"></a>
## 中文

### 简介

高光谱图像（HSI）分类是地球观测领域的关键技术，但在真实场景中始终面临严峻挑战：标注样本稀缺、混合像元、背景干扰、高维光谱冗余，以及最为关键的——中心像素标签被不可靠邻域像素污染。现有基于图像块的方法通常隐含假设邻域信息总是有益的，然而在实际边界区域，邻域像素往往成为噪声源，直接恶化分类精度。

**CGMF-Net** 并未试图通过进一步扩大感受野或堆叠多尺度分支来应对上述问题，而是围绕目标像素建立了一种**可靠的选择性聚焦机制**。其核心思想简洁而高效：**在聚合空间-光谱上下文之前，先过滤掉不可信的邻域**。

CGMF-Net 设计了**双重掩码生成模块**，同时产出一张空间掩码和一张光谱掩码，并以此对特征图进行逐元素**掩码过滤**。这种以中心像素为导向的设计能够选择性抑制无关或误导性信号，同时保留具有判别力的信息，在类别边界和小样本条件下均能获得显著的精度提升。

### 核心创新点

- **中心导向的选择性聚焦**：一种以中心像素为基准评估空间与光谱相关性的掩码机制，在上下文聚合之前滤除污染邻域。
- **双重掩码架构**：独立的空间掩码分支与光谱掩码分支并行工作，分别捕获不同维度的特征可靠性。
- **最优精度-效率平衡**：尽管精密的掩码机制带来了一定的计算开销（约 7.07 ms/patch），CGMF-Net 仍完全满足实时监测（Real-time Monitoring）的阈值要求，同时在具有挑战性的边界区域实现显著的精度提升。

### 支持模型列表

CGMF-Net 为核心模型，同时提供六个强基线模型用于对比：

| 模型 | 来源 | 特点 |
|---|---|---|
| **CGMFNet** | 本文 | 中心导向的双重掩码滤波 |
| **MSNCA** | — | 多尺度邻域相关性注意力 |
| **HybridSN** | IEEE GRSL (2020) | 3D-2D 混合 CNN |
| **A2S2KResNet** | IEEE TGRS (2021) | 自适应光谱-空间核 + ResNet |
| **DAMNet** | — | 双重注意力机制 |
| **CTMixer** | — | CNN-Transformer 混合架构 |
| **SSFTTnet** | — | 光谱-空间特征 Token 化 Transformer |

### 支持的数据集

| 数据集 | 缩写 | 空间尺寸 | 波段数 | 类别数 |
|---|---|---|---|---|
| Indian Pines | IP | 145 × 145 | 200 | 16 |
| Pavia University | PU | 610 × 340 | 103 | 9 |
| Salinas | SA | 512 × 217 | 204 | 16 |
| WHU-Hi-LongKou | WLK | 550 × 400 | 270 | 9 |

### 环境依赖

- **Python** ≥ 3.8
- **PyTorch** ≥ 1.10（推荐 CUDA）
- **numpy**, **scipy**, **scikit-learn**
- **einops**, **thop**（FLOPs 计算）
- **seaborn**, **matplotlib**（可视化）

安装依赖：

```bash
pip install torch numpy scipy scikit-learn einops thop seaborn matplotlib tqdm pandas
```

### 快速开始

#### 1. 数据准备

将 `.mat` 数据集文件放入 `data/` 目录：

```
data/
├── Indian_pines_corrected.mat
├── Indian_pines_gt.mat
├── PaviaU.mat
├── PaviaU_gt.mat
├── Salinas_corrected.mat
├── Salinas_gt.mat
├── WHU_Hi_LongKou.mat
└── WHU_Hi_LongKou_gt.mat
```

#### 2. 训练单个模型

在默认数据集（Salinas）上训练 CGMFNet：

```bash
python train.py --dataset SA --model_name CGMFNet
```

覆盖关键超参数：

```bash
python train.py --dataset IP --model_name CGMFNet \
    --epochs 50 --batch_size 64 --lr 0.001 \
    --window_size 15 --reduction_method fa --num_components 3
```

#### 3. 生成全图分类结果

训练完成后生成整幅 HSI 场景的分类图：

```bash
python generate_maps.py --dataset SA --model_name CGMFNet
```

#### 4. 批量实验

自动执行多个模型 × 数据集的组合实验：

```bash
python run_experiments.py
```

### 项目结构

```
CGMFNet/
├── config.py              # 集中配置管理
├── train.py               # 训练脚本
├── generate_maps.py       # 全图分类图生成
├── run_experiments.py     # 批量实验运行器
├── models/                # 模型实现
├── units/                 # 数据预处理与加载
├── utils/                 # 评估指标、可视化、效率分析工具
├── data/                  # 数据集
├── .gitignore
└── README.md
```

### 许可证

本项目基于 [MIT License](LICENSE) 发布。
