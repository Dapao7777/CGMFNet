import os
import json
import torch
import argparse  # 修复 1：新增导入
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config import Config, find_latest_checkpoint
from models import build_model
from units.Preprocessing import (
    load_hsi_mat, normalize_hsi, reduce_dimensionality, pad_with_zeros
)
from utils import plot_classification_map, set_seed


def infer_full_image(model, X_pad, window_size, batch_size, device, h, w):
    """滑动窗口对整张高光谱图像进行推理"""
    model.eval()
    pred_map = np.zeros((h, w), dtype=np.int64)

    patches = []
    coords = []

    with torch.no_grad():
        for r in tqdm(range(h), desc="Inferring Image Row by Row"):
            for c_idx in range(w):
                # 切割 patch
                patch = X_pad[r:r + window_size, c_idx:c_idx + window_size, :]
                patches.append(patch)
                coords.append((r, c_idx))

                if len(patches) == batch_size:
                    batch_x = np.array(patches, dtype=np.float32)
                    batch_x = np.transpose(batch_x, (0, 3, 1, 2))  # 转为 NCHW
                    batch_x_t = torch.from_numpy(batch_x).to(device)

                    logits = model(batch_x_t)
                    preds = logits.argmax(dim=1).cpu().numpy()

                    for i, (pr, pc) in enumerate(coords):
                        pred_map[pr, pc] = preds[i]

                    patches = []
                    coords = []

        # 处理剩余的 patch
        if len(patches) > 0:
            batch_x = np.array(patches, dtype=np.float32)
            batch_x = np.transpose(batch_x, (0, 3, 1, 2))
            batch_x_t = torch.from_numpy(batch_x).to(device)
            logits = model(batch_x_t)
            preds = logits.argmax(dim=1).cpu().numpy()
            for i, (pr, pc) in enumerate(coords):
                pred_map[pr, pc] = preds[i]

    return pred_map


def main():
    # 1. 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="CGMFNet")
    parser.add_argument("--dataset", type=str, default="SA")
    args = parser.parse_args()

    # 2. 查找最新的 Checkpoint (修复 2：删除了后面硬编码覆盖的那行)
    ckpt_path = find_latest_checkpoint(dataset=args.dataset, model_name=args.model_name)

    if not ckpt_path:
        print(f"[ERROR] No checkpoint found for Dataset: {args.dataset}, Model: {args.model_name}.")
        return

    print(f"[INFO] Found checkpoint: {ckpt_path}")
    result_dir = ckpt_path.parent

    # 3. 读取配置
    config_path = result_dir / "train_config.json"
    with open(config_path, 'r') as f:
        cfg_dict = json.load(f)
    cfg = Config(**cfg_dict)

    set_seed(cfg.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 4. 加载原始数据
    data_path, label_path, data_key, label_key = cfg.get_dataset_paths()
    X, y_gt = load_hsi_mat(str(data_path), str(label_path), data_key, label_key)
    h, w, b = X.shape
    num_classes = cfg.get_num_classes()

    print(f"[INFO] Original Image Shape: {X.shape}")

    # 5. 重新应用与训练完全一致的预处理 (同 Seed 保证 reducer 一致)
    if cfg.standardize:
        X, _ = normalize_hsi(X)
    X_reduced, _ = reduce_dimensionality(X, method=cfg.reduction_method, num_components=cfg.num_components)

    margin = cfg.window_size // 2
    X_pad = pad_with_zeros(X_reduced, margin)

    # 6. 构建并加载模型 (修复 3：补充了 window_size 参数以兼容 HybridSN 等模型)
    in_channels = X_reduced.shape[2]
    model = build_model(cfg.model_name, in_channels, num_classes, window_size=cfg.window_size).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # 7. 开始推理
    pred_map = infer_full_image(model, X_pad, cfg.window_size, cfg.batch_size * 2, device, h, w)
    pred_map_shifted = pred_map + 1  # 把模型输出的 0-15 映射到 1-16

    # 生成 Masked 预测图 (仅显示有 GT 标签的部分，背景置黑)
    pred_map_masked = np.zeros_like(pred_map_shifted)
    mask = (y_gt > 0)
    pred_map_masked[mask] = pred_map_shifted[mask]

    # 8. 绘制并保存图片
    plot_classification_map(y_gt, str(result_dir / f"{cfg.dataset}_GT_Map.png"), num_classes, title="Ground Truth")

    plot_classification_map(pred_map_masked, str(result_dir / f"{cfg.dataset}_{cfg.model_name}_Predict_Masked.png"),
                            num_classes, title=f"{cfg.model_name} Prediction")

    # 保存 numpy 数组备用
    np.save(result_dir / "pred_map_full.npy", pred_map_shifted)
    print(f"\n[SUCCESS] Full classification map for {args.model_name} generated and saved!")


if __name__ == "__main__":
    main()