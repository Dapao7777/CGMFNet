import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config, prepare_output_dirs, save_config_json
from models import build_model
from units.Preprocessing import (
    PreprocessConfig,
    HSIPatchDataset,
    load_hsi_mat,
    preprocess_hsi_for_training,
)
from utils.seed import set_seed
from utils.metrics import compute_classification_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train CGMFNet on hyperspectral datasets.")
    parser.add_argument("--dataset", type=str, default=None, choices=["IP", "PU", "SA","WLK"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_components", type=int, default=None)
    parser.add_argument("--reduction_method", type=str, default=None, choices=["fa", "pca", "none"])
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--test_ratio", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    return parser.parse_args()


def update_config_from_args(cfg: Config, args) -> Config:
    for key in [
        "dataset",
        "model_name",
        "epochs",
        "batch_size",
        "lr",
        "num_components",
        "reduction_method",
        "window_size",
        "test_ratio",
        "val_ratio",
        "device",
        "num_workers",
    ]:
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value)
    return cfg


def get_device(device_str: str) -> torch.device:
    if device_str == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device("cpu")


def print_cuda_info():
    print("[INFO] torch version      :", torch.__version__)
    print("[INFO] cuda available     :", torch.cuda.is_available())
    print("[INFO] torch cuda version :", torch.version.cuda)
    print("[INFO] device count       :", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("[INFO] gpu name           :", torch.cuda.get_device_name(0))


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_history_csv(history: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(history) == 0:
        return

    fieldnames = list(history[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def save_checkpoint(
    path: Path,
    epoch: int,
    model,
    optimizer,
    scheduler,
    best_metrics: Dict[str, float],
    cfg: Config,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_metrics": best_metrics,
        "config": cfg.to_dict(),
    }
    torch.save(checkpoint, path)


def is_better(current: Dict[str, float], best: Dict[str, float]) -> bool:
    """
    综合比较:
    1) OA 更高优先
    2) OA 相同则 AA 更高优先
    3) AA 相同则 Kappa 更高优先
    """
    if current["OA"] > best["OA"]:
        return True
    if current["OA"] < best["OA"]:
        return False

    if current["AA"] > best["AA"]:
        return True
    if current["AA"] < best["AA"]:
        return False

    if current["Kappa"] > best["Kappa"]:
        return True

    return False


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, total_epochs):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    pbar = tqdm(loader, desc=f"Train {epoch:03d}/{total_epochs}", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_num += batch_size

        avg_loss = total_loss / total_num
        avg_acc = total_correct / total_num
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    avg_loss = total_loss / total_num
    avg_acc = total_correct / total_num
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="Eval"):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_num = 0

    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc=desc, leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        preds = logits.argmax(dim=1)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == y).sum().item()
        total_num += batch_size

        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

        avg_loss = total_loss / total_num
        avg_acc = total_correct / total_num
        pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

    avg_loss = total_loss / total_num
    avg_acc = total_correct / total_num
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    return avg_loss, avg_acc, all_targets, all_preds


def main():
    args = parse_args()
    cfg = update_config_from_args(Config(), args)
    cfg.validate()

    set_seed(cfg.seed, deterministic=False)
    print_cuda_info()

    run_name = cfg.make_run_name()
    ckpt_dir, result_dir = prepare_output_dirs(run_name)
    save_config_json(cfg, ckpt_dir / "train_config.json")
    save_config_json(cfg, result_dir / "train_config.json")

    device = get_device(cfg.device)
    print(f"[INFO] Run name      : {run_name}")
    print(f"[INFO] Device        : {device}")
    print(f"[INFO] Checkpoint dir: {ckpt_dir}")
    print(f"[INFO] Result dir    : {result_dir}")

    # -----------------------------
    # Load data (With Smart Caching)
    # -----------------------------
    cache_dir = Path("data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 构建缓存文件名（包含所有影响数据的配置，只要配置变了就会自动重新生成）
    cache_name = f"{cfg.dataset}_{cfg.reduction_method}{cfg.num_components}_ws{cfg.window_size}_tr{cfg.test_ratio}_seed{cfg.seed}.pt"
    cache_path = cache_dir / cache_name

    if cache_path.exists():
        print(f"[INFO] ⚡ 找到缓存数据，正在极速加载: {cache_name}")
        data_dict = torch.load(cache_path)
    else:
        print(f"[INFO] ⏳ 未找到缓存，正在进行 {cfg.reduction_method.upper()} 降维和切片 (这可能需要几分钟)...")
        data_path, label_path, data_key, label_key = cfg.get_dataset_paths()
        X, y = load_hsi_mat(
            data_path=str(data_path),
            label_path=str(label_path),
            data_key=data_key,
            label_key=label_key,
        )

        preprocess_cfg = PreprocessConfig(
            window_size=cfg.window_size,
            reduction_method=cfg.reduction_method,
            num_components=cfg.num_components,
            test_ratio=cfg.test_ratio,
            val_ratio=cfg.val_ratio,
            random_state=cfg.seed,
            remove_zero_labels=cfg.remove_zero_labels,
            standardize=cfg.standardize,
            transpose_to_nchw=cfg.transpose_to_nchw,
        )

        data_dict = preprocess_hsi_for_training(X, y, preprocess_cfg)

        # 将处理好的数据字典保存到本地
        torch.save(data_dict, cache_path)
        print(f"[INFO] ✅ 预处理完成，数据已永久归档至: {cache_path}")

    train_dataset = HSIPatchDataset(data_dict["X_train"], data_dict["y_train"], input_format="NCHW")
    test_dataset = HSIPatchDataset(data_dict["X_test"], data_dict["y_test"], input_format="NCHW")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    in_channels = data_dict["X_train"].shape[1]
    num_classes = cfg.get_num_classes()

    print(f"[INFO] Train shape   : {data_dict['X_train'].shape}")
    print(f"[INFO] Test shape    : {data_dict['X_test'].shape}")
    print(f"[INFO] In channels   : {in_channels}")
    print(f"[INFO] Num classes   : {num_classes}")

    # -----------------------------
    # Build model
    # -----------------------------
    model = build_model(cfg.model_name, in_channels, num_classes, window_size=cfg.window_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.step_size,
        gamma=cfg.gamma,
    )

    history = []
    start_time = time.time()

    best_metrics = {
        "epoch": -1,
        "OA": -1.0,
        "AA": -1.0,
        "Kappa": -1.0,
        "test_loss": float("inf"),
        "test_acc": -1.0,
    }

    # -----------------------------
    # Training loop
    # -----------------------------
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, cfg.epochs
        )

        test_loss, test_acc, y_true, y_pred = evaluate(
            model, test_loader, criterion, device, desc=f"Test  {epoch:03d}/{cfg.epochs}"
        )
        metrics = compute_classification_metrics(y_true, y_pred)

        current_metrics = {
            "epoch": epoch,
            "OA": float(metrics["OA"]),
            "AA": float(metrics["AA"]),
            "Kappa": float(metrics["Kappa"]),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
        }

        improved = is_better(current_metrics, best_metrics)

        if improved:
            best_metrics = current_metrics.copy()
            save_checkpoint(
                ckpt_dir / "best_model.pth",
                epoch,
                model,
                optimizer,
                scheduler,
                best_metrics,
                cfg,
            )
            save_flag = "YES"
        else:
            save_flag = "NO"

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "test_loss": round(test_loss, 6),
            "test_acc": round(test_acc, 6),
            "OA": round(metrics["OA"], 6),
            "AA": round(metrics["AA"], 6),
            "Kappa": round(metrics["Kappa"], 6),
            "best_OA": round(best_metrics["OA"], 6),
            "best_AA": round(best_metrics["AA"], 6),
            "best_Kappa": round(best_metrics["Kappa"], 6),
            "best_epoch": best_metrics["epoch"],
            "saved": save_flag,
            "lr": current_lr,
        }
        history.append(record)

        print(
            f"[Epoch {epoch:03d}/{cfg.epochs}] "
            f"train_loss={train_loss:.6f} "
            f"train_acc={train_acc:.6f} | "
            f"test_loss={test_loss:.6f} "
            f"test_acc={test_acc:.6f} "
            f"OA={metrics['OA']:.6f} "
            f"AA={metrics['AA']:.6f} "
            f"Kappa={metrics['Kappa']:.6f} | "
            f"best_epoch={best_metrics['epoch']} "
            f"best_OA={best_metrics['OA']:.6f} "
            f"save={save_flag}"
        )

    elapsed = time.time() - start_time

    # -----------------------------
    # Load best model and final test
    # -----------------------------
    best_ckpt = torch.load(ckpt_dir / "best_model.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    final_test_loss, final_test_acc, y_true, y_pred = evaluate(
        model, test_loader, criterion, device, desc="Final Test"
    )
    final_metrics = compute_classification_metrics(y_true, y_pred)

    summary = {
        "run_name": run_name,
        "best_epoch": best_metrics["epoch"],
        "best_OA": float(best_metrics["OA"]),
        "best_AA": float(best_metrics["AA"]),
        "best_Kappa": float(best_metrics["Kappa"]),
        "final_test_loss": float(final_test_loss),
        "final_test_acc": float(final_test_acc),
        "OA": float(final_metrics["OA"]),
        "AA": float(final_metrics["AA"]),
        "Kappa": float(final_metrics["Kappa"]),
        "elapsed_seconds": float(elapsed),
        "device": str(device),
    }

    # -----------------------------
    # Save results
    # -----------------------------
    save_history_csv(history, result_dir / "train_history.csv")
    save_json(summary, result_dir / "final_test_metrics.json")
    save_json(summary, ckpt_dir / "final_test_metrics.json")

    np.save(result_dir / "test_y_true.npy", y_true)
    np.save(result_dir / "test_y_pred.npy", y_pred)
    np.save(result_dir / "confusion_matrix.npy", final_metrics["confusion_matrix"])
    np.save(result_dir / "per_class_accuracy.npy", final_metrics["per_class_accuracy"])

    with open(result_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(final_metrics["classification_report_str"])

    with open(result_dir / "final_test_metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"Run Name      : {run_name}\n")
        f.write(f"Device        : {device}\n")
        f.write(f"Best Epoch    : {best_metrics['epoch']}\n")
        f.write(f"Best OA       : {best_metrics['OA']:.6f}\n")
        f.write(f"Best AA       : {best_metrics['AA']:.6f}\n")
        f.write(f"Best Kappa    : {best_metrics['Kappa']:.6f}\n")
        f.write(f"Final Loss    : {final_test_loss:.6f}\n")
        f.write(f"Final Acc     : {final_test_acc:.6f}\n")
        f.write(f"OA            : {final_metrics['OA']:.6f}\n")
        f.write(f"AA            : {final_metrics['AA']:.6f}\n")
        f.write(f"Kappa         : {final_metrics['Kappa']:.6f}\n")
        f.write(f"Elapsed (sec) : {elapsed:.2f}\n\n")
        f.write("Classification Report:\n")
        f.write(final_metrics["classification_report_str"])

    with open(result_dir / "confusion_matrix.txt", "w", encoding="utf-8") as f:
        f.write(np.array2string(final_metrics["confusion_matrix"]))
    # -----------------------------
    # Auto Generate Plots
    # -----------------------------
    try:
        from utils.visualization import plot_confusion_matrix, plot_learning_curves

        cm_path = result_dir / "confusion_matrix.npy"
        cm_fig_path = result_dir / "confusion_matrix_heatmap.png"
        csv_path = result_dir / "train_history.csv"

        plot_confusion_matrix(str(cm_path), str(cm_fig_path))
        plot_learning_curves(str(csv_path), str(result_dir))
        print(f"[INFO] Visualizations generated successfully in {result_dir}")
    except Exception as e:
        print(f"[WARN] Failed to generate visualizations: {e}")

    print("\n[INFO] Training finished.")
    print(f"[INFO] Best epoch : {best_metrics['epoch']}")
    print(f"[INFO] Best OA    : {best_metrics['OA']:.6f}")
    print(f"[INFO] Best AA    : {best_metrics['AA']:.6f}")
    print(f"[INFO] Best Kappa : {best_metrics['Kappa']:.6f}")
    print(f"[INFO] Saved to   : {result_dir}")


if __name__ == "__main__":
    main()