from typing import Dict, Any, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    accuracy_score,
)


__all__ = [
    "compute_confusion_matrix",
    "compute_overall_accuracy",
    "compute_average_accuracy",
    "compute_kappa",
    "compute_classification_metrics",
    "classification_report_dict",
    "classification_report_str",
]


def _to_numpy(x) -> np.ndarray:
    """
    Convert input to a 1D numpy array.
    Supports list, tuple, numpy array, and torch tensor.
    """
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
    except Exception:
        pass

    x = np.asarray(x)
    if x.ndim != 1:
        x = x.reshape(-1)
    return x


def compute_confusion_matrix(
    y_true,
    y_pred,
    labels: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    Compute confusion matrix.

    Args:
        y_true: ground-truth labels, shape (N,)
        y_pred: predicted labels, shape (N,)
        labels: optional label order

    Returns:
        confusion matrix, shape (num_classes, num_classes)
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return confusion_matrix(y_true, y_pred, labels=labels)


def compute_overall_accuracy(y_true, y_pred) -> float:
    """
    Compute overall accuracy (OA).
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(accuracy_score(y_true, y_pred))


def compute_average_accuracy(
    y_true,
    y_pred,
    labels: Optional[Sequence[int]] = None,
) -> float:
    """
    Compute average accuracy (AA).

    AA = mean of per-class accuracies
       = mean(diag(confusion_matrix) / row_sum)

    Args:
        y_true: ground-truth labels, shape (N,)
        y_pred: predicted labels, shape (N,)
        labels: optional label order

    Returns:
        average accuracy
    """
    cm = compute_confusion_matrix(y_true, y_pred, labels=labels).astype(np.float64)

    row_sums = cm.sum(axis=1)
    per_class_acc = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float64),
        where=row_sums != 0,
    )
    return float(np.mean(per_class_acc))


def compute_kappa(y_true, y_pred) -> float:
    """
    Compute Cohen's kappa coefficient.
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(cohen_kappa_score(y_true, y_pred))


def classification_report_dict(
    y_true,
    y_pred,
    target_names: Optional[Sequence[str]] = None,
    digits: int = 4,
) -> Dict[str, Any]:
    """
    Return sklearn classification report as dict.
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        digits=digits,
        output_dict=True,
        zero_division=0,
    )


def classification_report_str(
    y_true,
    y_pred,
    target_names: Optional[Sequence[str]] = None,
    digits: int = 4,
) -> str:
    """
    Return sklearn classification report as string.
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        digits=digits,
        output_dict=False,
        zero_division=0,
    )


def compute_classification_metrics(
    y_true,
    y_pred,
    labels: Optional[Sequence[int]] = None,
    target_names: Optional[Sequence[str]] = None,
    digits: int = 4,
) -> Dict[str, Any]:
    """
    Compute common HSI classification metrics:
        - OA
        - AA
        - Kappa
        - confusion matrix
        - per-class accuracy
        - classification report

    Args:
        y_true: ground-truth labels, shape (N,)
        y_pred: predicted labels, shape (N,)
        labels: optional label order
        target_names: optional class names
        digits: report precision

    Returns:
        dict with:
            OA
            AA
            Kappa
            confusion_matrix
            per_class_accuracy
            classification_report_dict
            classification_report_str
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)

    cm = compute_confusion_matrix(y_true, y_pred, labels=labels).astype(np.float64)

    row_sums = cm.sum(axis=1)
    per_class_acc = np.divide(
        np.diag(cm),
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float64),
        where=row_sums != 0,
    )

    oa = compute_overall_accuracy(y_true, y_pred)
    aa = float(np.mean(per_class_acc))
    kappa = compute_kappa(y_true, y_pred)

    report_dict = classification_report_dict(
        y_true, y_pred, target_names=target_names, digits=digits
    )
    report_str = classification_report_str(
        y_true, y_pred, target_names=target_names, digits=digits
    )

    return {
        "OA": oa,
        "AA": aa,
        "Kappa": kappa,
        "confusion_matrix": cm.astype(np.int64),
        "per_class_accuracy": per_class_acc,
        "classification_report_dict": report_dict,
        "classification_report_str": report_str,
    }


if __name__ == "__main__":
    # Simple smoke test
    y_true = np.array([0, 1, 2, 1, 0, 2, 2, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 2, 2, 0, 0])

    metrics = compute_classification_metrics(y_true, y_pred)

    print("OA:", metrics["OA"])
    print("AA:", metrics["AA"])
    print("Kappa:", metrics["Kappa"])
    print("Confusion Matrix:\n", metrics["confusion_matrix"])
    print("Per-class Accuracy:", metrics["per_class_accuracy"])
    print(metrics["classification_report_str"])