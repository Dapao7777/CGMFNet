from .metrics import (
    compute_confusion_matrix,
    compute_overall_accuracy,
    compute_average_accuracy,
    compute_kappa,
    compute_classification_metrics,
    classification_report_dict,
    classification_report_str,
)

from .seed import set_seed

from .efficiency import compute_model_efficiency

from .visualization import (
    plot_confusion_matrix,
    plot_learning_curves,
    plot_classification_map  # 新增全图可视化接口
)

__all__ = [
    "compute_confusion_matrix",
    "compute_overall_accuracy",
    "compute_average_accuracy",
    "compute_kappa",
    "compute_classification_metrics",
    "classification_report_dict",
    "classification_report_str",
    "set_seed",
    "compute_model_efficiency",
    "plot_confusion_matrix",
    "plot_learning_curves",
    "plot_classification_map" # 新增暴露接口
]