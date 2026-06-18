from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import json


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
CHECKPOINT_ROOT = ROOT_DIR / "checkpoints"
RESULT_ROOT = ROOT_DIR / "result"


DATASET_INFO = {
    "IP": {
        "data_file": "Indian_pines_corrected.mat",
        "label_file": "Indian_pines_gt.mat",
        "data_key": "indian_pines_corrected",
        "label_key": "indian_pines_gt",
        "num_classes": 16,
    },
    "PU": {
        "data_file": "PaviaU.mat",
        "label_file": "PaviaU_gt.mat",
        "data_key": "paviaU",
        "label_key": "paviaU_gt",
        "num_classes": 9,
    },
    "SA": {
        "data_file": "Salinas_corrected.mat",
        "label_file": "Salinas_gt.mat",
        "data_key": "salinas_corrected",
        "label_key": "salinas_gt",
        "num_classes": 16,
    },
    "WLK": {
        "data_file": "WHU_Hi_LongKou.mat",
        "label_file": "WHU_Hi_LongKou_gt.mat",
        "data_key": "WHU_Hi_LongKou",
        "label_key": "WHU_Hi_LongKou_gt",
        "num_classes": 9,
    }
}
SUPPORTED_MODELS = ["CGMFNet", "MSNCA", "HybridSN", "A2S2KResNet", "DAMNet", "CTMixer", "SSFTTnet"]

@dataclass
class Config:
    # basic
    dataset: str = "SA"
    model_name: str = "CGMFNet"
    seed: int = 42

    # preprocessing
    window_size: int = 15
    reduction_method: str = "fa"   # "fa", "pca", "none"
    num_components: int = 3
    test_ratio: float = 0.97
    val_ratio: float = 0.0
    remove_zero_labels: bool = True
    standardize: bool = True
    transpose_to_nchw: bool = True

    # training
    batch_size: int = 64
    num_workers: int = 0
    epochs: int = 30
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.0
    step_size: int = 30
    gamma: float = 0.5
    device: str = "cuda"
    save_every: int = 10

    def validate(self) -> None:
        if self.dataset not in DATASET_INFO:
            raise ValueError(f"Unsupported dataset: {self.dataset}. Choices: {list(DATASET_INFO.keys())}")
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model_name: {self.model_name}. Choices: {SUPPORTED_MODELS}")
        if self.window_size % 2 == 0:
            raise ValueError(f"window_size must be odd, got {self.window_size}")
        if self.reduction_method not in {"fa", "pca", "none"}:
            raise ValueError(f"Unsupported reduction_method: {self.reduction_method}")
        if not (0 < self.test_ratio < 1):
            raise ValueError("test_ratio must be in (0, 1)")
        if not (0 <= self.val_ratio < 1):
            raise ValueError("val_ratio must be in [0, 1)")

    def get_dataset_info(self) -> Dict[str, Any]:
        self.validate()
        return DATASET_INFO[self.dataset]

    def get_dataset_paths(self) -> Tuple[Path, Path, str, str]:
        info = self.get_dataset_info()
        data_path = DATA_DIR / info["data_file"]
        label_path = DATA_DIR / info["label_file"]
        return data_path, label_path, info["data_key"], info["label_key"]

    def get_num_classes(self) -> int:
        return self.get_dataset_info()["num_classes"]

    def make_run_name(self, date_str: Optional[str] = None) -> str:
        if date_str is None:
            date_str = datetime.now().strftime("%Y%m%d")
        return f"{date_str}_{self.dataset}_{self.model_name}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def prepare_output_dirs(run_name: str) -> Tuple[Path, Path]:
    ckpt_dir = CHECKPOINT_ROOT / run_name
    result_dir = RESULT_ROOT / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir, result_dir


def save_config_json(cfg: Config, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=4, ensure_ascii=False)


def find_latest_checkpoint(dataset: Optional[str] = None, model_name: str = "MSNCA") -> Optional[Path]:
    """
    Find the latest best_model.pth under checkpoints/.
    If dataset is given, only search folders matching '*_{dataset}_{model_name}'.
    """
    if not CHECKPOINT_ROOT.exists():
        return None

    candidates = []
    for subdir in CHECKPOINT_ROOT.iterdir():
        if not subdir.is_dir():
            continue
        name = subdir.name
        if dataset is not None:
            if not name.endswith(f"_{dataset}_{model_name}"):
                continue
        else:
            if not name.endswith(f"_{model_name}") and f"_{model_name}" not in name:
                continue

        ckpt_path = subdir / "best_model.pth"
        if ckpt_path.exists():
            candidates.append(ckpt_path)

    if not candidates:
        return None

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


if __name__ == "__main__":
    cfg = Config()
    run_name = cfg.make_run_name()
    ckpt_dir, result_dir = prepare_output_dirs(run_name)
    print("Run name   :", run_name)
    print("Checkpoint :", ckpt_dir)
    print("Result     :", result_dir)