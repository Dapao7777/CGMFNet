import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
from torch.utils.data import Dataset


__all__ = [
    "PreprocessConfig",
    "HSIPatchDataset",
    "load_hsi_mat",
    "normalize_hsi",
    "reduce_dimensionality",
    "pad_with_zeros",
    "extract_patches",
    "split_dataset",
    "preprocess_hsi_for_training",
]


@dataclass
class PreprocessConfig:
    """
    Configuration for HSI preprocessing.
    """
    window_size: int = 31
    reduction_method: str = "fa"   # "fa", "pca", "none"
    num_components: int = 3
    test_ratio: float = 0.5
    val_ratio: float = 0.0         # ratio w.r.t. train split, e.g. 0.1 means 10% of train for val
    random_state: int = 345
    remove_zero_labels: bool = True
    standardize: bool = True
    transpose_to_nchw: bool = True


class HSIPatchDataset(Dataset):
    """
    PyTorch Dataset for HSI patch classification.

    X shape before tensor conversion:
        NHWC or NCHW

    y shape:
        (N,)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, input_format: str = "NCHW") -> None:
        super().__init__()

        if input_format not in {"NCHW", "NHWC"}:
            raise ValueError("input_format must be 'NCHW' or 'NHWC'.")

        if X.ndim != 4:
            raise ValueError(f"Expected X to be 4D, got shape {X.shape}")

        if y.ndim != 1:
            raise ValueError(f"Expected y to be 1D, got shape {y.shape}")

        if input_format == "NHWC":
            X = np.transpose(X, (0, 3, 1, 2))

        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def load_hsi_mat(
    data_path: str,
    label_path: str,
    data_key: Optional[str] = None,
    label_key: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load hyperspectral image and label map from .mat files.

    Args:
        data_path: path to hyperspectral cube .mat
        label_path: path to label map .mat
        data_key: key in data mat file; if None, auto-detect
        label_key: key in label mat file; if None, auto-detect

    Returns:
        data: (H, W, B)
        labels: (H, W)
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file not found: {label_path}")

    data_mat = sio.loadmat(data_path)
    label_mat = sio.loadmat(label_path)

    if data_key is None:
        data_key = _infer_mat_key(data_mat)
    if label_key is None:
        label_key = _infer_mat_key(label_mat)

    data = data_mat[data_key]
    labels = label_mat[label_key]

    if data.ndim != 3:
        raise ValueError(f"Expected hyperspectral data with 3 dims, got {data.shape}")
    if labels.ndim != 2:
        raise ValueError(f"Expected label map with 2 dims, got {labels.shape}")

    return data.astype(np.float32), labels.astype(np.int64)


def _infer_mat_key(mat_dict: Dict) -> str:
    """
    Infer the real data key in a .mat dictionary.
    """
    ignore_keys = {"__header__", "__version__", "__globals__"}
    valid_keys = [k for k in mat_dict.keys() if k not in ignore_keys]
    if len(valid_keys) == 0:
        raise KeyError("No valid keys found in .mat file.")
    if len(valid_keys) == 1:
        return valid_keys[0]

    # Prefer ndarray keys with largest size
    best_key = None
    best_size = -1
    for k in valid_keys:
        v = mat_dict[k]
        if isinstance(v, np.ndarray):
            size = v.size
            if size > best_size:
                best_size = size
                best_key = k

    if best_key is None:
        raise KeyError("Failed to infer data key from .mat file.")
    return best_key


def normalize_hsi(X: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    """
    Standardize each spectral band using sklearn StandardScaler.

    Args:
        X: (H, W, B)

    Returns:
        X_norm: (H, W, B)
        scaler: fitted StandardScaler
    """
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (H, W, B), got {X.shape}")

    h, w, b = X.shape
    X_2d = X.reshape(-1, b)

    scaler = StandardScaler()
    X_2d = scaler.fit_transform(X_2d)

    X_norm = X_2d.reshape(h, w, b).astype(np.float32)
    return X_norm, scaler


def reduce_dimensionality(
    X: np.ndarray,
    method: str = "fa",
    num_components: int = 3,
):
    """
    Reduce spectral dimensionality.

    Args:
        X: (H, W, B)
        method: "fa", "pca", "none"
        num_components: target spectral dimensions

    Returns:
        X_reduced: (H, W, C)
        reducer: fitted reducer object or None
    """
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (H, W, B), got {X.shape}")

    method = method.lower()
    h, w, b = X.shape

    if method == "none":
        return X.astype(np.float32), None

    if not (1 <= num_components <= b):
        raise ValueError(f"num_components must be in [1, {b}], got {num_components}")

    X_2d = X.reshape(-1, b)

    if method == "fa":
        reducer = FactorAnalysis(n_components=num_components, random_state=0)
    elif method == "pca":
        reducer = PCA(n_components=num_components, random_state=0)
    else:
        raise ValueError("method must be one of {'fa', 'pca', 'none'}")

    X_red = reducer.fit_transform(X_2d)
    X_red = X_red.reshape(h, w, num_components).astype(np.float32)
    return X_red, reducer


def pad_with_zeros(X: np.ndarray, margin: int) -> np.ndarray:
    """
    Zero-pad HSI cube on spatial dimensions.

    Args:
        X: (H, W, C)
        margin: padding size on each side

    Returns:
        padded X: (H+2m, W+2m, C)
    """
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (H, W, C), got {X.shape}")

    h, w, c = X.shape
    new_X = np.zeros((h + 2 * margin, w + 2 * margin, c), dtype=X.dtype)
    new_X[margin:margin + h, margin:margin + w, :] = X
    return new_X


def extract_patches(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int = 32,
    remove_zero_labels: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract overlapping HSI patches centered at each pixel.

    Args:
        X: (H, W, C)
        y: (H, W)
        window_size: spatial patch size
        remove_zero_labels: whether to remove background label 0

    Returns:
        patches: (N, window_size, window_size, C)
        labels: (N,)
        positions: (N, 2), each row is (row, col) in original image
    """
    if window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd number, got {window_size}")
    if X.ndim != 3:
        raise ValueError(f"Expected X shape (H, W, C), got {X.shape}")
    if y.ndim != 2:
        raise ValueError(f"Expected y shape (H, W), got {y.shape}")
    if X.shape[:2] != y.shape:
        raise ValueError(f"Spatial shape mismatch: X {X.shape[:2]} vs y {y.shape}")

    margin = window_size // 2
    X_pad = pad_with_zeros(X, margin=margin)

    h, w, c = X.shape
    patches = []
    labels = []
    positions = []

    for r in range(h):
        for c_idx in range(w):
            label = y[r, c_idx]
            if remove_zero_labels and label == 0:
                continue

            patch = X_pad[r:r + window_size, c_idx:c_idx + window_size, :]
            patches.append(patch)
            labels.append(label)
            positions.append((r, c_idx))

    patches = np.asarray(patches, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    positions = np.asarray(positions, dtype=np.int64)

    # Convert labels from [1...K] to [0...K-1]
    if remove_zero_labels:
        labels = labels - 1

    return patches, labels, positions


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.5,
    val_ratio: float = 0.0,
    random_state: int = 345,
) -> Dict[str, np.ndarray]:
    """
    Stratified split into train / val / test.

    Args:
        X: (N, ...)
        y: (N,)
        test_ratio: test split ratio
        val_ratio: validation split ratio based on train split
        random_state: random seed

    Returns:
        dict containing:
            X_train, y_train, X_val, y_val, X_test, y_test
    """
    if y.ndim != 1:
        raise ValueError(f"Expected y shape (N,), got {y.shape}")
    if len(X) != len(y):
        raise ValueError(f"X and y size mismatch: {len(X)} vs {len(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=y,
    )

    if val_ratio > 0.0:
        val_size = val_ratio
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=val_size,
            random_state=random_state,
            stratify=y_train,
        )
    else:
        X_val = None
        y_val = None

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def preprocess_hsi_for_training(
    X: np.ndarray,
    y: np.ndarray,
    config: PreprocessConfig,
) -> Dict[str, object]:
    """
    Full preprocessing pipeline for HSI patch classification.

    Pipeline:
        1. standardize spectral bands
        2. dimensionality reduction (FA / PCA / none)
        3. extract overlapping patches
        4. stratified train/val/test split
        5. transpose to NCHW if needed

    Args:
        X: hyperspectral cube, shape (H, W, B)
        y: label map, shape (H, W)
        config: preprocessing config

    Returns:
        dict with:
            X_train, y_train, X_val, y_val, X_test, y_test,
            positions, scaler, reducer
    """
    scaler = None
    reducer = None

    if config.standardize:
        X, scaler = normalize_hsi(X)

    X, reducer = reduce_dimensionality(
        X,
        method=config.reduction_method,
        num_components=config.num_components,
    )

    patches, labels, positions = extract_patches(
        X,
        y,
        window_size=config.window_size,
        remove_zero_labels=config.remove_zero_labels,
    )

    split_dict = split_dataset(
        patches,
        labels,
        test_ratio=config.test_ratio,
        val_ratio=config.val_ratio,
        random_state=config.random_state,
    )

    if config.transpose_to_nchw:
        for key in ["X_train", "X_val", "X_test"]:
            if split_dict[key] is not None:
                split_dict[key] = np.transpose(split_dict[key], (0, 3, 1, 2)).astype(np.float32)

    split_dict["positions"] = positions
    split_dict["scaler"] = scaler
    split_dict["reducer"] = reducer
    return split_dict


if __name__ == "__main__":
    # ------------------------------
    # Simple smoke test
    # ------------------------------
    np.random.seed(0)

    H, W, B = 32, 32, 16
    X = np.random.rand(H, W, B).astype(np.float32)
    y = np.random.randint(0, 5, size=(H, W), dtype=np.int64)

    config = PreprocessConfig(
        window_size=9,
        reduction_method="fa",
        num_components=3,
        test_ratio=0.3,
        val_ratio=0.1,
        random_state=42,
        remove_zero_labels=True,
        standardize=True,
        transpose_to_nchw=True,
    )

    output = preprocess_hsi_for_training(X, y, config)

    print("X_train:", None if output["X_train"] is None else output["X_train"].shape)
    print("y_train:", None if output["y_train"] is None else output["y_train"].shape)
    print("X_val  :", None if output["X_val"] is None else output["X_val"].shape)
    print("y_val  :", None if output["y_val"] is None else output["y_val"].shape)
    print("X_test :", None if output["X_test"] is None else output["X_test"].shape)
    print("y_test :", None if output["y_test"] is None else output["y_test"].shape)

    if output["X_train"] is not None:
        ds = HSIPatchDataset(output["X_train"], output["y_train"], input_format="NCHW")
        x0, y0 = ds[0]
        print("Dataset sample X:", x0.shape)
        print("Dataset sample y:", y0)
        print("Preprocessing smoke test passed.")