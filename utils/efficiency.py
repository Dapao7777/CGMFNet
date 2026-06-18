import time
import torch
import torch.nn as nn
from typing import Tuple, Dict

try:
    from thop import profile, clever_format
except ImportError:
    print("[WARN] 'thop' library is missing. Install it using: pip install thop")

__all__ = ["compute_model_efficiency"]


def compute_model_efficiency(
        model: nn.Module,
        input_size: Tuple[int, int, int, int],
        device: torch.device,
        iterations: int = 100,
        warmup: int = 10
) -> Dict[str, float]:
    """
    Calculate Params(K), MFLOPs, Latency(ms), and Total Inference Time(s).

    Args:
        model: The neural network model.
        input_size: Tuple representing input tensor shape, e.g., (1, 3, 15, 15) or (1, 75, 15, 15).
        device: CPU or CUDA device.
        iterations: Number of runs for averaging latency.
        warmup: Number of warmup runs to avoid cold-start overhead.

    Returns:
        A dictionary containing the efficiency metrics.
    """
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(input_size).to(device)

    # 1. Calculate FLOPs and Params using thop
    macs, params = profile(model, inputs=(dummy_input,), verbose=False)

    # Usually 1 MAC = 2 FLOPs, but thop often reports MACs. We will record MACs as FLOPs for standard comparison.
    flops_m = macs / 1e6
    params_k = params / 1e3

    # 2. Calculate Latency and Inference Time
    with torch.no_grad():
        # Warmup GPU/CPU to stabilize clocks
        for _ in range(warmup):
            _ = model(dummy_input)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        start_time = time.time()

        for _ in range(iterations):
            _ = model(dummy_input)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        end_time = time.time()

    total_inference_time_s = end_time - start_time
    # Latency per sample in milliseconds
    latency_ms = (total_inference_time_s / iterations) * 1000

    return {
        "Params(K)": round(params_k, 2),
        "MFLOPs": round(flops_m, 2),
        "Latency(ms)": round(latency_ms, 2),
        "Inference Time(s)": round(total_inference_time_s, 4)
    }


if __name__ == "__main__":
    # Smoke test for CGMF-Net or MSNCA
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent.parent))

    from models.cgmf_net import CGMFNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test setting based on your typical config (e.g., SA dataset FA reduced to 3 channels, 15x15 window)
    model = CGMFNet(in_channels=3, num_classes=16).to(device)
    input_shape = (1, 3, 15, 15)  # Batch size 1 is standard for latency measurement

    results = compute_model_efficiency(model, input_shape, device)

    print("=== Efficiency Metrics ===")
    for k, v in results.items():
        print(f"{k}: {v}")