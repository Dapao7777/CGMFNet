from .cgmf_net import CGMFNet
from .msnca import MSNCA
from .HybridSN import HybridSN
from .A2S2KResNet import A2S2KResNet
from .DAMNet import DAMNet
from .CTMixer import CTMixer  # 引入 CTMixer
from .SSFTTnet import SSFTTnet

__all__ = ["build_model", "CGMFNet", "MSNCA", "HybridSN", "A2S2KResNet", "DAMNet", "CTMixer", "SSFTTnet"]

def build_model(model_name: str, in_channels: int, num_classes: int, window_size: int = 15):
    if model_name == "CGMFNet":
        return CGMFNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "MSNCA":
        return MSNCA(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "HybridSN":
        return HybridSN(in_channels=in_channels, num_classes=num_classes, patch_size=window_size)
    elif model_name == "A2S2KResNet":
        return A2S2KResNet(in_channels=in_channels, num_classes=num_classes, window_size=window_size)
    elif model_name == "DAMNet":
        return DAMNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "CTMixer":
        # CTMixer 默认使用了 patch_size=3，所以要求 window_size 是 3 的倍数（如 15）
        return CTMixer(in_channels=in_channels, num_classes=num_classes, window_size=window_size)
    elif model_name == "SSFTTnet":
        return SSFTTnet(in_channels=in_channels, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")