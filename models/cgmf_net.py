import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


__all__ = ["CGMFNet"]


class ConvBNAct(nn.Module):
    """
    Standard Conv -> BN -> ReLU block.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = None,
        groups: int = 1,
        bias: bool = False,
        act: bool = True,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        layers = [
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=bias,
            ),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """
    Lightweight local aggregation:
        DWConv -> BN -> ReLU -> PWConv -> BN -> ReLU
    """

    def __init__(self, channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2

        self.dw = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        return x


class CenterPrototypeExtractor(nn.Module):
    """
    Extract a center prototype from the center region of the feature map.

    For HSI patch classification, the label is associated with the center pixel.
    Here we use a small center window (e.g. 3x3) to obtain a more stable
    center representation instead of relying on a single pixel only.
    """

    def __init__(self, center_size: int = 3) -> None:
        super().__init__()
        self.center_size = center_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)

        Returns:
            center prototype: (N, C)
        """
        n, c, h, w = x.shape

        k = min(self.center_size, h, w)
        if k % 2 == 0:
            k = max(1, k - 1)

        hs = h // 2 - k // 2
        ws = w // 2 - k // 2

        center_region = x[:, :, hs:hs + k, ws:ws + k]  # (N, C, k, k)
        center_proto = center_region.mean(dim=(2, 3))   # (N, C)
        return center_proto


class SpatialRelevanceEstimator(nn.Module):
    """
    Estimate spatial relevance map conditioned on center prototype.

    Output:
        spatial mask Ms in (N, 1, H, W)
    """

    def __init__(self, channels: int, hidden_ratio: int = 4) -> None:
        super().__init__()
        hidden_dim = max(8, channels // hidden_ratio)

        self.feature_proj = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
        )
        self.center_proj = nn.Linear(channels, hidden_dim, bias=True)

        self.out_proj = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, center_proto: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)
            center_proto: (N, C)

        Returns:
            spatial mask: (N, 1, H, W)
        """
        feat = self.feature_proj(x)                                # (N, Hdim, H, W)
        center = self.center_proj(center_proto).unsqueeze(-1).unsqueeze(-1)  # (N, Hdim, 1, 1)
        mask = self.out_proj(feat + center)                       # (N, 1, H, W)
        return mask


class SpectralRelevanceEstimator(nn.Module):
    """
    Estimate channel/spectral relevance conditioned on:
        - global pooled feature
        - center prototype

    Output:
        channel mask Mc in (N, C, 1, 1)
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden_dim = max(8, channels // reduction)

        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, center_proto: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)
            center_proto: (N, C)

        Returns:
            channel mask: (N, C, 1, 1)
        """
        global_proto = x.mean(dim=(2, 3))                # (N, C)
        fused = torch.cat([global_proto, center_proto], dim=1)  # (N, 2C)
        mask = self.mlp(fused).unsqueeze(-1).unsqueeze(-1)      # (N, C, 1, 1)
        return mask


class CGMFBlock(nn.Module):
    """
    Center-Guided Masked Filtering Block

    Pipeline:
        1) extract center prototype
        2) estimate spatial relevance mask Ms
        3) estimate spectral/channel relevance mask Mc
        4) center-guided masked filtering
        5) lightweight local aggregation
        6) residual fusion
    """

    def __init__(
        self,
        channels: int,
        center_size: int = 3,
        hidden_ratio: int = 4,
        reduction: int = 8,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()

        self.center_extractor = CenterPrototypeExtractor(center_size=center_size)
        self.spatial_gate = SpatialRelevanceEstimator(channels, hidden_ratio=hidden_ratio)
        self.channel_gate = SpectralRelevanceEstimator(channels, reduction=reduction)

        self.pre_norm = nn.BatchNorm2d(channels)

        self.local_agg = DepthwiseSeparableConv(channels, kernel_size=3, stride=1)

        self.post_fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

        self.act = nn.ReLU(inplace=True)
        self.drop_path = nn.Identity() if drop_path <= 0 else nn.Dropout2d(p=drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.pre_norm(x)

        center_proto = self.center_extractor(x_norm)         # (N, C)
        ms = self.spatial_gate(x_norm, center_proto)         # (N, 1, H, W)
        mc = self.channel_gate(x_norm, center_proto)         # (N, C, 1, 1)

        # Center-guided masked filtering
        x_filtered = x_norm * ms * mc

        # Lightweight aggregation after filtering
        out = self.local_agg(x_filtered)
        out = self.post_fuse(out)
        out = self.drop_path(out)

        out = residual + out
        out = self.act(out)
        return out


class DownsampleBlock(nn.Module):
    """
    Lightweight downsampling block.
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CGMFNet(nn.Module):
    """
    CGMF-Net:
        Center-Guided Masked Filtering Network
        for Hyperspectral Image Classification

    Default design:
        Stem -> Stage1 -> Down -> Stage2 -> Down -> Stage3 -> GAP -> FC

    Notes:
        - in_channels can be 3 (current FA-reduced notebook setup)
        - or 75 (paper-style FA-reduced setting)
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 16,
        stem_channels: int = 64,
        stage_channels: Tuple[int, int, int] = (64, 128, 256),
        num_blocks: Tuple[int, int, int] = (2, 2, 2),
        center_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if len(stage_channels) != 3 or len(num_blocks) != 3:
            raise ValueError("stage_channels and num_blocks must both have length 3.")

        c1, c2, c3 = stage_channels
        n1, n2, n3 = num_blocks

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, stem_channels, kernel_size=1, stride=1, padding=0),
            ConvBNAct(stem_channels, c1, kernel_size=3, stride=1, padding=1),
        )

        self.stage1 = self._make_stage(c1, n1, center_size=center_size)
        self.down1 = DownsampleBlock(c1, c2)

        self.stage2 = self._make_stage(c2, n2, center_size=center_size)
        self.down2 = DownsampleBlock(c2, c3)

        self.stage3 = self._make_stage(c3, n3, center_size=center_size)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(c3, num_classes)

    @staticmethod
    def _make_stage(channels: int, num_blocks: int, center_size: int = 3) -> nn.Sequential:
        layers = [CGMFBlock(channels=channels, center_size=center_size) for _ in range(num_blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W)

        Returns:
            logits: (N, num_classes)
        """
        x = self.stem(x)     # -> (N, c1, H, W)
        x = self.stage1(x)   # -> (N, c1, H, W)

        x = self.down1(x)    # -> (N, c2, H/2, W/2)
        x = self.stage2(x)   # -> (N, c2, H/2, W/2)

        x = self.down2(x)    # -> (N, c3, H/4, W/4)
        x = self.stage3(x)   # -> (N, c3, H/4, W/4)

        x = self.global_pool(x)     # -> (N, c3, 1, 1)
        x = torch.flatten(x, 1)     # -> (N, c3)
        x = self.dropout(x)
        x = self.fc(x)              # -> (N, num_classes)
        return x


if __name__ == "__main__":
    # -------------------------------------------------
    # Simple smoke test
    # -------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Example 1: current notebook-style setting
    model = CGMFNet(
        in_channels=3,
        num_classes=16,
        stem_channels=64,
        stage_channels=(64, 128, 256),
        num_blocks=(2, 2, 2),
        center_size=3,
        dropout=0.0,
    ).to(device)

    x = torch.randn(2, 3, 15, 15).to(device)

    with torch.no_grad():
        y = model(x)

    print("=== Smoke Test: 3-channel input ===")
    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
    print("Forward pass successful.\n")

    # Example 2: paper-style FA-reduced setting
    model_75 = CGMFNet(
        in_channels=75,
        num_classes=16,
        stem_channels=64,
        stage_channels=(64, 128, 256),
        num_blocks=(2, 2, 2),
        center_size=3,
        dropout=0.0,
    ).to(device)

    x_75 = torch.randn(2, 75, 31, 31).to(device)

    with torch.no_grad():
        y_75 = model_75(x_75)

    print("=== Smoke Test: 75-channel input ===")
    print("Input shape :", x_75.shape)
    print("Output shape:", y_75.shape)
    print("Forward pass successful.")