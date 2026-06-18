import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


__all__ = ["MSNCA"]


def channel_shuffle(x: torch.Tensor, groups: int = 2) -> torch.Tensor:
    """
    Shuffle channels across groups.

    Args:
        x: Tensor of shape (N, C, H, W)
        groups: number of channel groups

    Returns:
        Tensor of shape (N, C, H, W)
    """
    n, c, h, w = x.size()
    if c % groups != 0:
        raise ValueError(f"Channel dimension {c} must be divisible by groups={groups}.")

    x = x.view(n, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    x = x.view(n, c, h, w)
    return x


class HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.relu6(x + 3.0, inplace=True) / 6.0


class ConvBNAct(nn.Module):
    """
    Conv -> BN -> ReLU block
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


class DWConvBN(nn.Module):
    """
    Depthwise Conv -> BN
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = dilation if kernel_size == 3 else 0
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CoordAtt(nn.Module):
    """
    Coordinate Attention
    Input / Output: (N, C, H, W)
    """

    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        mid_channels = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = HSwish()

        self.conv_h = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()

        # Pool along width and height respectively
        x_h = x.mean(dim=3, keepdim=True)                      # (N, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2) # (N, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)                      # (N, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))                 # (N, C, H, 1)
        a_w = torch.sigmoid(self.conv_w(x_w))                 # (N, C, 1, W)

        out = identity * a_h * a_w
        return out


class CASP(nn.Module):
    """
    CASP = DASP + Coordinate Attention

    DASP branches:
        - pooled branch
        - dilation rates: 1, 6, 12, 18

    Args:
        in_ch: input channels
        out_ch: output channels
        stride: 1 or 2
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("CASP stride must be 1 or 2.")

        self.stride = stride

        # pooled branch
        self.pool_proj = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=1,
            groups=in_ch,
            bias=False,
        )

        # rate = 1
        self.branch_r1 = nn.Conv2d(
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )

        # rate = 6
        self.branch_r6 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=1,
                padding=6,
                dilation=6,
                groups=in_ch,
                bias=False,
            ),
        )

        # rate = 12
        self.branch_r12 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=1,
                padding=12,
                dilation=12,
                groups=in_ch,
                bias=False,
            ),
        )

        # rate = 18
        self.branch_r18 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_ch,
                bias=False,
            ),
            nn.Conv2d(
                in_channels=in_ch,
                out_channels=in_ch,
                kernel_size=3,
                stride=1,
                padding=18,
                dilation=18,
                groups=in_ch,
                bias=False,
            ),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 5, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

        self.ca = CoordAtt(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.branch_r1(x)
        target_h, target_w = y1.shape[-2], y1.shape[-1]

        pooled = F.adaptive_avg_pool2d(x, output_size=1)
        pooled = self.pool_proj(pooled)
        pooled = F.interpolate(pooled, size=(target_h, target_w), mode="nearest")

        y6 = self.branch_r6(x)
        y12 = self.branch_r12(x)
        y18 = self.branch_r18(x)

        y = torch.cat([pooled, y1, y6, y12, y18], dim=1)
        y = self.fuse(y)
        y = self.ca(y)
        return y


class MSUnit(nn.Module):
    """
    Basic MS unit, stride = 1
    Input : (N, C, H, W)
    Output: (N, C, H, W)
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("MSUnit expects an even number of channels.")

        branch_ch = channels // 2

        self.pw1 = ConvBNAct(branch_ch, branch_ch, kernel_size=1, stride=1, padding=0)
        self.casp = CASP(branch_ch, branch_ch, stride=1)
        self.pw2 = ConvBNAct(branch_ch, branch_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.chunk(x, 2, dim=1)

        x2 = self.pw1(x2)
        x2 = self.casp(x2)
        x2 = self.pw2(x2)

        out = torch.cat([x1, x2], dim=1)
        out = channel_shuffle(out, groups=2)
        return out


class MSDownsampleUnit(nn.Module):
    """
    Downsampling MS unit, stride = 2
    Input : (N, Cin, H, W)
    Output: (N, Cout, H/2, W/2)
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        if out_ch % 2 != 0:
            raise ValueError("MSDownsampleUnit expects an even number of output channels.")

        branch_ch = out_ch // 2

        # shortcut branch
        self.short_dw = DWConvBN(in_ch, kernel_size=3, stride=2, dilation=1)
        self.short_pw = ConvBNAct(in_ch, branch_ch, kernel_size=1, stride=1, padding=0)

        # main branch
        self.main_pw1 = ConvBNAct(in_ch, branch_ch, kernel_size=1, stride=1, padding=0)
        self.main_casp = CASP(branch_ch, branch_ch, stride=2)
        self.main_pw2 = ConvBNAct(branch_ch, branch_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.short_dw(x)
        x1 = self.short_pw(x1)

        x2 = self.main_pw1(x)
        x2 = self.main_casp(x2)
        x2 = self.main_pw2(x2)

        out = torch.cat([x1, x2], dim=1)
        out = channel_shuffle(out, groups=2)
        return out


class MSNCA(nn.Module):
    """
    MSNCA model.

    Default:
        in_channels=3   : suitable for current FA->3 notebook setting
        num_classes=16  : suitable for SA/IP

    For paper-style setting:
        MSNCA(in_channels=75, num_classes=16)
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 16,
        stem_channels: Tuple[int, int] = (64, 128),
        stage_channels: Tuple[int, int, int] = (256, 512, 1024),
        num_basic_units: Tuple[int, int, int] = (4, 8, 4),
    ) -> None:
        super().__init__()

        c1, c2 = stem_channels
        s1, s2, s3 = stage_channels
        n1, n2, n3 = num_basic_units

        self.stem1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.stem2 = ConvBNAct(c1, c2, kernel_size=3, stride=2, padding=1)

        self.stage1 = self._make_stage(c2, s1, n1)
        self.stage2 = self._make_stage(s1, s2, n2)
        self.stage3 = self._make_stage(s2, s3, n3)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(s3, num_classes)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_basic_units: int) -> nn.Sequential:
        layers = [MSDownsampleUnit(in_ch, out_ch)]
        for _ in range(num_basic_units):
            layers.append(MSUnit(out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem1(x)   # (N, 64, 32, 32)
        x = self.stem2(x)   # (N, 128, 16, 16)

        x = self.stage1(x)  # (N, 256, 8, 8)
        x = self.stage2(x)  # (N, 512, 4, 4)
        x = self.stage3(x)  # (N, 1024, 2, 2)

        x = self.global_pool(x)   # (N, 1024, 1, 1)
        x = torch.flatten(x, 1)   # (N, 1024)
        x = self.fc(x)            # (N, num_classes)
        return x


if __name__ == "__main__":
    # Simple smoke test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MSNCA(in_channels=3, num_classes=16).to(device)
    x = torch.randn(2, 3, 32, 32).to(device)

    with torch.no_grad():
        y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)
    print("Forward pass successful.")