import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["A2S2KResNet"]


class eca_layer(nn.Module):
    """
    Constructs a ECA module.
    """

    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.conv = nn.Conv2d(
            1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: input features with shape [b, c, h, w, d]
        b, c, h, w, t = x.size()
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -3)).transpose(-1, -3).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class Residual(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding,
            use_1x1conv=False,
            stride=1,
            start_block=False,
            end_block=False,
    ):
        super(Residual, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                stride=stride), nn.ReLU())
        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride)

        if not start_block:
            self.bn0 = nn.BatchNorm3d(in_channels)

        self.bn1 = nn.BatchNorm3d(out_channels)
        self.bn2 = nn.BatchNorm3d(out_channels)

        if start_block or end_block:
            self.bn2 = nn.BatchNorm3d(out_channels)

        self.ecalayer = eca_layer(out_channels)
        self.start_block = start_block
        self.end_block = end_block

    def forward(self, X):
        identity = X

        if self.start_block:
            out = self.conv1(X)
        else:
            out = self.bn0(X)
            out = F.relu(out)
            out = self.conv1(out)

        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)

        if self.start_block:
            out = self.bn2(out)

        out = self.ecalayer(out)
        out += identity

        if self.end_block:
            out = self.bn2(out)
            out = F.relu(out)

        return out


class A2S2KResNet(nn.Module):
    """
    Attention-Based Adaptive Spectral-Spatial Kernel ResNet (A2S2K-ResNet)
    """

    def __init__(self, in_channels: int, num_classes: int, window_size: int = 15, reduction: int = 2):
        super(A2S2KResNet, self).__init__()
        self.name = 'A2S2KResNet'
        self.k_size = 24  # PARAM_KERNEL_SIZE from original paper

        # 自适应深度计算，防止当 in_channels 小于 7 时 Conv3d 报错
        k7 = min(7, in_channels)

        self.conv1x1 = nn.Conv3d(
            in_channels=1,
            out_channels=self.k_size,
            kernel_size=(1, 1, k7),
            stride=(1, 1, 2),
            padding=0)
        self.conv3x3 = nn.Conv3d(
            in_channels=1,
            out_channels=self.k_size,
            kernel_size=(3, 3, k7),
            stride=(1, 1, 2),
            padding=(1, 1, 0))

        self.batch_norm1x1 = nn.Sequential(
            nn.BatchNorm3d(self.k_size, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.batch_norm3x3 = nn.Sequential(
            nn.BatchNorm3d(self.k_size, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.conv_se = nn.Sequential(
            nn.Conv3d(self.k_size, self.k_size // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True))
        self.conv_ex = nn.Conv3d(self.k_size // reduction, self.k_size, 1, padding=0, bias=True)
        self.softmax = nn.Softmax(dim=1)

        self.res_net1 = Residual(self.k_size, self.k_size, (1, 1, 7), (0, 0, 3), start_block=True)
        self.res_net2 = Residual(self.k_size, self.k_size, (1, 1, 7), (0, 0, 3))
        self.res_net3 = Residual(self.k_size, self.k_size, (3, 3, 1), (1, 1, 0))
        self.res_net4 = Residual(self.k_size, self.k_size, (3, 3, 1), (1, 1, 0), end_block=True)

        # 动态计算经过 stride=2 后的剩余光谱维度深度
        out_depth = math.floor((in_channels - k7) / 2) + 1
        kernel_3d = max(1, out_depth)

        self.conv2 = nn.Conv3d(
            in_channels=self.k_size,
            out_channels=128,
            padding=(0, 0, 0),
            kernel_size=(1, 1, kernel_3d),
            stride=(1, 1, 1))
        self.batch_norm2 = nn.Sequential(
            nn.BatchNorm3d(128, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))
        self.conv3 = nn.Conv3d(
            in_channels=1,
            out_channels=self.k_size,
            padding=(0, 0, 0),
            kernel_size=(3, 3, 128),
            stride=(1, 1, 1))
        self.batch_norm3 = nn.Sequential(
            nn.BatchNorm3d(self.k_size, eps=0.001, momentum=0.1, affine=True),
            nn.ReLU(inplace=True))

        # 使用自适应池化替代固定的 AvgPool3d，适配任意 patch_size
        self.avg_pooling = nn.AdaptiveAvgPool3d(1)

        self.full_connection = nn.Linear(self.k_size, num_classes)

    def forward(self, X):
        # 兼容你的框架格式：(Batch, Channels, H, W)
        # 原版模型期望格式：(Batch, 1, H, W, Channels)
        # 因此做转置操作：交换通道和空间维度，并增加深度维度
        x = X.permute(0, 2, 3, 1).unsqueeze(1)

        x_1x1 = self.conv1x1(x)
        x_1x1 = self.batch_norm1x1(x_1x1).unsqueeze(dim=1)
        x_3x3 = self.conv3x3(x)
        x_3x3 = self.batch_norm3x3(x_3x3).unsqueeze(dim=1)

        x1 = torch.cat([x_3x3, x_1x1], dim=1)
        U = torch.sum(x1, dim=1)
        S = self.pool(U)
        Z = self.conv_se(S)
        attention_vector = torch.cat(
            [self.conv_ex(Z).unsqueeze(dim=1), self.conv_ex(Z).unsqueeze(dim=1)], dim=1)
        attention_vector = self.softmax(attention_vector)
        V = (x1 * attention_vector).sum(dim=1)

        x2 = self.res_net1(V)
        x2 = self.res_net2(x2)
        x2 = self.batch_norm2(self.conv2(x2))

        # 将 128 通道置换到深度维度，以匹配后续 conv3 的输入要求
        x2 = x2.permute(0, 4, 2, 3, 1)
        x2 = self.batch_norm3(self.conv3(x2))

        x3 = self.res_net3(x2)
        x3 = self.res_net4(x3)

        x4 = self.avg_pooling(x3)
        x4 = x4.view(x4.size(0), -1)

        return self.full_connection(x4)