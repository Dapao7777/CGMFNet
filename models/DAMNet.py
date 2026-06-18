import torch
import torch.nn as nn

__all__ = ["DAMNet"]

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""

    def __init__(self, c, r=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(c, c // r, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c // r, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        bs, c, _, _ = x.shape
        y = self.squeeze(x).view(bs, c)
        y = self.excitation(y)
        y = y.view(bs, c, 1, 1)
        return x * y.expand_as(x)


class Conv2dBlock(nn.Module):
    """Standard Conv2d -> BatchNorm -> ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size):
        super(Conv2dBlock, self).__init__()
        self.conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class ConvolutionBlock(nn.Module):
    """Initial feature extraction block"""

    def __init__(self, in_channels, start_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.conv1 = Conv2dBlock(in_channels, start_channels, kernel_size=3)
        self.conv2 = Conv2dBlock(start_channels, start_channels, kernel_size=2)

        self.conv3 = Conv2dBlock(start_channels, int(start_channels * 2), kernel_size=3)
        self.conv4 = Conv2dBlock(int(start_channels * 2), int(start_channels * 2), kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.conv4(x)
        return x


class DenseLayer(nn.Module):
    """Custom densely connected layer via additions"""

    def __init__(self, in_channels):
        super().__init__()
        self.conv0 = Conv2dBlock(in_channels, in_channels, kernel_size=3)
        self.conv1 = Conv2dBlock(in_channels, in_channels, kernel_size=3)
        self.conv2 = Conv2dBlock(in_channels, in_channels, kernel_size=3)
        self.conv3 = Conv2dBlock(in_channels, in_channels, kernel_size=3)
        self.conv4 = Conv2dBlock(in_channels, in_channels, kernel_size=3)

    def forward(self, x):
        x0 = self.conv0(x)
        x1 = self.conv1(x0)
        x2 = self.conv2(x1 + x0)
        x3 = self.conv3(x2 + x1 + x0)
        x4 = self.conv4(x3 + x2 + x1 + x0)
        return x4


class TransitionLayer(nn.Module):
    """Transition layer to reduce spatial dimensions"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.avgpool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.avgpool(x)
        return x


class LinearLayer(nn.Module):
    """Classification Head"""

    def __init__(self, classes):
        super().__init__()
        self.linear_1 = nn.Linear(256, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.act_1 = nn.ReLU(inplace=True)

        self.linear_2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.act_2 = nn.ReLU(inplace=True)

        self.linear_3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.act_3 = nn.ReLU(inplace=True)

        self.linear_4 = nn.Linear(64, 32)
        self.bn4 = nn.BatchNorm1d(32)
        self.act_4 = nn.ReLU(inplace=True)

        # 移除原有的 Softmax 和 BatchNorm，因为 nn.CrossEntropyLoss 需要直接输入 Logits
        self.linear_5 = nn.Linear(32, classes)

    def forward(self, x):
        # 展平输入：形状变为 (BatchSize, 256)
        x = torch.flatten(x, start_dim=1)

        x = self.act_1(self.bn1(self.linear_1(x)))
        x = self.act_2(self.bn2(self.linear_2(x)))
        x = self.act_3(self.bn3(self.linear_3(x)))
        x = self.act_4(self.bn4(self.linear_4(x)))

        # 输出原始 Logits
        x = self.linear_5(x)
        return x


class DAMNet(nn.Module):
    """
    Dense Attention Mechanism Network (DAM-Net)
    Adapted for arbitrary patch size via AdaptiveAvgPool2d.
    """

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        self.conv_block = ConvolutionBlock(in_channels, 32)

        self.se_1 = SEBlock(64)
        self.dense_1 = DenseLayer(64)
        self.se_12 = SEBlock(64)

        self.trans_1 = TransitionLayer(64, 64)

        self.se_2 = SEBlock(64)
        self.dense_2 = DenseLayer(64)
        self.se_22 = SEBlock(64)

        self.trans_2 = TransitionLayer(64, 128)

        self.se_3 = SEBlock(128)
        self.dense_3 = DenseLayer(128)
        self.se_32 = SEBlock(128)

        self.trans_3 = TransitionLayer(128, 256)

        self.se_4 = SEBlock(256)
        self.dense_4 = DenseLayer(256)

        # 核心修改：使用自适应池化，强制把特征图池化到 1x1 尺寸。
        # 这样无论输入 Patch 多大，最终送入全连接层前的通道数恒为 256。
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.linear_layers = LinearLayer(num_classes)

    def forward(self, x):
        # x shape: (BS, Channels, H, W) -> 2D CNN format
        x = self.conv_block(x)

        x = self.se_1(x)
        x = self.dense_1(x)
        x = self.se_12(x)

        x = self.trans_1(x)

        x = self.se_2(x)
        x = self.dense_2(x)
        x = self.se_22(x)

        x = self.trans_2(x)

        x = self.se_3(x)
        x = self.dense_3(x)
        x = self.se_32(x)

        x = self.trans_3(x)
        x4 = self.se_4(x)
        x = self.dense_4(x4)

        # 将空间维度 (H, W) 池化为 (1, 1)
        x = self.adaptive_pool(x)

        # 展平并分类
        x = self.linear_layers(x)
        return x