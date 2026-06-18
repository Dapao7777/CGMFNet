import torch
import torch.nn as nn

__all__ = ["HybridSN"]


class HybridSN(nn.Module):
    """
    HybridSN: Exploring 3-D-2-D CNN Feature Hierarchy for Hyperspectral Image Classification
    Reference: IEEE GRSL 2020
    """

    def __init__(self, in_channels: int, num_classes: int, patch_size: int = 15):
        super().__init__()
        self.in_chs = in_channels
        self.patch_size = patch_size

        # [核心注意]: HybridSN 的标准 3D 卷积核在深度方向依次为 7, 5, 3。
        # 如果 PCA 降维后的通道数(in_channels)过少，会导致 3D 卷积核大于输入尺寸而报错。
        # 这里加入自适应保护：如果通道数少于7，则自动缩小卷积核深度。
        k1 = min(7, self.in_chs)
        k2 = min(5, max(1, self.in_chs - k1 + 1))
        k3 = min(3, max(1, self.in_chs - k1 - k2 + 2))

        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=8, kernel_size=(k1, 3, 3)),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=8, out_channels=16, kernel_size=(k2, 3, 3)),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(in_channels=16, out_channels=32, kernel_size=(k3, 3, 3)),
            nn.ReLU(inplace=True)
        )

        self.x1_shape = self.get_shape_after_3dconv()

        self.conv4 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.x1_shape[1] * self.x1_shape[2],
                out_channels=64,
                kernel_size=(3, 3)
            ),
            nn.ReLU(inplace=True)
        )

        self.x2_shape = self.get_shape_after_2dconv()

        self.dense1 = nn.Sequential(
            nn.Linear(self.x2_shape, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4)
        )

        self.dense2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4)
        )

        self.dense3 = nn.Linear(128, num_classes)

    def get_shape_after_3dconv(self):
        # 动态计算经过 3D 卷积后的 Tensor 形状
        x = torch.zeros((1, 1, self.in_chs, self.patch_size, self.patch_size))
        with torch.no_grad():
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
        return x.shape

    def get_shape_after_2dconv(self):
        # 动态计算经过 2D 卷积后的 Tensor 形状
        x = torch.zeros((1, self.x1_shape[1] * self.x1_shape[2], self.x1_shape[3], self.x1_shape[4]))
        with torch.no_grad():
            x = self.conv4(x)
        return x.shape[1] * x.shape[2] * x.shape[3]

    def forward(self, x):
        # 输入格式通常为 (Batch, Channels, Height, Width)
        # 3D CNN 需要额外增加一维深度通道：(Batch, 1, Channels, Height, Width)
        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        # 将 3D Tensor 压平重组，以适应 2D 卷积
        x = x.view(x.shape[0], x.shape[1] * x.shape[2], x.shape[3], x.shape[4])

        x = self.conv4(x)

        # 展平输入到全连接层
        x = x.contiguous().view(x.shape[0], -1)

        x = self.dense1(x)
        x = self.dense2(x)
        out = self.dense3(x)
        return out