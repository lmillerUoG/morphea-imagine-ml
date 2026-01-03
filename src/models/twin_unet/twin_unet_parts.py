""" Parts of the Twin U-Net model"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """
    Two 3x3 convs each followed by BN + ReLU
    in_channels -> out_channels (preserving H, W via padding=1)
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
    
class Down(nn.Module):
    """
    Downscaling with MaxPool(2) then DoubleConv
    halves H and W, increases channels
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool= nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x
    
class TwinFusion(nn.Module):
    """
    Late fusion for twin features |f_m - f_c| followed by a 1x1 conv
    """
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, fm, fc):
        # fm, fc: (B, C, H', W') from the two encoders
        fd = torch.abs(fm - fc) # element-wise difference
        return self.proj(fd)    # channel mixing
    
class TwinHead(nn.Module):
    """
    Classification head: top-k pooling pooling -> linear -> logits
    """
    def __init__(self, channels, num_classes, topk=0.05):
        super().__init__()
        self.fc = nn.Linear(channels, num_classes)
        self.topk = topk 

    def forward(self, z):
        # z: (B, C, H', W')

        # comnpute number of spatial positions for top-k pooling
        B, C, H, W = z.shape
        N = H * W
        # reshape tensor to a flattened list so it can be ranked
        zf = z.view(B, C, N)

        # choose k
        k = max(1, int(round(self.topk * N)))

        # compute top k values and average from selected values
        top_vals = torch.topk(zf, k=k, dim=2).values   # (B, C, k)
        pooled = top_vals.mean(dim=2)  # (B, C)

        return self.fc(pooled)