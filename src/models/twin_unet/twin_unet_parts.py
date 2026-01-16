""" Parts of the Twin U-Net model"""
# fully connected layers defined in __init__ functions
# forward function passes data into neural network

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
            nn.GroupNorm(32, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, out_channels),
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
        self.doubleConv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.pool(x)
        x = self.doubleConv(x)
        return x
    
class TwinFusion(nn.Module):
    """
    Late fusion for twin features |fm - fc| followed by a 1x1 conv
    """
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, fm, fc):
        # fm, fc: (B, C, H', W') from the two encoders
        fd = torch.abs(fm - fc)      # element-wise feature difference
        fused = self.fusion_conv(fd) # channel mixing
        return fused    
    
class TwinHead(nn.Module):
    """
    Classification head: global average pooling -> linear -> logits
    """
    def __init__(self, channels, num_classes, topk=1.0):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)  # (B, C, 1, 1)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, z):
        # z: (B, C, H', W')
        pooled = self.gap(z).flatten(1)     # (B, C)
        logits = self.classifier(pooled)    # (B, num_classes)

        return logits