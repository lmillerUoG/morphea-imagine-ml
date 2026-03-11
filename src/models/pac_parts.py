""" Parts of the PAC model"""

import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """
    1x1 conv followed by 3x3 conv, each with GroupNorm + ReLU
    First conv mixes spectral channels, second adds spatial context
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=False),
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
    Downscaling with MaxPool(2), then apply spectral-spatial conv refinement
    Halves H and W, increasing channel width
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
    Late fusion by masked average pooling over non-background pixels,
    then concatenation of lesion, control and abs difference vectors
    """
    def __init__(self):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

    def pool(self, x):
        return self.gap(x).flatten(1)   # (B, C)        
    
    def masked_pool(self, x, mask):
        """Apply foreground mask before averaging"""

        mask = (mask > 0.5).to(x.dtype)
        x_masked = x * mask
        numerator = x_masked.sum(dim=(2,3)) # (B, C)
        denominator = mask.sum(dim=(2,3)).clamp(min=1e-6)   # (B, 1)

        vector = numerator / denominator    # (B, C)
        return vector

    def forward(self, fm, fc, mm=None, mc=None):
        if mm is None:
            mm = (fm.abs().sum(dim=1, keepdim=True) > 0).float()
        if mc is None:
            mc = (fc.abs().sum(dim=1, keepdim=True) > 0).float()

        # fm, fc: (B, C, H', W') from the two encoders
        vm = self.masked_pool(fm, mm) # (B, C)
        vc = self.masked_pool(fc, mc)
        vd = torch.abs(vm - vc)
        v_cat = torch.cat([vm, vc, vd], dim=1)  # (B, 3C)
        return v_cat
    
class TwinHead(nn.Module):
    """
    Classification head: small MLP -> logits
    """
    def __init__(self, in_features, hidden_features, num_classes, dropout=0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_features, num_classes)
        )

    def forward(self, v_cat):
        logits = self.classifier(v_cat)    # (B, num_classes)

        return logits