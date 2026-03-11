""" Full PAC classifier assembly from encoder, fusion and head modules"""

from .pac_parts import *
import torch.nn.functional as F

class PAClassifier(nn.Module):
    def __init__(self, n_channels, n_classes, base=32):
        """
        n_channels: input bands
        n_classes: output classes
        base: base width of encoder channels
        """
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        self.spec_stem = nn.Sequential(
            nn.Conv2d(n_channels, base, kernel_size=1, bias=False),
            nn.GroupNorm(32, base),
            nn.ReLU(inplace=True)
        )
        # encoder downsampling
        self.inc = DoubleConv(base, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)

        bottleneck_channels = (base * 8)

        # pair fusion + classification head
        self.fusion = TwinFusion() # masked_pooling + lesion/control/difference fusion
        self.head = (TwinHead(in_features=(3 * bottleneck_channels), hidden_features=bottleneck_channels, num_classes=n_classes))

    def _encode(self, x, mask=None):
        """ Run one branch of the encoder and downsample the mask alongside features"""
        x = self.spec_stem(x)
        x1 = self.inc(x)
        mask2 = F.max_pool2d(mask, kernel_size=2, stride=2)
        x2 = self.down1(x1)
        mask3 = F.max_pool2d(mask2, kernel_size=2, stride=2)
        x3 = self.down2(x2)
        mask4 = F.max_pool2d(mask3, kernel_size=2, stride=2)
        x4 = self.down3(x3)
        x4 = x4 * mask4
        return x4, mask4
    
    def forward(self, xm, xc, mask_m=None, mask_c=None):
        """
        xm: (B, C, H, W) - morphea/lesion
        xc: (B, C, H, W) - control
        return: logits (B, n_classes)
        """
        if mask_m is None:
            mask_m = (xm.abs().sum(dim=1, keepdim=True) > 0).float()
        if mask_c is None:
            mask_c = (xc.abs().sum(dim=1, keepdim=True) > 0).float()
            
        fm, mm4 = self._encode(xm, mask_m)  # encode branch A
        fc, mc4 = self._encode(xc, mask_c)  # encode branch B (shared weights)
        z = self.fusion(fm, fc, mm4, mc4) # masked pooled late fusion at encoded features

        logits = self.head(z)   # MLP classification on fused pooled features
        return logits