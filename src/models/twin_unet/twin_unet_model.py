""" Full assembly of the parts to form the complete network """

from .twin_unet_parts import *

class TwinUNetClassifier(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False, base=64):
        """
        n_channels: input bands
        n_classes: output classes
        bilinear: controls bottleneck factor
        base: base width (64 -> 128 -> 256 -> 512)
        """
        super(TwinUNetClassifier, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # encoder path
        self.inc = (DoubleConv(n_channels, base))
        self.down1 = (Down(base, base * 2))
        self.down2 = (Down(base * 2, base * 4))
        self.down3 = (Down(base * 4, base * 8))

        factor = 2 if bilinear else 1
        self.down4 = (Down(base * 8, (base * 16) // factor))

        # bottleneck channels, 1024//factor when base=64
        bottleneck_channels = (base * 16) // factor

        # twin-specific classifier (replaces Up/OutConv)
        self.fusion = (TwinFusion(bottleneck_channels)) # |fm - fc| -> 1x1 conv
        self.head = (TwinHead(bottleneck_channels, n_classes, topk=0.05))  # top-k spatial pooling -> linear classifier

    def _encode(self, x):
        """ Run one branch of the encoder"""
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4) # bottleneck feature map
        return x5
    
    def forward(self, x_m, x_c):
        """
        x_m: (B, C, H, W) - morphea/lesion
        x_c: (B, C, H, W) - control
        return: logits (B, n_classes)
        """
        fm = self._encode(x_m)  # encode branch A
        fc = self._encode(x_c)  # encode branch B (shared weights)
        z = self.fusion(fm, fc) # late fusion at bottleneck resolution
        logits = self.head(z)   # pooled classification
        return logits
    
    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.fusion = torch.utils.checkpoint(self.fusion)
        self.head = torch.utils.checkpoint(self.head)