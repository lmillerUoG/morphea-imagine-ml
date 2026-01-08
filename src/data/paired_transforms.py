"""Paired geometric data augementation for hyperspectral lesion-control pairs."""

import torch

class PairedRandomFlipRotate:
    """
    Samples one of 8 unique transforms:
    - rotate by k*90 degrees, k in {0,1,2,3}
    - optionally apply horizontal flip
    Applies to both lesion and control tensors
    """
    def __call__(self, x_m, x_c):
        """
        Apply paired random geometric augmentation.
        Called every time a training sample is fetched, "online stochastic augmentation".
        """
        # ensure lesion and control tensors are compatible
        if x_m.shape != x_c.shape:
            raise ValueError("Transform expects lesion and control to have identical shapes.")
        
        if (x_m.ndim != 3) or (x_c.ndim != 3):
            raise ValueError("Transform expects input shape (C, H, W).")
        
        if x_m.dtype != x_c.dtype:
            raise ValueError("Transform expects lesion and contol to have the same dtype.")
        
        # choose one of 8 transforms uniformly
        code = torch.randint(low=0, high=8, size=(1,)).item()   # code 0-7

        # flip flag (0 or 1): no flip = codes 0-3, flip = 4-7
        k = code % 4
        do_hflip = (code >= 4)

        # 90 degree rotation (no interpolation)
        if k:
            x_m = torch.rot90(x_m, k=k, dims=(1, 2))
            x_c = torch.rot90(x_c, k=k, dims=(1, 2))

        # horizonal flip (width dimension)
        if do_hflip:
            x_m = torch.flip(x_m, dims=(2,))
            x_c = torch.flip(x_c, dims=(2,))

        return x_m, x_c
