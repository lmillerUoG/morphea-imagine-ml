"""Paired geometric data augmentation for hyperspectral lesion-control pairs."""

import logging

import torch
import torch.nn.functional as F

class PairedSelectBands:
    """
    Select a subset of spectral bands from lesion/control cubes.
    Masks are passed through unchanged.
    """
    def __init__(self, band_indices):
        self.band_indices = list(band_indices)

    def __call__(self, xm, xc, mm=None, mc=None):
        xm = xm[self.band_indices, :, :]
        xc = xc[self.band_indices, :, :]
        return xm, xc, mm, mc

class PairedCompose:
    """Compose paired transforms applied consistently to lesion/control tensors and optional masks"""
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, xm, xc, mm=None, mc=None):
        for t in self.transforms:
            out = t(xm, xc, mm, mc)

            if len(out) == 2:
                xm, xc = out
            elif len(out) == 4:
                xm, xc, mm, mc = out
            else:
                raise ValueError('Transform must return (xm, xc) or (xm, xc, mm, mc)')

        return xm, xc, mm, mc

class PairedROICropResize:
    """
    Crop lesion and control cubes into their own ROIs, then apply a shared pair-wise 
    scaling rule based on the larger ROI side and return centered outputs of size (out_size, out_size).
    Masks are cropped and transformed alongside cubes
    """
    def __init__(self, out_size=384, margin=0.05, max_up=2.0):
        self.out_size = out_size
        self.margin = margin
        self.max_up = max_up
    
    def __call__(self, xm, xc, mm=None, mc=None):
        # compute each ROI box + side
        box_m = self._roi_square_box(xm)
        box_c = self._roi_square_box(xc)

        side_m = box_m[2] if box_m is not None else 0
        side_c = box_c[2] if box_c is not None else 0

        # shared scaling decision for the pair, use larger ROI side
        side_pair = max(max(side_m, side_c), 1)

        # crop both independently
        xm_crop, mm_crop = self._crop_from_box(xm, mm, box_m)
        xc_crop, mc_crop = self._crop_from_box(xc, mc, box_c)

        # apply same scale policy to both
        xm_out, mm_out = self._scale_crop(xm_crop, mm_crop, side_pair)
        xc_out, mc_out = self._scale_crop(xc_crop, mc_crop, side_pair)

        return xm_out, xc_out, mm_out, mc_out
    
    def _roi_square_box(self, x):
        """Return (y0, x0, side) for square ROI"""
        C, H, W = x.shape
        # find ROI mask from non-zero pixels
        mask = (x.abs().sum(dim=0) > 0.0)

        if not torch.any(mask):
            logging.warning('No ROI mask present')
            return None
        
        # compute bounding box from mask
        ys, xs = torch.where(mask)

        # height
        y0 = int(ys.min().item())
        y1 = int(ys.max().item()) + 1
        roi_h = y1 - y0

        # width
        x0 = int(xs.min().item())
        x1 = int(xs.max().item()) + 1
        roi_w = x1 - x0

        # expand box by margin for safety 
        pad_y = int(round(roi_h * self.margin))
        pad_x = int(round(roi_w * self.margin))

        # clamp
        y0 = max(0, y0 - pad_y)
        y1 = min(H, y1 + pad_y)
        x0 = max(0, x0 - pad_x)
        x1 = min(W, x1 + pad_x)
        
        # ensure crop region is square
        side = max(y1 - y0, x1 - x0)
        cy = (y0 + y1)/2.0
        cx = (x0 + x1)/2.0

        # build square around centre
        y0 = int(round(cy - side/2.0))
        x0 = int(round(cx - side/2.0))
        y1 = y0 + side
        x1 = x0 + side

        # shift square window in bounds
        if y0 < 0:  # top above 0, shift down
            y1 -= y0
            y0 = 0 

        if y1 > H:  # bottom below H, shift up
            shift = y1 - H
            y0 = max(0, y0 - shift)
            y1 = H

        if x0 < 0:  # left side beyond 0, shift right
            x1 -= x0
            x0 = 0

        if x1 > W: # right side beyond W, shift left
            shift = x1 - W
            x0 = max(0, x0 - shift)
            x1 = W

        side = min(y1 - y0, x1 - x0)
        if side <= 0:
            return None
        
        return int(y0), int(x0), int(side)


    def _crop_from_box(self, x, mask, box):
        """Crop x to box, also returns cropped mask"""
        C, H, W = x.shape
        if box is None:
            x_zeros = x.new_zeros((C, 1, 1))
            if mask is None:
                return x_zeros, None
            m_zeros = x.new_zeros((1, 1, 1))
            return x_zeros, m_zeros
        
        y0, x0, side = box
        x_crop = x[:, y0:y0+side, x0:x0+side]

        if mask is None:
            return x_crop, None
        
        m_crop = mask[:, y0:y0+side, x0:x0+side]  # (1,side,side)

        return x_crop, m_crop

    def _scale_crop(self, x_crop, mask_crop, side_pair):
        """Apply paired scaling decision, returns centered (C,out,out) with background zeros"""
        C, H, W = x_crop.shape
        T = self.out_size

        # paste into side_pair x side_pair canvas so both branches share spatial scaling basis
        x_sp = x_crop.new_zeros((C, side_pair, side_pair))

        yy = (side_pair - H) // 2
        xx = (side_pair - W) // 2
        x_sp[:, yy:yy+H, xx:xx+W] = x_crop

        if mask_crop is not None:
            mask_sp = x_crop.new_zeros((1, side_pair, side_pair))
            mask_sp[:, yy:yy+H, xx:xx+W] = mask_crop
        else:
            mask_sp = None

        if side_pair == T:
            if mask_sp is not None:
                x_sp = x_sp * mask_sp
            return x_sp, mask_sp

        if side_pair > T:
            # shrink to T (avoiding aliasing)
            x_rs = F.interpolate(x_sp.unsqueeze(0), size=(T, T), mode='area').squeeze(0)

            if mask_sp is not None:
                mask_rs = F.interpolate(mask_sp.unsqueeze(0), size=(T, T), mode='nearest').squeeze(0).clamp(0, 1)
                x_rs = x_rs * mask_rs   # removes any halo non-zeros
            else:
                mask_rs = None
            return x_rs, mask_rs
        
        # scale up only if required magnification does not exceed max_up
        scale = T / float(side_pair)
        if scale <= self.max_up:
            x_rs = F.interpolate(x_sp.unsqueeze(0), size=(T, T), mode='nearest').squeeze(0)

            if mask_sp is not None:
                mask_rs = F.interpolate(mask_sp.unsqueeze(0), size=(T, T), mode='nearest').squeeze(0).clamp(0, 1)
                x_rs = x_rs * mask_rs
            else:
                mask_rs = None

            return x_rs, mask_rs

        # too much upscaling, just paste crop onto black canvas
        x_out = x_crop.new_zeros((C, T, T))
        mask_out = x_crop.new_zeros((1, T, T))
        # find center
        yy2 = (T - side_pair)//2
        xx2 = (T - side_pair)//2
        x_out[:, yy2:yy2+side_pair, xx2:xx2+side_pair] = x_sp

        if mask_sp is not None:
            mask_out[:, yy2:yy2+side_pair, xx2:xx2+side_pair] = mask_sp
            x_out = x_out * mask_out
        else:
            mask_out = None
            
        return x_out, mask_out
    
class PairedRandomFlipRotate:
    """
    Samples one of 8 unique transforms:
    - rotate by k*90 degrees, k in {0,1,2,3}
    - optionally apply horizontal flip
    Applies to both lesion and control tensors
    """
    def __call__(self, xm, xc, mm=None, mc=None):
        """
        Apply paired random geometric augmentation.
        Called every time a training sample is fetched, "online stochastic augmentation".
        """
        # ensure lesion and control tensors are compatible
        if xm.shape != xc.shape:
            raise ValueError("Transform expects lesion and control to have identical shapes.")
        
        if (xm.ndim != 3) or (xc.ndim != 3):
            raise ValueError("Transform expects input shape (C, H, W).")
        
        if xm.dtype != xc.dtype:
            raise ValueError("Transform expects lesion and control to have the same dtype.")
        
        # choose one of 8 transforms uniformly
        code = torch.randint(low=0, high=8, size=(1,)).item()   # code 0-7

        # flip flag (0 or 1): no flip = codes 0-3, flip = 4-7
        k = code % 4
        do_hflip = (code >= 4)

        # 90 degree rotation (no interpolation)
        if k:
            xm = torch.rot90(xm, k=k, dims=(1, 2))
            xc = torch.rot90(xc, k=k, dims=(1, 2))
            if mm is not None:
                mm = torch.rot90(mm, k=k, dims=(1, 2))
            if mc is not None:
                mc = torch.rot90(mc, k=k, dims=(1, 2))

        # horizontal flip (width dimension)
        if do_hflip:
            xm = torch.flip(xm, dims=(2,))
            xc = torch.flip(xc, dims=(2,))
            if mm is not None:
                mm = torch.flip(mm, dims=(2,))
            if mc is not None:
                mc = torch.flip(mc, dims=(2,))

        return xm, xc, mm, mc
