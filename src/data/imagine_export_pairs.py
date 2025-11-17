
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# import canonical HSI dimensions from utils
from IMAGINE_utils import LINES as H, SAMPLES as W, BANDS as C

class ImagineExportPairs(Dataset):
    """ 
    Dataset returning Morphea-Control hyperspectral pairs from a anonymised export 
    """
    def __init__(self, root: str, csv_name: str, subset: str, transform: Optional[callable]=None):
        super().__init__()

        self.root = Path(root)
        self.csv_name = csv_name
        self.subset = subset
        self.transform = transform #optional

        # basic path checks
        csv_path = self.root / self.csv_name
        assert self.root.exists(), f"Data root not found: {self.root}"
        assert csv_path.exists(), f"CSV not found: {csv_path}"

        # read metadata csv and keep valid rows
        meta = pd.read_csv(csv_path)
        if not {"Mask Name Anon", "Control Name Anon"} <= set(meta.columns):
            raise ValueError(
                "CSV must contain 'Mask Name Anon' and 'Control Name Anon' columns."
            )
        meta = meta.dropna(subset=["Mask Name Anon", "Control Name Anon"]).copy()

        # deterministic split by hash lesion id
        key = meta["Mask Name Anon"].astype(str)
        bucket = key.apply(lambda s: abs(hash(s)) % 100)

        if self.subset == "train":
            meta = meta[bucket < 80]
        elif self.subset == "val":
            meta = meta[(bucket >= 80) & (bucket < 90)]
        elif self.subset == "test":
            meta = meta[bucket >= 90]
        else:
            raise ValueError("subset must be one of {'train', 'val', 'test'}")
        
        # build in-memory list of pairs
        self.ids: List[Tuple[str, str]] = [
            (str(row["Mask Name Anon"]), str(row["Control Name Anon"]))
            for _, row in meta.iterrows()
        ]

        logging.info(
            f"ImagineExportPairs | subset={self.subset} | pairs={len(self.ids)} | root={self.root}"
        )

    # required Dataset API
    def __len__(self) -> int:
        """return total number of pairs"""
        return len(self.ids)
    
    def __getitem__(self, i) -> Dict[str, Any]:
        """return one morphea-control pair as tensors"""
        uid_m, uid_c = self.ids[i]

        # resolve full paths to .dat cubes
        dat_m = self.root / f"{uid_m}_cube.dat"
        dat_c = self.root / f"{uid_c}_cube.dat"
        if not dat_m.exists():
            raise FileNotFoundError(f"Missing lesion cube: {dat_m}")
        if not dat_c.exists():
            raise FileNotFoundError(f"Missing control cube: {dat_c}")
        
        # load both cubes -> preprocess -> tensors
        xm = self._load_cube(dat_m)         # (H,W,C)
        xc = self._load_cube(dat_c)         # (H,W,C)
        xm = self._zscore_inside_mask(xm)   # (C,H,w)
        xc = self._zscore_inside_mask(xc)   # (C,H,W)

        # convert to torch tensors
        xmt = torch.from_numpy(xm)
        xct = torch.from_numpy(xc)

        # apply optional transfrom (band selction or augmentation
        if self.transform is not None:
            xmt, xct = self.transform(xmt, xct)

        # build output dict
        sample = {
            "x_m": xmt,
            "x_c": xct,
            "label": torch.ones((), dtype=torch.long), # 1 = lesion class (placeholder)
            "pair_id": uid_m
        }
        return sample
    
    @staticmethod
    def _load_cube(path) -> np.ndarray:
        """
        read ENVI BIL float 32 cube written by exporter
        returns array as (H,W,C) float32
        """
        raw = np.fromfile(path, dtype=np.float32)
        try:
            bil = raw.reshape(H, C, W)      # (lines, bands, samples)
        except ValueError as e:
            raise ValueError(
                f"Unexpected file size for {path}. Expected {H*C*W}, got {raw.size}."
            ) from e
        hwc = np.transpose(bil, (0, 2, 1))  # -> (H, W, C)
        return hwc.astype(np.float32, copy=False)
    
    @staticmethod
    def _zscore_inside_mask(hwc) -> np.ndarray:
        """
        per-band z-score using only nonzero pixels (avoiding background bias)
        returns channel-first (C, H, W) float32 fpr PyTorch
        """
        roi =  (hwc != 0).any(axis=2)   # (H, W) True where any band not equal 0
        if roi.any():
            pix = hwc[roi]  # (N, C)
            mean = pix.mean(axis=0, keepdims=True)
            std = pix.std(axis=0, keepdims=True) + 1e-6     # avoid div by zero

            flat = hwc.reshape(-1, hwc.shape[-1]).astype(np.float32)
            norm = ((flat - mean) / std).reshape(hwc.shape)
        else:
            flat = hwc.reshape(-1, hwc.shape[-1]).astype(np.float32)
            mean = flat.mean(axis=0, keepdims=True)
            std = flat.std(axis=0, keepdims=True) + 1e-6
            norm = ((flat - mean) / std).reshape(hwc.shape)

        chw = np.transpose(norm, (2, 0, 1)).astype(np.float32, copy=False)
        if chw.shape[0] != C:
            raise ValueError(f"Expected {C} bands, got {chw.shape[0]}")
        return chw
