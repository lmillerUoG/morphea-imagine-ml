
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
    Returns: x_m (lesion cube), x_c (control cube), label (active/inactive), pair
    """
    def __init__(self, root: str, csv_name: str, role: str = 'train', kfold_k: int = 5, fold_idx: int = 0, seed: int = 2025, transform: Optional[callable]=None):
        super().__init__()

        self.root = Path(root)
        self.csv_name = csv_name
        self.transform = transform  # for augmentation

        if role not in {'train', 'val'}:
            raise ValueError("role must be 'train' or 'val'")
        if kfold_k < 2:
            raise ValueError("kfold_k must be >= 2")
        if not (0 <= fold_idx < kfold_k):
            raise ValueError("fold_idx must be in [0, 'kfold_k'-1]")

        # load CSV
        csv_path = self.root / self.csv_name
        if not self.root.exists():
            raise FileNotFoundError(f"Data root not found: {self.root}")
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        meta = pd.read_csv(csv_path)

        # check required columns
        if not {"Mask Name Anon", "Control Name Anon", "Active"} <= set(meta.columns):
            raise ValueError(
                "CSV must contain 'Mask Name Anon', 'Control Name Anon' and 'Active' columns."
            )
        
        # drop rows lacking ids or labels
        meta = meta.dropna(subset=["Mask Name Anon", "Control Name Anon", "Active"]).copy()

        # map 'Active' column to numeric labels
        def map_active(value):
            v = str(value).strip().lower()
            if v == "active":
                return 1
            elif v == "inactive":
                return 0
            return None # 'unsure' label
        
        meta["activity_label"] = meta["Active"].apply(map_active)

        # drop rows where activity could not be interpreted
        meta = meta.dropna(subset=["activity_label"]).copy()
        meta["activity_label"] = meta["activity_label"].astype(int)
        
        # build list of (lesion_uid, control_uid, activity_label)
        raw_ids: List[Tuple[str, str, int]] = []
        for _, row in meta.iterrows():
            uid_m = str(row["Mask Name Anon"])
            uid_c = str(row["Control Name Anon"])
            label = int(row["activity_label"])
            raw_ids.append((uid_m, uid_c, label))

        # filter out pairs missing a lesion or control cube on disk
        all_pairs: List[Tuple[str, str, int]] = []
        dropped = 0
        for uid_m, uid_c, label in raw_ids:
            dat_m = self.root / f"{uid_m}_cube.dat"
            dat_c = self.root / f"{uid_c}_cube.dat"

            if dat_m.exists() and dat_c.exists():
                all_pairs.append((uid_m, uid_c, label))
            else:
                dropped += 1
                logging.warning(
                    f"Skipping pair (lesion={uid_m}, control={uid_c}) "
                    f"because cube file is missing "
                    f"[lesion_exists={dat_m.exists()}, control_exists={dat_c.exists()}]"
                )
        
        if len(all_pairs) == 0:
            raise RuntimeError("No valid (lesion, control) pairs found after filtering for existing cube files.")

        # stratified k-fold split
        rng = np.random.default_rng(seed)

        # splt pairs into two lists by class for stratisfication
        actives = []
        inactives = []

        for p in all_pairs:
            if p[2] == 1:
                actives.append(p)
            elif p[2] == 0:
                inactives.append(p)
            else:
                raise ValueError(f"Invalid activity label {p[2]}, expected 0 or 1.")
        
        rng.shuffle(actives)
        rng.shuffle(inactives)

        # split each class list into k folds
        active_folds = np.array_split(np.array(actives, dtype=object), kfold_k)
        inactive_folds = np.array_split(np.array(inactives, dtype=object), kfold_k)

        # build validation fold
        val_pairs = list(active_folds[fold_idx]) + list(inactive_folds[fold_idx])

        # build training pairs as all other folds combined
        train_pairs: List[Tuple[str, str, int]] = []
        for i in range(kfold_k):
            # skip vlaidation fold
            if i == fold_idx:
                continue
            train_pairs.extend(list(active_folds[i]))
            train_pairs.extend(list(inactive_folds[i]))

        # shuffle for better training behaviour, still deterministic
        rng.shuffle(train_pairs) 
        rng.shuffle(val_pairs)     

        # select ids based on role
        if role=='train':
            self.ids = train_pairs
        elif role=='val':
            self.ids = val_pairs
        else:
            ValueError("Invalid role, expected 'train' or 'val'.")

        logging.info(
            f"ImagineExportPairs | subset={role} | k={kfold_k} | fold={fold_idx} | "
            f"pairs={len(self.ids)} (dropped {dropped}) | total_valid={len(all_pairs)} | root={self.root} "
        )

    # required Dataset API
    def __len__(self) -> int:
        """return total number of pairs"""
        return len(self.ids)
    
    def __getitem__(self, i) -> Dict[str, Any]:
        """return one morphea-control pair (+ activity label) as tensors"""
        uid_m, uid_c, activity = self.ids[i]

        # resolve full paths to .dat cubes
        dat_m = self.root / f"{uid_m}_cube.dat"
        dat_c = self.root / f"{uid_c}_cube.dat"
        if not dat_m.exists():
            raise FileNotFoundError(f"Missing lesion cube: {dat_m}")
        if not dat_c.exists():
            raise FileNotFoundError(f"Missing control cube: {dat_c}")
        
        # load both cubes -> change to channel first for PyTorch
        xm = self._load_cube(dat_m) # (H,W,C)
        xc = self._load_cube(dat_c) # (H,W,C)
        xm = self._to_chw(xm)       # (C,H,w)
        xc = self._to_chw(xc)       # (C,H,W)

        # convert to torch tensors
        xmt = torch.from_numpy(xm)
        xct = torch.from_numpy(xc)

        # apply optional transfrom 
        if self.transform is not None:
            xmt, xct = self.transform(xmt, xct)

        # build output dict
        sample = {
            "x_m": xmt,
            "x_c": xct,
            "label": torch.tensor(int(activity), dtype=torch.long),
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
    def _to_chw(hwc):
        """Convert (H,W,C) to (C,H,W) float32 for PyTorch"""
        chw = np.transpose(hwc, (2,0,1)).astype(np.float32, copy=False)
        if chw.shape[0] != C:
            raise ValueError(f"Expected {C} bands, got {chw.shape[0]}")
        return chw