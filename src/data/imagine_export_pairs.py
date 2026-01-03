
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# import canonical HSI dimensions from utils
from IMAGINE_utils import LINES as H, SAMPLES as W, BANDS as C


class SplitConfig:
    """
    Control deterministic splitting
    """
    def __init__(self, seed=2025, val_size=4, test_size=4):
        self.seed = seed
        self.val_size = val_size
        self.test_size = test_size

class ImagineExportPairs(Dataset):
    """ 
    Dataset returning Morphea-Control hyperspectral pairs from a anonymised export 
    Returns: x_m (lesion cube), x_c (control cube), label (active/inactive), pair
    """
    def __init__(self, root: str, csv_name: str, subset: str, split_cfg: Optional[SplitConfig]=None, transform: Optional[callable]=None):
        super().__init__()

        self.root = Path(root)
        self.csv_name = csv_name
        self.subset = subset

        if split_cfg is not None:
            self.split_cfg = split_cfg
        else:
            self.split_cfg = SplitConfig()

        self.transform = transform #optional for augmentation

        # load CSV
        csv_path = self.root / self.csv_name
        assert self.root.exists(), f"Data root not found: {self.root}"
        assert csv_path.exists(), f"CSV not found: {csv_path}"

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
            return None
        
        meta["activity_label"] = meta["Active"].apply(map_active)

        # drop rows where activity could not be interpreted
        meta = meta.dropna(subset=["activity_label"]).copy()
        meta["activity_label"] = meta["activity_label"].astype(int)
        
        # build list of (lesion_uid, control_uid, activity_label)
        raw_ids: List[Tuple[str, str, int]] = [
            (str(row["Mask Name Anon"]), 
             str(row["Control Name Anon"]),
             int(row["activity_label"]))
            for _, row in meta.iterrows()
        ]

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

        # deterministic, seeded, stratified split on label
        train_pairs, val_pairs, test_pairs = self._split_pairs(
            all_pairs,
            val_size = self.split_cfg.val_size,
            test_size = self.split_cfg.test_size,
            seed = self.split_cfg.seed
        )

        if self.subset == 'train':
            self.ids = train_pairs
        elif self.subset == 'val':
            self.ids = val_pairs
        elif self.subset == 'test':
            self.ids = test_pairs
        else:
            raise ValueError("subset must be one of {'train', 'val', 'test'}")

        logging.info(
            f"ImagineExportPairs | subset={self.subset} | pairs={len(self.ids)} (dropped {dropped}) | root={self.root} | total_valid={len(all_pairs)}"
            f"\nsplit_cfg(seed={self.split_cfg.seed}, val={self.split_cfg.val_size}, test={self.split_cfg.test_size})"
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
            "label": torch.tensor(activity, dtype=torch.long),
            "pair_id": uid_m
        }
        return sample
    
    @staticmethod
    def _split_pairs(pairs: List[Tuple[str, str, int]], val_size, test_size, seed):
        """
        Deterministic stratified split
        - splits by label to keep representation in each subset
        Returns: train_pairs, val_pairs, test_pairs
        """
        total = len(pairs)
        if val_size < 0 or test_size < 0:
            raise ValueError("val_size and test_size must be >= 0")
        
        if val_size + test_size >= total:
            # need to be able train the model
            raise ValueError(
                f"val_size + test_size must be < total pairs. Recieved val={val_size}, test={test_size}, total={total}."
            )
        
        rng = np.random.default_rng(seed)

        actives = []
        inactives = [] 

        # Separate by label
        for p in pairs:
            if p[2] == 1:
                actives.append(p)
            elif p[2] == 0:
                inactives.append(p)
            else:
                raise ValueError(f"Unexpected label {p[2]} in pairs (expected 0 or 1).")

        rng.shuffle(actives)
        rng.shuffle(inactives)

        # target counts for val/test
        val_active = int(round(val_size * (len(actives) / total)))
        val_active = min(val_active, len(actives))  # check enough available

        test_active = int(round(test_size * (len(actives) / total)))
        test_active = min(test_active, max(0, len(actives)- val_active))

        val_inactive = val_size - val_active
        val_inactive = min(val_inactive, len(inactives))

        test_inactive = test_size - test_active
        test_inactive = min(test_inactive, max(0, len(inactives) - val_inactive))

        # build val/test sets
        val_pairs = actives[:val_active] + inactives[:val_inactive]
        test_pairs = actives[val_active: val_active + test_active] + inactives[val_inactive : val_inactive + test_inactive]

        # form train set
        used = set()
        train_pairs = []

        for pair in val_pairs + test_pairs:
            m = pair[0]
            c = pair[1]
            used.add((m, c))

        for p in pairs:
            if (p[0], p[1]) not in used:
                train_pairs.append(p)
        
        # final shuffle with splits
        rng.shuffle(train_pairs)
        rng.shuffle(val_pairs)
        rng.shuffle(test_pairs)

        return train_pairs, val_pairs, test_pairs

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