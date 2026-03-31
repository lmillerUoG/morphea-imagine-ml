
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import logging

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

# import canonical HSI dimensions from utils
from IMAGINE_utils import LINES as H, SAMPLES as W, BANDS as C

class ImagineExportPairs(Dataset):
    """ 
    Dataset returning morphea-control hyperspectral pairs from an anonymised export 
    Returns dict with: xm (lesion cube), xc (control cube), label (inactive/active), pair_id
    """
    def __init__(
            self, root, 
            csv_name, role = 'train', 
            kfold_k = 5, fold_idx = 0, 
            seed = 2025, transform=None, 
            pairs: Optional[List[Tuple[str, str, int]]]=None
            ):
        super().__init__()

        self.root = Path(root)
        self.csv_name = csv_name
        self.transform = transform

        self.train_pairs: List[Tuple[str, str, int]] = []
        self.val_pairs: List[Tuple[str, str, int]] = []
        self.test_pairs: List[Tuple[str, str, int]] = []

        # validate args
        if role not in {'train', 'val', 'test', 'external'}:
            raise ValueError("role must be 'train', 'val', 'test' or 'external'")
        if kfold_k < 2:
            raise ValueError("kfold_k must be >= 2")
        if not (0 <= fold_idx < kfold_k):
            raise ValueError("fold_idx must be in [0, kfold_k - 1]")
        
        # if pairs are already computed, skip filtering and splitting
        if pairs is not None:
            self.ids = pairs
            logging.info(
                f'ImagineExportPairs | subset={role} | k={kfold_k} | fold={fold_idx} | '
                f'pairs={len(self.ids)} | root={self.root} | (precomputed split)'
            )
            return

        # resolve CSV path
        csv_path = self.root / self.csv_name
        if not self.root.exists():
            raise FileNotFoundError(f"Data root not found: {self.root}")
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        # load metadata csv
        meta = pd.read_csv(csv_path)

        # check required columns
        if not {'Mask Name Anon', 'Control Name Anon'} <= set(meta.columns):
            raise ValueError("CSV must contain 'Mask Name Anon' and 'Control Name Anon' columns.")
        
        has_active = 'Active' in meta.columns

        if (role != 'external') and (not has_active):
            raise ValueError("CSV must contain 'Active' column for train/val/test roles.")
        
        # 1) METADATA FILTERING
        n_csv_total = len(meta)

        if has_active:
            # drop rows lacking ids or labels
            meta2 = meta.dropna(subset=['Mask Name Anon', 'Control Name Anon', 'Active']).copy()
            n_drop_missing = n_csv_total - len(meta2)

            # normalise labels
            meta2['Active'] = meta2['Active'].astype(str).str.strip().str.lower()

            # drop control rows
            n_controls = (meta2['Active'] == 'na').sum()
            meta2 = meta2[meta2['Active'] != 'na'].copy()

            # map 'Active' column to numeric classes
            def map_active(value):
                if value == 'active':
                    return 1
                elif value == 'inactive':
                    return 0
                return None # unknown / unsupported label
        
            meta2['activity_label'] = meta2['Active'].apply(map_active)

            # drop rows where activity could not be interpreted
            n_drop_label = meta2['activity_label'].isna().sum()
            meta3 = meta2.dropna(subset=["activity_label"]).copy()
            meta3["activity_label"] = meta3["activity_label"].astype(int)

            meta = meta3

        else:
            # blind external inference path
            meta2 = meta.dropna(subset=['Mask Name Anon', 'Control Name Anon']).copy()
            n_drop_missing = n_csv_total - len(meta2)
            n_controls = 0
            n_drop_label = 0
            meta2['activity_label'] = -1    # label unavailable 
            meta = meta2
        
        # log once
        if role in {'train', 'external'}:
            logging.info(
                f'Metadata CSV: total rows={n_csv_total} | '
                f'dropped missing fields={n_drop_missing} | '
                f'dropped unknown activity={n_drop_label} | '
                f'eligible lesion rows (active/inactive)={len(meta3)}, control rows (na)={n_controls}'
            )

        # 2) BUILD CANDIDATE PAIRS

        # build list of (lesion_uid, control_uid, activity_label)
        raw_ids: List[Tuple[str, str, int]] = []
        for _, row in meta.iterrows():
            uid_m = str(row["Mask Name Anon"])      # lesion cube UID
            uid_c = str(row["Control Name Anon"])   # control cube UID
            label = int(row["activity_label"])      # 0/1
            raw_ids.append((uid_m, uid_c, label))

        
        # 3) FILTER PAIRS THAT EXIST ON DISK

        all_pairs: List[Tuple[str, str, int]] = []
        
        missing_m_count = 0
        missing_m_list: List[Tuple[str, str]] = []
        missing_c_count = 0
        missing_c_list: List[Tuple[str, str]] =[]
        missing_both_count = 0
        missing_both_list: List[Tuple[str, str]] = []

        for uid_m, uid_c, label in raw_ids:
            dat_m = self.root / f"{uid_m}_cube.dat"
            dat_c = self.root / f"{uid_c}_cube.dat"

            contains_m = dat_m.exists()
            contains_c = dat_c.exists()

            if contains_m and contains_c:
                all_pairs.append((uid_m, uid_c, label))
                continue
            elif (not contains_m) and (not contains_c):
                missing_both_count += 1
                missing_both_list.append((uid_m, uid_c))
            elif not contains_m:
                missing_m_count += 1
                missing_m_list.append((uid_m, uid_c))
            else:
                missing_c_count +=1
                missing_c_list.append((uid_m, uid_c))

        dropped = missing_m_count + missing_c_count + missing_both_count

        # log once
        if dropped and role in {'train', 'external'}:
            logging.warning(
                f'Export File: Dropped {dropped} rows that could not form valid pairs '
                f'(missing lesion={missing_m_count}, missing control={missing_c_count}, missing both={missing_both_count}).'
            )
            """
            # DEBUG FOR MISSING CUBES
            if missing_m_list:
                logging.warning(f'Rows missing lesion cube: {missing_m_list}')
            if missing_c_list:
                logging.warning(f'Rows missing control cube: {missing_c_list}')
            if missing_both_list:
                logging.warning(f'Rows missing both cubes: {missing_both_list}')
            """
        
        if len(all_pairs) == 0:
            raise RuntimeError("No valid (lesion, control) pairs found after filtering for existing cube files.")

        # skip set splitting if using external test set
        if role == 'external':
            self.ids = all_pairs
            logging.info(f'ImagineExportPairs | subset=external | pairs={len(self.ids)} | root={self.root}')
            return

        # 4) SET SPLITTING - hold out stratified test set once, run stratified k-fold split on remaining train/val pool
        
        labels_all = np.array([p[2] for p in all_pairs], dtype=np.int64)
        X_all = np.arange(len(all_pairs))

        # one stratified shuffle split, trainval vs test
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)

        trainval_pairs = []
        test_pairs = []

        for trainval_idx, test_idx in sss.split(X_all, labels_all):
            for i in trainval_idx:
                trainval_pairs.append(all_pairs[i])

            for i in test_idx:
                test_pairs.append(all_pairs[i])

        # stratified k-fold on trainval_pairs
        labels_tv = np.array([p[2] for p in trainval_pairs], dtype=np.int64)
        X_tv =np.arange(len(trainval_pairs))

        skf = StratifiedKFold(n_splits=kfold_k, shuffle=True, random_state=seed)
        
        # choose one fold as validation
        for i, (train_idx, val_idx) in enumerate(skf.split(X_tv, labels_tv)):
            if i == fold_idx:
                break
        else:
            raise RuntimeError(f"fold_idx {fold_idx} not produced by StratifiedKFold")

        train_pairs = [trainval_pairs[i] for i in train_idx]
        val_pairs = [trainval_pairs[i] for i in val_idx]

        self.train_pairs = train_pairs
        self.val_pairs = val_pairs
        self.test_pairs = test_pairs

        # select ids based on role
        if role=='train':
            self.ids = train_pairs
        elif role=='val':
            self.ids = val_pairs
        elif role=='test':
            self.ids = test_pairs
        elif role=='external':
            self.ids = all_pairs

        else:
            raise ValueError("Invalid role, expected 'train', 'val', 'test' or 'external'.")

        logging.info(
            f"ImagineExportPairs | subset={role} | k={kfold_k} | fold={fold_idx} | "
            f"pairs={len(self.ids)} | root={self.root} "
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
        
        # load both cubes in channel first format for PyTorch
        xm = self._load_cube_chw(dat_m) # (C,H,W)
        xc = self._load_cube_chw(dat_c) # (C,H,W)

        # convert to torch tensors
        xmt = torch.from_numpy(xm)
        xct = torch.from_numpy(xc)

        mm = (xmt.abs().sum(dim=0, keepdim=True) > 0).to(dtype=torch.float32)   # (1,H,W)
        mc = (xct.abs().sum(dim=0, keepdim=True) > 0).to(dtype=torch.float32)

        # apply optional transform 
        if self.transform is not None:
            out = self.transform(xmt, xct, mm, mc)
            if len(out) == 2:
                xmt, xct = out
            else:
                xmt, xct, mm, mc = out

        # build output dict
        sample = {
            'xm': xmt,
            'xc': xct,
            'mask_m': mm,
            'mask_c': mc,
            'label': torch.tensor(int(activity), dtype=torch.long),
            'lesion_id': uid_m,
            'control_id': uid_c,
            'pair_id': f'{uid_m}_{uid_c}'
        }
        return sample
    
    @staticmethod
    def _load_cube_chw(path):
        """
        read ENVI BIL float 32 cube written by exporter
        returns array as (C,H,W) float32 for PyTorch
        """
        raw = np.fromfile(path, dtype=np.float32)
        try:
            bil = raw.reshape(H, C, W)
        except ValueError as e:
            raise ValueError(
                f'Unexpected file size for {path}. Expected {H*C*W}, got {raw.size}.'
            ) from e
        
        chw = np.transpose(bil, (1, 0, 2))  # (C, H, W)
        chw = np.ascontiguousarray(chw)     # ensures contiguous layout

        return chw
