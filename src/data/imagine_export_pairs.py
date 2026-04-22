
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
            split_seed = 2025, transform=None, 
            pairs: Optional[List[Tuple[str, str, int]]]=None,
            split_mode = 'kfold',
            test_patient: Optional[str] = None,
            val_size = 0.15
            ):
        super().__init__()

        self.root = Path(root)
        self.csv_name = csv_name
        self.transform = transform

        self.train_pairs: List[Tuple[str, str, int]] = []
        self.val_pairs: List[Tuple[str, str, int]] = []
        self.test_pairs: List[Tuple[str, str, int]] = []

        self.split_info = {}

        # validate args
        if role not in {'train', 'val', 'test', 'external'}:
            raise ValueError("role must be 'train', 'val', 'test' or 'external'")

        if split_mode not in {'kfold', 'lopo', 'final'}:
            raise ValueError("split_mode must be 'kfold' or 'lopo'")

        if split_mode == 'kfold':
            if kfold_k < 2:
                raise ValueError("kfold_k must be >= 2")
            if not (0 <= fold_idx < kfold_k):
                raise ValueError("fold_idx must be in [0, kfold_k - 1]")

        if split_mode == 'lopo' and role != 'external':
            if test_patient is None:
                raise ValueError("test_patient must be provided when split_mode='lopo'")
            if not (0.0 < float(val_size) < 1.0):
                raise ValueError("val_size must be in (0, 1)")
            
        # if pairs are already computed, skip filtering and splitting
        if pairs is not None:
            self.ids = pairs
            logging.info(
                f'ImagineExportPairs | subset={role} | fold={fold_idx} | '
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
        required_cols = {'Mask Name Anon', 'Control Name Anon'}
        if split_mode == 'lopo' and role != 'external':
            required_cols.add('Mask Name')

        if not required_cols <= set(meta.columns):
            raise ValueError(f'CSV must contain columns: {sorted(required_cols)}')     
        has_active = 'Active' in meta.columns

        if (role != 'external') and (not has_active):
            raise ValueError("CSV must contain 'Active' column for train/val/test roles.")
        
        # 1) METADATA FILTERING
        n_csv_total = len(meta)

        if has_active:
            # drop rows lacking ids or labels
            drop_cols = ['Mask Name Anon', 'Control Name Anon', 'Active']
            if split_mode == 'lopo' and role != 'external':
                drop_cols.append('Mask Name')

            meta2 = meta.dropna(subset=drop_cols).copy()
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
                f'eligible lesion rows (active/inactive)={len(meta)}, control rows (na)={n_controls}'
            )

        # 2) BUILD CANDIDATE PAIRS

        # build list of (lesion_uid, control_uid, activity_label)
        raw_ids = []
        for _, row in meta.iterrows():
            uid_m = str(row["Mask Name Anon"])      # lesion cube UID
            uid_c = str(row["Control Name Anon"])   # control cube UID
            label = int(row["activity_label"])      # 0/1

            if split_mode == 'lopo' and role != 'external':
                mask_name = str(row['Mask Name']).strip()
                patient_id = mask_name.split('_')[0].lower()
                raw_ids.append((uid_m, uid_c, label, patient_id))
            else:
                raw_ids.append((uid_m, uid_c, label))

        
        # 3) FILTER PAIRS THAT EXIST ON DISK

        all_pairs = []
        
        missing_m_count = 0
        missing_m_list: List[Tuple[str, str]] = []
        missing_c_count = 0
        missing_c_list: List[Tuple[str, str]] =[]
        missing_both_count = 0
        missing_both_list: List[Tuple[str, str]] = []


        for item in raw_ids:
            if split_mode == 'lopo' and role != 'external':
                uid_m, uid_c, label, patient_id = item
            else:
                uid_m, uid_c, label = item

            dat_m = self.root / f"{uid_m}_cube.dat"
            dat_c = self.root / f"{uid_c}_cube.dat"

            contains_m = dat_m.exists()
            contains_c = dat_c.exists()

            if contains_m and contains_c:
                if split_mode == 'lopo' and role != 'external':
                    all_pairs.append((uid_m, uid_c, label, patient_id))
                else:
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
        if split_mode == 'kfold':
            labels_all = np.array([p[2] for p in all_pairs], dtype=np.int64)
            X_all = np.arange(len(all_pairs))

            # one stratified shuffle split, trainval vs test
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=split_seed)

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

            skf = StratifiedKFold(n_splits=kfold_k, shuffle=True, random_state=split_seed)
        
            # choose one fold as validation
            for i, (train_idx, val_idx) in enumerate(skf.split(X_tv, labels_tv)):
                if i == fold_idx:
                    break
            else:
                raise RuntimeError(f"fold_idx {fold_idx} not produced by StratifiedKFold")

            train_pairs = [trainval_pairs[i] for i in train_idx]
            val_pairs = [trainval_pairs[i] for i in val_idx]

            self.split_info = {
                'split_mode': 'kfold',
                'fold_idx': fold_idx
            }

        elif split_mode == 'lopo':
            # held-out patient test, mixed-patient val on the remainder
            available_patients = sorted(set(p[3] for p in all_pairs))

            if test_patient not in available_patients:
                    raise ValueError(
                        f"test_patient '{test_patient}' not found among valid paired patients: {available_patients}"
                    )

            test_pairs = [
                (uid_m, uid_c, label)
                for (uid_m, uid_c, label, pid) in all_pairs
                if pid == test_patient
            ]

            remain_pairs = [
                (uid_m, uid_c, label)
                for (uid_m, uid_c, label, pid) in all_pairs
                if pid != test_patient
            ]

            if len(test_pairs) == 0:
                raise RuntimeError(f"No valid paired samples found for held-out test patient '{test_patient}'.")

            if len(remain_pairs) < 2:
                raise RuntimeError("Not enough non-test pairs remaining to form train/val split.")

            labels_remain = np.array([p[2] for p in remain_pairs], dtype=np.int64)
            X_remain = np.arange(len(remain_pairs))

            sss_val = StratifiedShuffleSplit(
                n_splits=1,
                test_size=val_size,
                random_state=split_seed
            )

            for train_idx, val_idx in sss_val.split(X_remain, labels_remain):
                break
            else:
                raise RuntimeError("Failed to create train/val split for held-out patient mode.")

            train_pairs = [remain_pairs[i] for i in train_idx]
            val_pairs = [remain_pairs[i] for i in val_idx]

            if len(train_pairs) == 0 or len(val_pairs) == 0:
                raise RuntimeError(
                    f"Invalid held-out patient split: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}"
                )

            self.split_info = {
                'split_mode': 'lopo',
                'test_patient': test_patient,
                'test_n_pairs': len(test_pairs),
                'train_n_pairs': len(train_pairs),
                'val_n_pairs': len(val_pairs),
                'val_size': float(val_size),
                'split_seed': split_seed,
                'available_patients': available_patients
            }

        else:
            labels_all = np.array([p[2] for p in all_pairs], dtype=np.int64)
            X_all = np.arange(len(all_pairs))

            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=split_seed)

            for train_idx, val_idx in sss.split(X_all, labels_all):
                break

            train_pairs = [all_pairs[i] for i in train_idx]
            val_pairs = [all_pairs[i] for i in val_idx]
            test_pairs = [] # NO TEST PAIRS

            self.split_info = {
                'split_mode': 'final',
                'train_n_pairs': len(train_pairs),
                'val_n_pairs': len(val_pairs),
                'val_size': val_size,
                'split_seed': split_seed
            }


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

        else:
            raise ValueError("Invalid role, expected 'train', 'val', 'test' or 'external'.")

        if split_mode == 'kfold':
            logging.info(
                f'ImagineExportPairs | subset={role} | split_mode=kfold | k={kfold_k} | fold={fold_idx} | '
                f'pairs={len(self.ids)} | root={self.root}'
            )
        elif split_mode == 'lopo':
            logging.info(
                f'ImagineExportPairs | subset={role} | split_mode=lopo | '
                f'test_patient={self.split_info['test_patient']} | '
                f'pairs={len(self.ids)} | root={self.root}'
            )
        else:
            logging.info(
                f'ImagineExportPairs | subset={role} | split_mode=final | '
                f'pairs={len(self.ids)} | root={self.root}'        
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
