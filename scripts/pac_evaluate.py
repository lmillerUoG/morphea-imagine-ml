import argparse
import sys
import csv
import logging
from pathlib import Path
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# import dataset + model
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.pac_model import PAClassifier
from src.data.paired_transforms import PairedROICropResize, PairedSelectBands, PairedCompose

def build_metadata_lookup(csv_path):
    """Load metadata CSV and build lookup by a lesion id"""
    meta =  pd.read_csv(csv_path)

    # keep only lesion rows, otherwise each pair appears twice
    meta = meta[meta['Morphea_Control'] == 'Morphea']

    candidate_cols = [
        'Erythema',
        'Induration',
        'Deep Atrophy',
        'Dermal Atrophy',
        'Dyspigmentation',
        'Sclerosis'
    ]

    # keep columns that exist in the CSV
    severity_cols = [c for c in candidate_cols if c in meta.columns]

    if 'Mask Name Anon' not in meta.columns:
        raise ValueError("Metadata CSV must contain 'Mask Name Anon'.")
    
    meta_lookup = {}
    for _, row in meta.iterrows():
        # lesion identifier used by dataset
        lesion_id = str(row['Mask Name Anon'])
        # store row as dict
        meta_lookup[lesion_id] = row.to_dict()

    return meta_lookup, severity_cols

def get_band_indices(band_mode):
    if band_mode == 'full':
        return list(range(204))
    if band_mode == 'lower_half':
        return list(range(0, 102))
    if band_mode == 'upper_half':
        return list(range(102, 204))
    
    if band_mode == '400_500':
        return list(range(1, 36))   # 400.20 - 498.80 nm
    
    if band_mode == '500_570':
        return list(range(36, 60))  # 501.72 - 569.12 nm
    
    if band_mode == '570_700':
        return list(range(60, 104)) # 572.07 - 699.60 nm
    
    if band_mode == '700_800':
        return list(range(104, 137)) #702.58 - 798.77nm
    
    if band_mode == '800_900':
        return list(range(137, 170)) # 801.79 - 899.06 nm
    
    if band_mode == '900_1004':
        return list(range(170, 204)) # 902.12 - 1003.58 nm
    raise ValueError(f"Unknown band_mode: {band_mode}")

@torch.inference_mode()
def evaluate(model, loader, device, amp=False, meta_lookup=None, severity_cols=None):
    """Evaluate model on a DataLoader and return classification metrics"""
    model.eval()

    rows = []

    for batch in loader:
        xm = batch['xm'].to(device, dtype=torch.float32)   # morphea cube
        xc = batch['xc'].to(device, dtype=torch.float32)   # control cube
        y = batch['label'].to(device, dtype=torch.long)     # activity label

        mm = batch.get('mask_m').to(device, dtype=torch.float32)
        mc = batch.get('mask_c').to(device, dtype=torch.float32)
        pair_ids = batch['pair_id']
        lesion_ids = batch['lesion_id']
        control_ids = batch['control_id']

        # mixed precision inference
        with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
            logits = model(xm, xc, mm, mc)           # forward pass (B, 2)

        probs = F.softmax(logits, dim=1)     # probability of classes (B, 2)
        preds = probs.argmax(dim=1)          # predicted class (B,)

        # per-sample rows
        for pid, lid, cid, yt, p, yp in zip(pair_ids, lesion_ids, control_ids, y, probs, preds):
            # extract true label and predicted label
            y_true_i = int(yt.item())
            y_pred_i = int(yp.item())
            # extract probabilities for each class
            p0 = float(p[0].item())
            p1 = float(p[1].item())
            
            # external test set may not contain labels
            if y_true_i in (0, 1):
                # determine correctness
                correct = int(y_true_i == y_pred_i)

                # determine confusion matrix category
                if y_true_i == 1 and y_pred_i == 1:
                    confusion_type = 'TP'
                elif y_true_i == 0 and y_pred_i == 0:
                    confusion_type = 'TN'
                elif y_true_i == 0 and y_pred_i == 1:
                    confusion_type = 'FP'
                else:
                    confusion_type = 'FN'
            else:
                correct = None
                confusion_type = 'NA'
            
            # dict representing the prediction
            row = {
                'pair_id': str(pid),
                'lesion_id': str(lid),
                'control_id': str(cid),
                'y_true': y_true_i,
                'prob_class0': p0,
                'prob_class1': p1,
                'pred_class': y_pred_i,
                'correct': correct,
                'confusion_type': confusion_type,
            }

            # append severity grades from metadata if available
            if meta_lookup is not None:
                lesion_meta = meta_lookup.get(str(lid), {})
                for col in (severity_cols or []):
                    row[col] = lesion_meta.get(col, None)

            rows.append(row)

    labeled_rows = [r for r in rows if r['y_true'] in (0, 1)]
    if labeled_rows:
        # build arrays from per-sample rows
        y_true = np.array([r['y_true'] for r in labeled_rows], dtype=np.int64)  # ground truth class
        y_pred = np.array([r['pred_class'] for r in labeled_rows], dtype=np.int64)  # predicted class label
        # continuous scores
        y_score = np.array([r['prob_class1'] for r in labeled_rows], dtype=np.float32)

        # number of samples evaluated
        n = int(y_true.size)

        # confusion matrix for binary classes [0,1]
        if n:
            cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        else:
            cm = np.zeros((2, 2), dtype=int)

        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0

        # classification metrics
        accuracy = accuracy_score(y_true, y_pred) if n else 0.0
        balanced_acc = balanced_accuracy_score(y_true, y_pred) if n else 0.0
        recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0) if n else 0.0
        precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0) if n else 0.0
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0) if n else 0.0

        # compute specificity, not provided in sklearn for binary
        if (tn + fp) > 0:
            specificity = float(tn / (tn + fp))
        else:
            specificity = 0.0

        # area under roc, only if both classes exist
        auroc = float('nan')
        if n > 0 and (np.unique(y_true).size == 2):
            auroc = float(roc_auc_score(y_true, y_score))

        metrics = {
            'accuracy' : float(accuracy),
            'balanced_acc': float(balanced_acc),
            'auroc': float(auroc),
            'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn),
            'recall': float(recall),
            'precision': float(precision),
            'specificity': float(specificity),
            'f1' : float(f1),
            'n': int(n),
            'has_labels': True
        }

    else:
        metrics = {
            'accuracy' : float('nan'),
            'balanced_acc': float('nan'),
            'auroc': float('nan'),
            'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0,
            'recall': float('nan'),
            'precision': float('nan'),
            'specificity': float('nan'),
            'f1' : float('nan'),
            'n': 0,
            'has_labels': False
        }

    return metrics, rows

def write_csv(rows, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return
    
    fieldnames = list(rows[0].keys())

    with out_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main():
    """CLI to evaluate a saved checkpoint on the val or test split."""
    p = argparse.ArgumentParser(description='Evaluate PAC Classifier checkpoint on test split')
    p.add_argument('--ckpt', type=str, required=True, help='Path to .pth/.pt state_dict')
    p.add_argument('--dir-export', type=str, required=True, help='Folder with *_cube.dat + CSV')
    p.add_argument('--csv-name', type=str, default='morphea_image_metadata_anon.csv')

    p.add_argument('--in-channels', type=int, default=204)
    p.add_argument('--classes', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--amp', action='store_true', default=False)

    p.add_argument('--kfold-k', type=int, default=5, help='Number of folds')
    p.add_argument('--fold-idx', type=int, default=0, help='Fold index for kfold mode (ignored in lopo mode)')
    
    p.add_argument('--split-mode', choices=['kfold', 'lopo', 'final'], default='kfold', help='Data splitting mode')
    p.add_argument('--test-patient', type=str, default=None, help='Held-out patient ID for lopo mode')
    p.add_argument('--val-size', type=float, default=0.15, help='Validation fraction from remaining non-test pool in lopo mode')
    p.add_argument('--split-seed', type=int, default=2025, help='Seed for deterministic fold split')
    p.add_argument('--subset', choices=['val', 'test', 'external'], default='test', help='Which split to evaluate')

    p.add_argument('--band-mode', choices=['full', 'lower_half', 'upper_half', '400_500', '500_570', '570_700', '700_800', '800_900', '900_1004'], default='full')

    p.add_argument('--out-dir', type=str, default='outputs/preds', help='Directory to save predictions CSV')
    p.add_argument("--out-name", type=str, default=None, help='Optional custom CSV filename (default: predictions_<subset>.csv)')
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    if args.split_mode == 'lopo' and args.subset != 'external':
        if args.test_patient is None:
            raise ValueError('--test-patient is required when --split-mode lopo')
        
    # build test set loader 
    band_indices = get_band_indices(args.band_mode)

    eval_transform = PairedCompose([PairedSelectBands(band_indices), PairedROICropResize(out_size=384, margin=0.05)])

    dataset = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, role=args.subset, kfold_k=args.kfold_k, fold_idx=args.fold_idx, split_seed=args.split_seed, transform=eval_transform, split_mode=args.split_mode, test_patient=args.test_patient, val_size=args.val_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False) # pin memory can be enabled for faster GPU transfers
    
    # device & model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    model = PAClassifier(n_channels=len(band_indices), n_classes=args.classes, base=32).to(device)

    # load checkpoint, supports raw state_dict or dict containing 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        state_dict = state['model']
    else:
        state_dict = state
    model.load_state_dict(state_dict)

    # build metadata lookup
    meta_lookup = None
    severity_cols = None

    meta_csv_path = Path(args.dir_export) / args.csv_name
    try:
        meta_lookup, severity_cols = build_metadata_lookup(meta_csv_path)
    except Exception as e:
        logging.warning(f"Metadata lookup unavailable: {e}")

    # evaluate metrics
    metrics, rows = evaluate(model, loader, device, amp=args.amp, meta_lookup=meta_lookup, severity_cols=severity_cols)

    if metrics.get('has_labels', False):
        if np.isnan(metrics['auroc']):
            auroc_str = 'nan'
        else:
            auroc_str = f"{metrics['auroc']:.4f}"

        print(f"{args.subset.upper()}: accuracy {metrics['accuracy']:.4f} | balanced acc {metrics['balanced_acc']:.4f} | AUROC {auroc_str} "
              f"\nrecall {metrics['recall']:.4f} | precision {metrics['precision']:.4f} | specificity {metrics['specificity']:.4f} | f1-score {metrics['f1']:.4f} "
              f"\nTP {metrics['tp']}, TN {metrics['tn']}, FP {metrics['fp']}, FN {metrics['fn']} | Total {metrics['n']}")
    else:
        print(f"{args.subset.upper()}: prediction generated successfully "
              f"(labels not available, classification metrics not computed)")

    # save CSV
    out_dir=Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_name is None:
        if args.subset == 'external':
            out_csv = out_dir / f"external_{args.band_mode}.csv"
        elif args.split_mode == 'kfold':
            out_csv = out_dir / f"kfold_{args.band_mode}_split{args.split_seed}_fold{args.fold_idx}_{args.subset}.csv"
        else:
            out_csv = out_dir / f"lopo_{args.band_mode}_test-{args.test_patient}_split{args.split_seed}_{args.subset}.csv"
    else:
        out_csv = out_dir / args.out_name

    write_csv(rows, out_csv)
    logging.info(f"Wrote prediction to: {out_csv}")

if __name__ == '__main__':
    main()
