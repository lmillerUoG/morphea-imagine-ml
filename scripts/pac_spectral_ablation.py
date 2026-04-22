import argparse
from pathlib import Path
import csv
import logging

import torch
import numpy as np

from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.pac_model import PAClassifier
from src.data.paired_transforms import PairedROICropResize

BRANCH_MODES = [
    'lesion',
    'control',
    'both'
]

# contiguous spectral groups across 204 bands
BAND_GROUPS_8 = [
    list(range(0, 25)),
    list(range(25, 50)),
    list(range(50, 75)),
    list(range(75, 100)),
    list(range(100, 125)),
    list(range(125, 150)),
    list(range(150, 175)),
    list(range(175, 204))
]

# biologically / spectrally meaningful groups across 204 bands
BAND_GROUPS_6 = [
    list(range(1, 36)),     # 400-498 nm
    list(range(36, 60)),    # 501-569 nm
    list(range(60, 104)),   # 572-699 nm
    list(range(104, 137)),  # 702-798 nm
    list(range(137, 170)),  #801-899 nm
    list(range(170, 204))   # 902-1003 nm
]

BAND_GROUPS_2 = [
    list(range(0, 102)),
    list(range(102, 204))
]

ALL_BANDS = [list(range(0,204))]

# labels for saving/plotting
GROUP_LABELS_8 = [
    'G1_0_24',
    'G2_25_49',
    'G3_50_74',
    'G4_75_99',
    'G5_100_124',
    'G6_125_149',
    'G7_150_174',
    'G8_175_203'
]

GROUP_LABELS_6 = [
    '400_500',
    '500_570',
    '570_700',
    '700_800',
    '800_900',
    '900_1004'
]

GROUP_LABELS_2 = [
    'G1_0_101',
    'G2_101_203'
]

ALL_LABEL = ['ALL_BANDS']

def apply_band_ablation(x, band_indices):
    """
    Zero-out selected spectral bands
    x: tensor (B, C, H, W)
    band_indices: lists of band indices to remove
    """
    x = x.clone()
    x[:, band_indices, :, :] = 0.0  # zero selected indices
    return x

@torch.inference_mode()
def evaluate_with_ablation(model, loader, device, band_indices=None, branch_mode='both'):
    """Run evaluation optionally with spectral ablation applied"""
    model.eval()

    y_true = []
    y_pred = []
    y_score = []

    for batch in loader:
        # load inputs
        xm = batch['xm'].to(device, dtype=torch.float32)
        xc = batch['xc'].to(device, dtype=torch.float32)
        y = batch['label'].to(device, dtype=torch.long)

        # load masks
        mm = batch['mask_m'].to(device, dtype=torch.float32)
        mc = batch['mask_c'].to(device, dtype=torch.float32)

        # apply ablation specified
        if band_indices is not None:
            if branch_mode == 'lesion':
                xm = apply_band_ablation(xm, band_indices)
            elif branch_mode == 'control':
                xc = apply_band_ablation(xc, band_indices)
            elif branch_mode == 'both':
                xm = apply_band_ablation(xm, band_indices)
                xc = apply_band_ablation(xc, band_indices)
            else:
                raise ValueError(f'Unknown branch_mode: {branch_mode}')

        # forward pass
        logits = model(xm, xc, mm, mc)

        # convert logits to probabilities
        probs = torch.softmax(logits, dim=1)

        # predicted class
        preds = probs.argmax(dim=1)

        # store results
        y_true.extend(y.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_score.extend(probs[:,1].cpu().numpy())

    # convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_score = np.array(y_score)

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
        'n': int(n)
    }

    return metrics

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
    p = argparse.ArgumentParser()
    
    p.add_argument('--ckpt', type=str, required=True, help='Path to .pth/.pt state_dict')
    p.add_argument('--dir-export', type=str, required=True, help='Folder with *_cube.dat + CSV')
    p.add_argument('--csv-name', type=str, default='morphea_image_metadata_anon.csv')

    p.add_argument('--in-channels', type=int, default=204)
    p.add_argument('--classes', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--num-workers', type=int, default=0)

    p.add_argument('--kfold-k', type=int, default=5, help='Number of folds')
    p.add_argument('--fold-idx', type=int, default=0, help='Which fold to evaluate (0..k-1)')
    p.add_argument('--split_seed', type=int, default=2025, help='Seed for deterministic fold split')
    p.add_argument('--subset', choices=['val', 'test'], default='test', help='Which split to evaluate')

    p.add_argument('--out-dir', type=str, default='outputs/ablation', help='Directory to save ablation CSV')
    p.add_argument("--out-name", type=str, default=None, help='Optional custom CSV filename')
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # build test set loader 
    eval_transform = PairedROICropResize(out_size=384, margin=0.05)

    dataset = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, role=args.subset, kfold_k=args.kfold_k, fold_idx=args.fold_idx, split_seed=args.split_seed, transform=eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False) # pin memory can be enabled for faster GPU transfers
    
    # device & model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    model = PAClassifier(n_channels=args.in_channels, n_classes=args.classes, base=32).to(device)

    # load checkpoint, supports raw state_dict or dict containing 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        state_dict = state['model']
    else:
        state_dict = state
    model.load_state_dict(state_dict)

    # baseline eval (no ablation)
    baseline = evaluate_with_ablation(model, loader, device, band_indices=None)

    print('Baseline:', baseline)

    results = []

    # loop through each spectral group
    for label, bands in zip(GROUP_LABELS_6, BAND_GROUPS_6):
        for branch_mode in BRANCH_MODES:

            metrics = evaluate_with_ablation(model, loader, device, band_indices=bands, branch_mode=branch_mode)

            # compute metric changes
            row = {
                'fold_idx': args.fold_idx,
                'subset': args.subset,
                'group': label,
                'branch_mode': branch_mode,
                    'band_start': bands[0],
                'band_end': bands[-1],

                'baseline_accuracy': baseline['accuracy'],
                'ablated_accuracy': metrics['accuracy'],
                'delta_accuracy': baseline['accuracy'] - metrics['accuracy'],

                'baseline_balanced_acc': baseline['balanced_acc'],
                'ablated_balanced_acc': metrics['balanced_acc'],
                'delta_balanced_acc': baseline['balanced_acc'] - metrics['balanced_acc'],

                'baseline_auroc': baseline['auroc'],
                'ablated_auroc': metrics['auroc'],
                'delta_auroc': baseline['auroc'] - metrics['auroc'],

                'baseline_recall': baseline['recall'],
                'ablated_recall': metrics['recall'],
                'delta_recall': baseline['recall'] - metrics['recall'],

                'baseline_specificity': baseline['specificity'],
                'ablated_specificity': metrics['specificity'],
                'delta_specificity': baseline['specificity'] - metrics['specificity'],

                'baseline_f1': baseline['f1'],
                'ablated_f1': metrics['f1'],
                'delta_f1': baseline['f1'] - metrics['f1'],

                'baseline_precision': baseline['precision'],
                'ablated_precision': metrics['precision'],
                'delta_precision': baseline['precision'] - metrics['precision'],

                'baseline_tp': baseline['tp'],
                'ablated_tp': metrics['tp'],
                'baseline_tn': baseline['tn'],
                'ablated_tn': metrics['tn'],
                'baseline_fp': baseline['fp'],
                'ablated_fp': metrics['fp'],
                'baseline_fn': baseline['fn'],
                'ablated_fn': metrics['fn'],
                'baseline_n': baseline['n'],
                'ablated_n': metrics['n'],
            }

            results.append(row)

            print(
                label,
                '|', branch_mode,
                '| delta AUROC:', row['delta_auroc'],
                '| delta balanced acc:', row['delta_balanced_acc'],
                '| delta recall:', row['delta_recall']
            )
        
    # save CSV
    out_dir=Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_name is None:
        out_csv = out_dir / f'fold_{args.fold_idx}_splitseed_{args.split_seed}_ablation.csv'
    else:
        out_csv = out_dir / args.out_name

    write_csv(results, out_csv)
    logging.info(f"Results saved to: {out_csv}")

if __name__ == '__main__':
    main()