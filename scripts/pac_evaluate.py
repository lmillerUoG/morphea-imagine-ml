import argparse
import sys
import csv
import logging
from pathlib import Path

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

@torch.inference_mode()
def evaluate(model, loader, device, amp=False):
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

        # mixed precision inference
        with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
            logits = model(xm, xc, mm, mc)           # forward pass (B, 2)

        probs = F.softmax(logits, dim=1)     # probability of classes (B, 2)
        preds = probs.argmax(dim=1)          # predicted class (B,)

        # per-sample rows
        for pid, yt, p, yp in zip(pair_ids, y, probs, preds):
            p0 = float(p[0].item())
            p1 = float(p[1].item())
            
            rows.append({
                "pair_id": str(pid),
                "y_true": int(yt.item()),
                "prob_class0": p0,
                "prob_class1": p1,
                "pred_class": int(yp.item()),
            })

    # build arrays from per-sample rows
    y_true = np.array([r['y_true'] for r in rows], dtype=np.int64)  # ground truth class
    y_pred = np.array([r['pred_class'] for r in rows], dtype=np.int64)  # predicted class label
    # continuous scores
    y_score = np.array([r['prob_class1'] for r in rows], dtype=np.float32)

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

    return metrics, rows

def write_csv(rows, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=
            ['pair_id', 'y_true', 'prob_class0', 'prob_class1', 'pred_class']
        )
        writer.writeheader()
        writer.writerows(rows)

def main():
    """CLI to evaluate a saved checkpoint on the test split."""
    p = argparse.ArgumentParser(description='Evaluate PSE Classifier checkpoint on test split')
    p.add_argument('--ckpt', type=str, required=True, help='Path to .pth/.pt state_dict')
    p.add_argument('--dir-export', type=str, required=True, help='Folder with *_cube.dat + CSV')
    p.add_argument('--csv-name', type=str, default='morphea_image_metadata_anon.csv')

    p.add_argument('--in-channels', type=int, default=204)
    p.add_argument('--classes', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--amp', action='store_true', default=False)

    p.add_argument('--kfold-k', type=int, default=5, help='Number of folds')
    p.add_argument('--fold-idx', type=int, default=0, help='Which fold to use as validation (0..k-1)')
    p.add_argument('--seed', type=int, default=2025, help='Seed for deterministic fold split')
    p.add_argument('--subset', choices=['val', 'test'], default='test', help='Which split to evaluate')

    p.add_argument('--out-dir', type=str, default='outputs/preds', help='Directory to save predictions CSV')
    p.add_argument("--out-name", type=str, default=None, help='Optional custom CSV filename (default: predictions_<subset>.csv)')
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # build test set loader 
    dataset = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, role=args.subset, kfold_k=args.kfold_k, fold_idx=args.fold_idx, seed=args.seed, transform=None)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False) # pin memory can be enabled for faster GPU transfers
    
    # device & model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    model = PAClassifier(n_channels=args.in_channels, n_classes=args.classes, base=32).to(device)

    # load checkpoint, supports raw state_dict or dict containing 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        state_dict = state['model']
    else:
        state_dict = state
    model.load_state_dict(state_dict)

    # evaluate metrics
    metrics, rows = evaluate(model, loader, device, amp=args.amp)

    if np.isnan(metrics['auroc']):
        auroc_str = "nan"
    else:
        auroc_str = f"{metrics['auroc']:.4f}"

    print(f'{args.subset.upper()}: accuracy {metrics['accuracy']:.4f} | balanced acc {metrics['balanced_acc']:.4f} | AUROC {auroc_str} '
          f'\nrecall {metrics['recall']:.4f} | precision {metrics['precision']:.4f} | specificity {metrics['specificity']:.4f} | f1-score {metrics['f1']:.4f} '
          f'\nTP {metrics['tp']}, TN {metrics['tn']}, FP {metrics['fp']}, FN {metrics['fn']} | Total {metrics['n']}')

    # save CSV
    out_dir=Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_name is None:
        out_csv = out_dir / f'fold_{args.fold_idx}_predictions_{args.subset}.csv'
    else:
        out_csv = out_dir / args.out_name

    write_csv(rows, out_csv)
    logging.info(f"Wrote prediction to: {out_csv}")

if __name__ == '__main__':
    main()
