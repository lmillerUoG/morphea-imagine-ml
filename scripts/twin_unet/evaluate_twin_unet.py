import argparse
import sys
import csv
import logging
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# import dataset + model
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.twin_unet.twin_unet_model import TwinUNetClassifier

@torch.inference_mode()
def evaluate(model, loader, device, amp=False):
    """Return classificatrion accuracy on a given DataLoader"""
    model.eval()

    tp = tn = fp = fn = 0
    correct, total = 0, 0

    rows = []

    for batch in loader:
        x_m = batch['x_m'].to(device, dtype=torch.float32)   # morphea cube
        x_c = batch['x_c'].to(device, dtype=torch.float32)   # control cube
        y = batch['label'].to(device, dtype=torch.long)     # activity label
        pair_ids = batch['pair_id']

        # mixed precision inference
        with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
            logits = model(x_m, x_c)           # forward pass

        probs = F.softmax(logits, dim=1)     # probability of classes
        preds = probs.argmax(dim=1)         # predicted class

        # metrics bookeeping
        correct += (preds == y).sum().item() # count correct
        total += y.size(0)                   # count total
        
        # confusion matrix for binary (0/1)
        # positive class = 1 (active)
        tp += ((preds == 1) & (y == 1)).sum().item()
        tn += ((preds == 0) & (y == 0)).sum().item()
        fp += ((preds == 1) & (y == 0)).sum().item()
        fn += ((preds == 0) & (y == 1)).sum().item()

        # per-sample rows
        for pid, yt, p, yp in zip(pair_ids, y, probs, preds):
            p0 = float(p[0].item())

            if p.numel() > 1:
                p1 = float(p[1].item())
            else:
                p1 = 0.0
            
            rows.append({
                "pair_id": str(pid),
                "y_true": int(yt.item()),
                "prob_class0": p0,
                "prob_class1": p1,
                "pred_class": int(yp.item()),
            })

    accuracy = correct/max(total, 1)
    recall = tp / max(tp + fn, 1)
    precision = tp / max (tp + fp, 1)
    f1 = (2 * tp) / max((2 * tp + fp + fn), 1)
    specificity = tn / max(tn + fp, 1)
    balanced_acc = 0.5 * (recall + specificity)

    metrics = {
        "accuracy" : accuracy,
        "balanced_acc": balanced_acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "recall":recall,
        "precision": precision,
        "specificity": specificity,
        "f1" : f1,
        "n": total
    }

    return metrics, rows

def write_csv(rows, out_csv):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=
            ["pair_id", "y_true", "prob_class0", "prob_class1", "pred_class"]
        )
        writer.writeheader()
        writer.writerows(rows)

def main():
    """CLI to evaluate a saved checkpoint on the test split."""
    p = argparse.ArgumentParser(description='Evaluate Twin U-Net checkpoint on test split')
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

    p.add_argument('--out-dir', type=str, default='outputs/preds/twin_unet', help='Directory to save predictions CSV')
    p.add_argument("--out-name", type=str, default=None, help='Optional custom CSV filename (default: predictions_<subset>.csv)')
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    # build test set loader 
    val_set = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, role='val', kfold_k=args.kfold_k, fold_idx=args.fold_idx, seed=args.seed, transform=None)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False) # can set pin_memory=True for GPU
    
    # device & model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    model = TwinUNetClassifier(n_channels=args.in_channels, n_classes=args.classes, bilinear=False).to(device)

    # load checkpoint, accept raw stat_dict or dict with 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        state_dict = state['model']
    else:
        state_dict = state
    model.load_state_dict(state_dict)

    # evaluate metrics
    metrics, rows = evaluate(model, val_loader, device, amp=args.amp)
    print(f"Test: accuracy {metrics['accuracy']:.4f} | balanced acc {metrics['balanced_acc']:.4f} "
          f"\nrecall {metrics['recall']:.4f} | precision {metrics['precision']:.4f} | specificity {metrics['specificity']:.4f} | f1-score {metrics['f1']:.4f}"
          f"\nTP {metrics['tp']}, TN {metrics['tn']}, FP {metrics['fp']}, FN {metrics['fn']} | Total {metrics['n']}")

    # save CSV
    out_dir=Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.out_name is None:
        out_csv = out_dir / f"fold_{args.fold_idx}_predictions_val.csv"
    else:
        out_csv = out_dir / args.out_name

    write_csv(rows, out_csv)
    logging.info(f"Wrote prediction to: {out_csv}")

if __name__ == '__main__':
    main()
