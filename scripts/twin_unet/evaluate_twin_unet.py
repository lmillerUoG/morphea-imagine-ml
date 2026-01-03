import argparse
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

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

    for batch in loader:
        x_m = batch['x_m'].to(device, dtype=torch.float32)   # morphea cube
        x_c = batch['x_c'].to(device, dtype=torch.float32)   # control cube
        y = batch['label'].to(device, dtype=torch.long)     # activity label

        # mixed precision inference
        with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
            logits = model(x_m, x_c)           # forward pass

        preds = logits.argmax(dim=1)         # predicted class

        # accuracy bookeeping
        correct += (preds == y).sum().item() # count correct
        total += y.size(0)                   # count total
        
        # confusion matrix for binary (0/1)
        # positive class = 1 (active)
        tp += ((preds == 1) & (y == 1)).sum().item()
        tn += ((preds == 0) & (y == 0)).sum().item()
        fp += ((preds == 1) & (y == 0)).sum().item()
        fn += ((preds == 0) & (y == 1)).sum().item()

    accuracy = correct/max(total, 1)

    recall = tp / max(tp + fn, 1)
    precision = tp / max (tp + fp, 1)
    f1 = (2 * tp) / max((2 * tp + fp + fn), 1)
    specificity = tn / max(tn + fp, 1)
    balanced_acc = 0.5 * (recall + specificity)

    return {
        "accuracy" : accuracy,
        "balanced_acc": balanced_acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "recall":recall,
        "precision": precision,
        "specificity": specificity,
        "f1" : f1,
        "n": total
    }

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
    args = p.parse_args()

    # build test set loader 
    ds_test = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, subset='test')
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, 
                        num_workers=args.num_workers, pin_memory=True)
    
    # device + model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TwinUNetClassifier(n_channels=args.in_channels, n_classes=args.classes, bilinear=False).to(device)

    # load checkpoint, accept raw stat_dict or dict with 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        sd = state['model']
    else:
        sd = state
    model.load_state_dict(sd)

    # evaluate accuarcy
    metrics = evaluate(model, dl_test, device, amp=args.amp)
    print(f"Test: accuracy {metrics['accuracy']:.4f} | balanced acc {metrics['balanced_acc']:.4f} "
          f"\nrecall {metrics['recall']:.4f} | precision {metrics['precision']:.4f} | specificity {metrics['specificity']:.4f} | f1-score {metrics['f1']:.4f}"
          f"\nTP {metrics['tp']}, TN {metrics['tn']}, FP {metrics['fp']}, FN {metrics['fn']} | Total {metrics['n']}")

if __name__ == '__main__':
    main()
