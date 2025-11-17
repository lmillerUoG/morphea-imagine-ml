import argparse
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# import dataset + model
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.twin_unet.twin_unet_model import TwinUNetClassifier

@torch.inference_mode()
def evaluate(model, loader, device, amp=False):
    """Return classificatrion accuracy on a given DataLoader"""
    model.eval()
    correct, total = 0, 0

    for batch in loader:
        xm = batch['x_m'].to(device, dtype=torch.float32)   # morphea cube
        xc = batch['x_c'].to(device, dtype=torch.float32)   # control cube

        # prefer label from dataset, otherwise assume class '1'
        if 'label' in batch:
            y = batch['label'].to(device, dtype=torch.long)
        else:
            y = torch.ones(xm.size(0), dtype=torch.long, device=device)

        # mixed precision
        with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
            logits = model(xm, xc)           # forward pass
        preds = logits.argmax(dim=1)         # predicted class
        correct += (preds == y).sum().item() # count correct
        total += y.size(0)                   # count total
        accuracy = (correct/max(total, 1)) if total else 0.0
    return accuracy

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
    ds_test = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, subset='Test')
    dl_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, 
                        num_workers=args.num_workers, pin_memory=True)
    
    # device + model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TwinUNetClassifier(in_channels=args.ckpt, map_location=device, num_classes=args.classes).to(device)

    # load checkpoint, accept raw stat_dict or dict with 'model'
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and 'model' in state:
        sd = state['model']
    else:
        state = state
    model.load_state_dict(sd)

    # evaluate accuarcy
    acc = evaluate(model, dl_test, device, amp=args.amp)
    print(f'Test accuracy: {acc:.4f}')

if __name__ == '__main__':
    main()
