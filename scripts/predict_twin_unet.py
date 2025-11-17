import argparse
import logging
from pathlib import Path
import csv

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.imaging_export_pairs import ImagineExportPairs
from src.models.twin_unet.twin_unet_model import TwinUNetClassifier

@torch.inference_mode()
def predict_pairs(model,
                  loader,
                  device,
                  out_csv) -> None:
    """
    run predictyion on a Dataloader of morphea-control pairs and save result to csv
    """
    logging.info(f"Writing predictions to: {out_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        # header row
        writer.writerow(["pair_id", "prob_class0", "prob_class1", "pred_class"])

        for batch in loader:
            # move tensors to device
            x_m = batch["x_m"].to(device=device, dtype=torch.float32)
            x_c = batch["x_c"].to(device=device, dtype=torch.float32)
            pair_ids = batch=["pair_id"]    # list of strings
            
            # forward pass
            logits = model(x_m, x_c)    # (B, num_classes)
            probs = F.softmax(logits, dim=1)    # (B, num_classes)
            preds = probs.argmax(dim=1) # (B,)

            # write one csv row per pair
            for pid, p, pred in zip(pair_ids, probs, preds):
                p0 = float(p[0].item())

                if p.numel > 1:
                    p1 = float(p[1].item())
                else:
                    p1 = 0.0

                writer.writerow([pid, p0, p1, int(pred.item())])
    
    logging.info("Prediction finished.")

def get_args():
    parser = argparse.ArgumentParser(description="Predict Twin U-Net class labels for Morphea–Control pairs")

    # model / checkpoint
    parser.add_argument("--model", "-m", default="checkpoints/twin_unet/best.pth", metavar="FILE",
        help="Path to the model checkpoint (.pth) to load")

    # data
    parser.add_argument("--dir-export", type=str, required=True, help="Folder with *_cube.dat/.hdr and metadata CSV")
    parser.add_argument("--csv-name", type=str, default="morphea_image_metadata_anon.csv", help="Metadata CSV filename inside dir-export")
    parser.add_argument("--subset", type=str, default="test", choices=["train", "val", "test"], help="Which subset of ImagineExportPairs to run on")

    # model config
    parser.add_argument("--in-channels", "-c_in", type=int, default=204, help="Number of input channels (bands) for TwinUNetClassifier")
    parser.add_argument("--classes", "-c", type=int, default=2, help="Number of output classes")
    parser.add_argument("--bilinear", action="store_true", default=False, help="Use bilinear factor in encoder (kept for parity with baseline)")

    # inference
    parser.add_argument("--batch-size", "-b", type=int, default=1, help="Batch size for prediction DataLoader")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader workers")

    # output
    parser.add_argument("--out-dir", type=str, default="outputs/preds/twin_unet", help="Directory to save predictions CSV")
    parser.add_argument("--out-name", type=str, default=None, help="Optional custom CSV filename (default: predictions_<subset>.csv)")

    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    export_root = Path(args.dir_export)
    out_dir = Path(args.out_dir)
    if args.out_name is None:
        out_csv = out_dir / f"predictions_{args.subset}.csv"
    else:
        out_csv = out_dir / args.out_name

    # device
    device = torch.device('cuda' if torch.cude.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # dataset + DataLoader
    logging.info(f"Loading ImagineExportPairs subset='{args.subset}' "
                 f"from root='{export_root}', csv='{args.csv_name}'"
    )
    dataset = ImagineExportPairs(root=export_root, csv_name=args.csv_name, subset=args.subset)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    logging.info(f"Dataset size: {len(dataset)} pairs")

    # model
    model = TwinUNetClassifier( n_channels=args.in_channels, n_classes=args.classes, 
                               bilinear=args.bilinear).to(device)
    model = model.to(memory_format=torch.channels_last)

    # load checkpoint
    ckpt_path = Path(args.model)
    logging.info(f"Loading model checkpoint from: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device)

    # accept either raw state_dict or {'model': state_dict}
    if isinstance(state, dict) and "model" in state:
        state_dict = state["model"]
    else:
        state_dict = state
    model.load_state_dict(state_dict)
    logging.info("Model loaded successfully.")

    # run prediction
    predict_pairs(model=model, loader=loader, device=device, out_csv=out_csv)