import torch
import os
from datetime import datetime
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.data.imagine_export_pairs import ImagineExportPairs
from src.data.paired_transforms import PairedCompose, PairedRandomFlipRotate, PairedROICropResize
from src.models.pac_model import PAClassifier

def hsi_to_rgb(x_chw, bands=(142, 95, 42)):
    """(C,H,W) -> (H,W,3) float32 in [0,1]"""
    r_band, g_band, b_band = bands
    
    def normalise_band(x_hw):
        low = x_hw.min()
        high = x_hw.max()

        if high == low:
            norm = (x_hw - low)/(1e-8)
        else:
            norm = (x_hw - low)/(high - low)
        
        return norm
    
    r = normalise_band(x_chw[r_band])
    g = normalise_band(x_chw[g_band])
    b = normalise_band(x_chw[b_band])

    rgb = torch.stack([r, g, b], dim=-1)    # (H,W,3)
    return rgb.to(torch.float32).clamp(0,1)

def hsi_to_grey(x_chw):
    """(C,H,W) -> (H,W)"""
    x_hw = x_chw.mean(dim=0)

    low = x_hw.min()
    high = x_hw.max()

    if low == high:
        norm = (x_hw - low) / 1e-8
    else:
        norm = (x_hw - low) / (high - low)
    
    return norm

def main(args):

    run_id = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    out_root = Path(args.out_root)
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # dataset without transform (raw)
    ds_raw = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, transform=None)

    if args.use_transform:
        transform = PairedCompose([PairedROICropResize(out_size=384), PairedRandomFlipRotate()])
        ds_tf = ImagineExportPairs(root=args.dir_export, csv_name=args.csv_name, transform=transform)
    else:
        ds_tf = None

    if args.use_model:
        model = PAClassifier(n_channels=204, n_classes=2)
        state = torch.load(args.checkpoint, map_location='cpu')

        if isinstance(state, dict) and 'model' in state:
            state_dict = state['model']
        else:
            state_dict = state
        model.load_state_dict(state_dict, strict=True)
        model.eval()

    else:
        model = None

    for i in range(min(args.n_samples, len(ds_raw))):
        
        sample = ds_raw[i]
        xm = sample['xm']
        xc = sample['xc']
        pair_id = sample.get('pair_id')

        def save_rgb(rgb_hwc, path):
            plt.imsave(path, rgb_hwc.detach().cpu().numpy())

        ## raw
        save_rgb(hsi_to_rgb(xm), out_dir / f'{pair_id}_xm_raw.png')
        save_rgb(hsi_to_rgb(xc), out_dir / f'{pair_id}_xc_raw.png')

        ## transform
        if ds_tf is not None:
            tf = ds_tf[i]
            xm_t = tf['xm']
            xc_t = tf['xc']

            save_rgb(hsi_to_rgb(xm_t), out_dir / f'{pair_id}_xm_tf.png')
            save_rgb(hsi_to_rgb(xc_t), out_dir / f'{pair_id}_xc_tf.png')
        else:
            xm_t, xc_t = xm, xc

        # model stages
        with torch.no_grad():
            xm_in = xm_t.unsqueeze(0)  # (1,C,H,W)
            xc_in = xc_t.unsqueeze(0)

            m1 = model.inc(xm_in)
            m2 = model.down1(m1)
            m3 = model.down2(m2)
            m4 = model.down3(m3)
            m5 = model.down4(m4)
    
            c1 = model.inc(xc_in)
            c2 = model.down1(c1)
            c3 = model.down2(c2)
            c4 = model.down3(c3)
            c5 = model.down4(c4)

            diff = torch.abs(m5 - c5)

            def save_grey(grey_f, path):
                grey = hsi_to_grey(grey_f[0])
                plt.imsave(path, grey.detach().cpu().numpy(), cmap='gray')

            #save_grey(m1, out_dir / f'{pair_id}_xm_down1.png')
            #save_grey(m2, out_dir / f'{pair_id}_xm_down2.png')
            #save_grey(m3, out_dir / f'{pair_id}_xm_down3.png')
            #save_grey(m4, out_dir / f'{pair_id}_xm_down4.png')
            #save_grey(c4, out_dir / f'{pair_id}_xc_down4.png')
            save_grey(diff, out_dir / f'{pair_id}_xm_diff.png')

    print('Saved to:', out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir-export', required=True)
    parser.add_argument('--csv-name', required=True)
    parser.add_argument('--n-samples', type=int, default=10)
    parser.add_argument('--out-root', type=str, default='outputs/visuals')

    parser.add_argument('--use-transform', action='store_true')
    parser.add_argument('--use-model', action='store_true')
    parser.add_argument('--checkpoint', type=str)
    args = parser.parse_args()

    main(args)