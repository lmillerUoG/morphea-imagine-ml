import argparse
import logging
from pathlib import Path
from datetime import datetime
import json
import csv

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import random

import sys

# add project root to sys.path so "src" can be imported when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# paired model + pair dataset
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.pac_model import PAClassifier
from scripts.pac_evaluate import evaluate
from src.data.paired_transforms import PairedRandomFlipRotate, PairedCompose, PairedROICropResize, PairedSelectBands

# metrics logging
METRICS_FIELDS = [
    'epoch', 'lr', 'train_loss', 'train_acc', 'val_accuracy', 'val_balanced_acc', 'val_auroc', 'val_recall', 'val_precision',
    'val_specificity', 'val_f1', 'tp', 'tn', 'fp', 'fn', 'n_val'
]

def set_train_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

def append_metrics_row(csv_path, row):
    """Append one row of metrics to a csv file"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()

    with csv_path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        if not file_exists:
            writer.writeheader()
        filtered_row = {}
        for k in METRICS_FIELDS:
            filtered_row[k] = row.get(k)
        writer.writerow(filtered_row)

def train_model(
        model: nn.Module,
        device: torch.device,
        epochs: int = 5,
        batch_size: int = 1,
        learning_rate: float = 1e-3,
        save_checkpoint: bool = True,
        amp: bool = False,
        weight_decay: float = 1e-4,
        gradient_clipping: float = 1.0,
        export_root: str = 'data/export_miller',
        csv_name: str = 'morphea_image_metadata_anon.csv',
        run_dir: str = 'outputs/runs/debug_run',
        kfold_k: int = 5,
        fold_idx: int = 0,
        split_seed: int = 2025,
        train_seed: int = 1,
        band_mode: str = 'full',
        split_mode: str = 'kfold',
        test_patient : str =None,
        val_size: float = 0.15
        ):
    """Main training loop, on one k-fold split"""
    # set transforms for augmentation
    band_indices = get_band_indices(band_mode)
    
    train_transform = PairedCompose([PairedSelectBands(band_indices), PairedRandomFlipRotate(), PairedROICropResize(out_size=384, margin=0.05)])

    eval_transform = PairedCompose([PairedSelectBands(band_indices),PairedROICropResize(out_size=384, margin=0.05)])


    # build train/val/test datasets from anonymised export
    # build fold split once using base (role is irrelevant here, just used to trigger split logic)
    base = ImagineExportPairs(root=export_root, csv_name=csv_name, role='train', kfold_k=kfold_k, fold_idx=fold_idx, split_seed=split_seed, transform=None, split_mode=split_mode, test_patient=test_patient, val_size=val_size)
    
    # final mode trains on full dataset to prepare for external validation
    if split_mode == 'final':
        train_set = ImagineExportPairs(root=export_root, csv_name=csv_name, role='train', transform=train_transform, pairs=base.train_pairs, split_mode=split_mode)
        val_set = None
        test_set = None
    else:
        #training dataset for this fold (uses precomputed train pairs and augmentation)
        train_set = ImagineExportPairs(root=export_root, csv_name=csv_name, role='train', kfold_k=kfold_k, fold_idx=fold_idx, split_seed=split_seed, transform=train_transform, pairs=base.train_pairs, split_mode=split_mode, test_patient=test_patient, val_size=val_size)
        # val dataset for this fold (no random augmentation)
        val_set = ImagineExportPairs(root=export_root, csv_name=csv_name, role='val', kfold_k=kfold_k, fold_idx=fold_idx, split_seed=split_seed, transform=eval_transform, pairs=base.val_pairs ,split_mode=split_mode, test_patient=test_patient, val_size=val_size)
        # test dataset for this fold (evaluated once using checkpoint selected on val)
        test_set = ImagineExportPairs(root=export_root, csv_name=csv_name, role='test', kfold_k=kfold_k, fold_idx=fold_idx, split_seed=split_seed, transform=eval_transform, pairs=base.test_pairs, split_mode=split_mode, test_patient=test_patient, val_size=val_size)

    # Dataloaders
    loader_args = dict(batch_size=batch_size, num_workers=2 if (device.type == "cuda") else 0, pin_memory=(device.type == "cuda")) 
    train_loader = DataLoader(train_set, shuffle=True, **loader_args) # shuffle for training data
    val_loader = None if val_set is None else DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)
    test_loader = None if test_set is None else DataLoader(test_set, shuffle=False, drop_last=False, **loader_args)

    if split_mode not in {'kfold', 'lopo', 'final'}:
        raise ValueError(f"Unknown split_mode: {split_mode}, expected 'kfold', 'lopo' or 'final'.")

    if split_mode == 'kfold':
        split_log = f"Fold:            {fold_idx}/{kfold_k - 1}"
    elif split_mode == 'lopo':
        split_log = (
            f"Held-out patient:  {test_patient}\n"
            f"        Split seed:      {split_seed}\n"
            f"        Val size:        {val_size}"
        )
    else:
        split_log = (
            f"Final training on all labelled data\n"
        )

    logging.info(f'''Starting training (Paired Activity Classifier):
        {split_log}
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Train size       {len(train_set)}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Mixed Precision: {amp}
    ''')

    # Optimiser / Scheduler / Loss
    optimiser = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # reduce LR when val monitor stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='max', factor = 0.5, patience=5) 
    grad_scaler = torch.amp.GradScaler(enabled=amp) # amp scaler

    # weighted cross entropy
    labels = []
    for (_,_,label) in train_set.ids:   # use train fold only
        labels.append(label)            # label is 0/1

    n_1 = sum(labels)
    n_0 = len(labels) - n_1
    n_total = len(labels)

    # inverse-frequency weights    (keeps loss roughly stable)
    w_0 = n_total / (2.0 * max(n_0, 1))
    w_1 = n_total / (2.0 * max(n_1, 1))
    class_weights = torch.tensor([w_0, w_1], dtype=torch.float32, device=device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights) # classification loss

    logging.info(f"Weighted Cross-Entropy enabled | train counts: inactive={n_0}, active={n_1} | "
                 f"weights: inactive={w_0:.3f}, active={w_1:.3f}")

    # per-run, per-fold output directory
    run_dir = Path(run_dir)

    if split_mode == 'kfold':
        fold_dir = run_dir / f"fold_{fold_idx}"
    elif split_mode == 'lopo':
        fold_dir = run_dir / f"test_{test_patient}__splitseed_{split_seed}"
    else:
        fold_dir = run_dir / f"final__splitseed_{split_seed}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_info = {
        'fold_idx': fold_idx,
        'split_seed': split_seed,
        'train_seed': train_seed,
        'kfold_k': kfold_k,
        'sizes': {
            'train': len(train_set),
            'val': 0 if val_set is None else len(val_set),
            'test': 0 if test_set is None else len(test_set)
        }
    }

    if split_mode == 'kfold':
        fold_info.update({
            'kfold_k': kfold_k,
            'split': {'test_size': 0.15}
        })
    elif split_mode == 'lopo':
        fold_info.update({
            'test_patient': test_patient,
            'val_size': val_size,
            'dataset_split_info': base.split_info
        })
    else:
        fold_info.update({
            'split_mode': 'final',
            'val_size': None,
            'dataset_split_info': base.split_info
        })

    with (fold_dir / 'fold_info.json').open('w') as f:
        json.dump(fold_info, f, indent=2)

    metrics_csv = fold_dir / 'metrics.csv'

    # best checkpoint according to chosen val monitor
    best_val = -float('inf')
    best_epoch = -1
    best_path = None
    best_monitor = None

    # Epoch loop
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0    # accumulate loss over epoch
        epoch_acc = 0.0     # accumulate accuracy over epoch
        seen = 0            # samples processed

        with tqdm(total=len(train_set), desc=f"Epoch {epoch}/{epochs}", unit='pair') as pbar:
            for batch in train_loader:
                # fetch paired inputs from dataset
                xm = batch['xm']   # lesion cube (B, 204, 512, 512)
                xc = batch['xc']   # control cube (B, 204, 512, 512)
                y = batch['label']  # activity label (0/1)

                # move batch tensors to device
                # non_blocking can speed host to GPU transfer when pinned memory used
                xm = xm.to(device=device, dtype=torch.float32, non_blocking=True)
                xc = xc.to(device=device, dtype=torch.float32, non_blocking=True)
                y =  y.to(device=device, dtype=torch.long, non_blocking=True)

                mm = batch.get('mask_m').to(device=device, dtype=torch.float32, non_blocking=True)  # (B,1,H,W)
                mc = batch.get('mask_c').to(device=device, dtype=torch.float32, non_blocking=True)

                # forward pass with optional amp
                with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
                    logits = model(xm, xc, mm, mc)  # twin forward: shared encoder on both inputs
                    loss = criterion(logits, y)     # CE loss

                # backward pass + gradient scaling/clipping
                optimiser.zero_grad(set_to_none=True)   # zero grads
                grad_scaler.scale(loss).backward()      # backprop (and scale grads for amp)
                grad_scaler.unscale_(optimiser)         # unscale before clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping) # clip (stability)
                grad_scaler.step(optimiser)             # optimiser step
                grad_scaler.update()                    # update scaler

                # compute batch accuracy (pred argmax vs label)
                preds = logits.detach().argmax(dim=1)
                acc = (preds == y).float().mean().item()

                bs = y.size(0)
                epoch_loss += loss.item() * bs
                epoch_acc += acc * bs
                seen += bs
                
                # tqdm progress bar update
                pbar.update(bs)
                pbar.set_postfix(**{'loss (batch)': loss.item(),  'acc (batch)': acc})

        # end-of-epoch averages
        epoch_loss /= max(seen, 1)
        epoch_acc /= max(seen, 1)
        logging.info(f"Epoch {epoch} done | loss {epoch_loss:.4f} | acc {epoch_acc:.4f}")

        # skip validation metrics steps for final mode
        if split_mode == 'final':
            scheduler.step(epoch_loss)  # using training loss instead of val metrics

            if save_checkpoint:
                ckpt_dir = fold_dir / 'checkpoints'
                ckpt_dir.mkdir(exist_ok=True)

                # per epoch ckpt
                state_dict_path = ckpt_dir / f'checkpoint_epoch{epoch}.pth'
                torch.save(model.state_dict(), str(state_dict_path))
                # final model (not based on metric, just most recent)
                final_path =ckpt_dir / 'final.pth'
                torch.save(model.state_dict(), str(final_path))

            continue

        # final epoch evaluation
        val_metrics, _ = evaluate(model, val_loader, device, amp=amp)

        metrics_row = {
            'epoch': epoch,
            'lr': optimiser.param_groups[0]["lr"],
            'train_loss': epoch_loss,
            'train_acc': epoch_acc,
            'val_accuracy': val_metrics['accuracy'],
            'val_balanced_acc': val_metrics['balanced_acc'],
            'val_auroc': val_metrics['auroc'],
            'val_recall': val_metrics['recall'],
            'val_precision': val_metrics['precision'],
            'val_specificity': val_metrics['specificity'],
            'val_f1': val_metrics['f1'],
            'tp': val_metrics['tp'],
            'tn': val_metrics['tn'],
            'fp': val_metrics['fp'],
            'fn': val_metrics['fn'],
            'n_val': val_metrics['n']
        }
        append_metrics_row(metrics_csv, metrics_row)

        # track best epoch by validation AUROC, fall back to balanced acc if AUROC undef
        val_auroc = val_metrics.get('auroc', None)
        if (val_auroc is None) or (isinstance(val_auroc, float) and np.isnan(val_auroc)):
            current_val = float(val_metrics['balanced_acc'])
            monitor_name = 'val_balanced_acc (fallback)'
        else:
            current_val = float(val_auroc)
            monitor_name = 'val_auroc'

        if current_val >= best_val:
            best_val = current_val
            best_epoch = epoch
            best_monitor = monitor_name

            ckpt_dir = fold_dir / 'checkpoints'
            ckpt_dir.mkdir(exist_ok=True)
            best_path = ckpt_dir / 'best.pth'
            torch.save(model.state_dict(), str(best_path))
            logging.info(f"New best model @ epoch {epoch} | {monitor_name}={best_val:.4f}| saved {best_path}")

        # scheduler steps on same scalar used for checkpoint selection
        scheduler.step(current_val) # update LR scheduler with best monitor

        current_lr = optimiser.param_groups[0]['lr']
        logging.info(f"Learning rate after epoch {epoch}: {current_lr:.6e}")

        if val_metrics.get('auroc', None) is None or np.isnan(val_metrics['auroc']):
            auroc_str = 'nan'
        else:
            auroc_str = f"{val_metrics['auroc']:.4f}"

        logging.info('End-epoch validation: acc %.4f | balanced acc %.4f | AUROC %s | recall %.4f | precision %.4f | specificity %.4f | f1-score %.4f \nTP %d, TN %d, FP %d, FN %d | Total = %d',
                     val_metrics['accuracy'],
                     val_metrics['balanced_acc'],
                     auroc_str,
                     val_metrics['recall'],
                     val_metrics['precision'],
                     val_metrics['specificity'],
                     val_metrics['f1'],
                     val_metrics['tp'], val_metrics['tn'], val_metrics['fp'], val_metrics['fn'], 
                     val_metrics['n'])
        
        # save checkpoints
        if save_checkpoint:
            ckpt_dir = fold_dir / 'checkpoints'
            ckpt_dir.mkdir(exist_ok=True)

            state_dict_path = ckpt_dir / f"checkpoint_epoch{epoch}.pth"
            torch.save(model.state_dict(), str(state_dict_path))
            logging.info(f"Checkpoint {epoch} saved to {state_dict_path}")

    if split_mode == 'final':
        logging.info('Final train/val mode: skipping validation and test evaluation')
        test_metrics = None

    # test once per fold on best val ckpt
    elif best_path is None:
        logging.warning('No best checkpoint saved, skipping test evaluation')
        test_metrics = None
    else:
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()
        test_metrics, _ = evaluate(model, test_loader, device, amp=amp)

        logging.info(
            "Fold %d test; acc %.4f | balanced acc %.4f | AUROC %.4f | recall %.4f | precision %.4f | specificity %.4f | f1 %.4f",
            fold_idx,
            # return nan if key doesn't exist
            test_metrics.get('accuracy', float('nan')),
            test_metrics.get('balanced_acc', float('nan')),
            test_metrics.get('auroc', float('nan')),
            test_metrics.get('recall', float('nan')),
            test_metrics.get('precision', float('nan')),
            test_metrics.get('specificity', float('nan')),
            test_metrics.get('f1', float('nan'))
        )

        # save test metrics to fold dir
        with (fold_dir / 'test_metrics.json').open('w') as f:
            json.dump(
                {
                    'fold_idx' :fold_idx,
                    'best_epoch': best_epoch,
                    'best_val_monitor': best_monitor,
                    'best_val_score': float(best_val),
                    'test_metrics': test_metrics
                },
                f, indent=2
            )

    return {
        'fold_idx': fold_idx,
        'split_seed': split_seed,
        'split_mode': split_mode,
        'test_patient': test_patient,
        'best_epoch': None if split_mode == 'final' else best_epoch,
        'best_val_monitor': None if split_mode == 'final' else best_monitor,
        'best_val_score': None if split_mode == 'final' else best_val,
        'test_metrics': test_metrics
    }


def get_args():
    """CLI args"""
    parser = argparse.ArgumentParser(description='Train Paired Activity Classifer to classify lesion activity from lesion-control HSI pairs')
    parser.add_argument('--epochs', '-e', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', type=int, default=1, help='Batch size')

    parser.add_argument('--learning-rate', '-l', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='AdamW weight decay')
    parser.add_argument('--grad-clip', type=float, default=1.0, help='gradient clipping max norm')

    parser.add_argument('--split-mode', choices=['kfold', 'lopo', 'final'], default='kfold', help='Data splitting mode')
    parser.add_argument('--test-patient', nargs='*', default=None, help='Held-out patient IDs for lopo mode, e.g. gp003 gp008 gp019 gp021')
    parser.add_argument('--val-size', type=float, default=0.15, help='Validation fraction from remaining non-test pool in lopo mode')
    parser.add_argument('--n-splits-per-patient', type=int, default=5, help='Number of repeated validation splits per held-out patient in lopo mode')

    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')

    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')
    parser.add_argument('--in-channels', type=int, default=204, help='Input channels (bands)')

    parser.add_argument('--dir-export', type=str, help='Folder with *_cube.dat + CSV')
    parser.add_argument('--csv-name', type=str, help='CSV filename')
    parser.add_argument('--out-root', type=str, default='outputs/runs', help='Root directory for run outputs')

    parser.add_argument('--band-mode', choices=['full', 'lower_half', 'upper_half', '400_500', '500_570', '570_700', '700_800', '800_900', '900_1004'], default='full', help='Which spectral subset to use')

    parser.add_argument('--kfold-k', type=int, default=5, help='Number of folds')
    parser.add_argument('--split-seed', type=int, default=2025, help='Seed for deterministic fold split')
    parser.add_argument('--train-seed', type=int, default=1, help='Seed for training randomness')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    band_indices = get_band_indices(args.band_mode)

    # cpu vs gpu selection
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device {device}")

    run_id = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir = Path(args.out_root) / f"{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # save run config for reproducability
    run_info = {
        'run_id': run_id,
        'time_stamp': run_id,
        'device': str(device),
        'band_mode': args.band_mode,
        'band_range': [band_indices[0], band_indices[-1]],
        'selected_in_channels': len(band_indices),
        'optimiser': 'AdamW',
        'monitor': None if args.split_mode == 'final' else 'val_auroc (fallback:val_balanced_acc)',
        'mode': 'max',
        'split_mode': args.split_mode,
        'test_patient': args.test_patient,
        'val_size': args.val_size,
        'n_splits_per_patient': args.n_splits_per_patient,
        'args': vars(args)
    }
    with (run_dir / 'run_info.json').open('w') as f:
        json.dump(run_info, f, indent=2)

    fold_results = []

    if args.split_mode == 'kfold':
        for fold_idx in range(args.kfold_k):
            logging.info(f"---------- Starting fold {fold_idx}/{args.kfold_k - 1} ----------")

            selected_in_channels = len(band_indices)
            set_train_seed(args.train_seed)
            model = PAClassifier(n_channels=selected_in_channels, n_classes=args.classes, base=32)
            model.n_channels = selected_in_channels
            model.n_classes = args.classes

            model = model.to(device)
            if device.type == 'cuda':
                model = model.to(memory_format=torch.channels_last)

            logging.info(f"Fold output dir: {run_dir / f"fold_{fold_idx}"}")

            result = train_model(
                model=model,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                gradient_clipping=args.grad_clip,
                amp=args.amp,
                export_root=args.dir_export,
                csv_name=args.csv_name,
                run_dir=str(run_dir),
                kfold_k=args.kfold_k,
                fold_idx=fold_idx,
                split_seed=args.split_seed,
                train_seed=args.train_seed,
                band_mode=args.band_mode,
                split_mode='kfold'
            )

            fold_results.append(result)


    elif args.split_mode == 'lopo':
        if not args.test_patient:
            raise ValueError('LOPO mode, provide --test-patient')

        for test_patient in args.test_patient:
            for rep_idx in range(args.n_splits_per_patient):
                current_split_seed = args.split_seed + rep_idx

                logging.info(
                    f"---------- Starting held-out test patient {test_patient} | split {rep_idx + 1}/{args.n_splits_per_patient} | split_seed={current_split_seed} ----------"
                )

                selected_in_channels = len(band_indices)
                set_train_seed(args.train_seed)
                model = PAClassifier(n_channels=selected_in_channels, n_classes=args.classes, base=32)
                model.n_channels = selected_in_channels
                model.n_classes = args.classes

                model = model.to(device)
                if device.type == 'cuda':
                    model = model.to(memory_format=torch.channels_last)

                logging.info(f"Run output dir: {run_dir / f"test_{test_patient}__splitseed_{current_split_seed}"}")

                result = train_model(
                    model=model,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay,
                    gradient_clipping=args.grad_clip,
                    amp=args.amp,
                    export_root=args.dir_export,
                    csv_name=args.csv_name,
                    run_dir=str(run_dir),
                    kfold_k=args.kfold_k,
                    fold_idx=0,
                    split_seed=current_split_seed,
                    train_seed=args.train_seed,
                    band_mode=args.band_mode,
                    split_mode='lopo',
                    test_patient=test_patient,
                    val_size=args.val_size
                )

                result['rep_idx'] = rep_idx

                fold_results.append(result)

    else:
        logging.info('--------------- Starting final train/val run ---------------')

        selected_in_channels= len(band_indices)
        set_train_seed(args.train_seed)
        model = PAClassifier(n_channels=selected_in_channels, n_classes=args.classes, base=32)
        model.n_channels = selected_in_channels
        model.n_classes = args.classes

        model = model.to(device)
        if device.type == 'cuda':
            model = model.to(memory_format=torch.channels_last)

        logging.info(f"Run output dir: {run_dir / 'final'}")

        result = train_model(
            model=model,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            gradient_clipping=args.grad_clip,
            amp=args.amp,
            export_root=args.dir_export,
            csv_name=args.csv_name,
            run_dir=str(run_dir),
            kfold_k=args.kfold_k,
            fold_idx=0,
            split_seed=args.split_seed,
            train_seed=args.train_seed,
            band_mode=args.band_mode,
            split_mode='final',
            val_size=args.val_size
        )

        fold_results.append(result)

    # compute mean, std over folds for test metrics
    def mean_std(vals):
        """Return mean/std"""
        final_vals = []
        for v in vals:
            if v is None:
                continue
            if np.isnan(v):
                continue
            final_vals.append(v)

        if len(final_vals) < 2:
            return None, None
        
        return float(np.mean(final_vals)), float(np.std(final_vals, ddof=1))
    
    metrics = ['accuracy', 'balanced_acc', 'auroc', 'recall', 'precision', 'specificity', 'f1']

    summary = {'n_folds': len(fold_results), 'metrics': {}}
    for m in metrics:
        vals = []
        for r in fold_results:
            test_metrics = (r.get('test_metrics') or {})
            vals.append(test_metrics.get(m, float('nan')))
        mean, std = mean_std(vals)
        summary['metrics'][m] = {'mean':mean, 'std':std}

    with (run_dir / 'test_summary.json').open('w') as f:
        json.dump(summary, f, indent=2)

    logging.info('Saved test summary to %s', run_dir/ 'test_summary.json')