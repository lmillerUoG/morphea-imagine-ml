import argparse
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
import sys

# add project root to sys.path so "src" can be imported when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# twin model + pair dataset
from src.data.imagine_export_pairs import ImagineExportPairs
from src.models.twin_unet.twin_unet_model import TwinUNetClassifier
from scripts.twin_unet_evaluate import evaluate

dir_checkpoint = Path('checkpoints/twin_unet')

def train_model(
        model: nn.Module,
        device: torch.device,
        epochs: int = 5,
        batch_size: int = 1,
        learning_rate: float = 1e-3,
        save_checkpoint: bool = True,
        amp: bool = False,
        weight_decay: float = 1e-4,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
        export_root: str = 'data/export_miller',
        csv_name: str = 'morphea_image_metadata_anon.csv'
):
    """Main training loop"""

    # 1) Build train/val datasets from anonymised export
    train_set = ImagineExportPairs(root=export_root, csv_name=csv_name, subset="train") # returns dict with x_m, x_c, label
    val_set = ImagineExportPairs(root=export_root, csv_name=csv_name, subset='val') # validation split

    # 2) Dataloaders
    loader_args = dict(batch_size=batch_size, num_workers=os.cpu_count(), pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args) # shuffle for training
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)

    # 3) Init Weights + Biases 
    experiment = wandb.init(project='U-Net-Twin', resume='allow', anonymous='must')
    experiment.config.update(dict(
        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
        save_checkpoint=save_checkpoint, amp=amp
    ))

    logging.info(f'''Starting training (Twin U-Net classifier):
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size    {len(train_set)}
        Validation size: {len(val_set)}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Mixed Precision: {amp}
    ''')

    # 4) Optimiser / Scheduler / Loss
    optimiser = optim.RMSprop(model.parameters(), lr=learning_rate,
                              weight_decay=weight_decay, momentum=momentum, foreach=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode='max', patience=5) # maximise accuracy
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp) # amp scaler
    criterion = nn.CrossEntropyLoss() # classification loss
    global_step = 0

    # 5) Epoch loop
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0    # accumulate loss over epoch
        epoch_acc = 0.0     # accumulate accuracy over epoch
        seen = 0            # samples processed

        with tqdm(total=len(train_set), desc=f'Epoch {epoch}/{epochs}', unit='pair') as pbar:
            for batch in train_loader:
                # fetch paired iputs from dataset
                xm = batch['x_m'] # morphea (B, 204, 512, 512)
                xc = batch['x_c'] # control (B, 204, 512, 512)

                # use provided label if present, default class "1" otherwise
                y = batch.get('label', torch.ones(xm.size(0), dtype=torch.long))

                # move tensors to device and set dtype/memory format
                xm = xm.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                xc = xc.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                y =  y.to(device=device, dtype=torch.long)

                # forward pass with optiona amp
                with torch.autocast(device_type=(device.type if device.type != 'mps' else 'cpu'), enabled=amp):
                    logits = model(x_m=xm, x_c=xc)  # twin forward: shared encoder on both inputs
                    loss = criterion(logits, y)     # CE loss

                # backward pass
                optimiser.zero_grad(set_to_none=True)   # zero grads
                grad_scaler.scale(loss).backward()      # scale grads for amp
                grad_scaler.unscale_(optimiser)         # unscale before clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping) # clip (stability)
                grad_scaler.step(optimiser)             # optimiser step
                grad_scaler.update()                    # update scaler

                # compute batch accuracy (pred argmax vs label)
                preds = logits.detach().argmax(dim=1)
                acc = (preds == y).float().mean().item()

                # bookkeeping
                bs = y.size(0)
                epoch_loss += loss.item() * bs
                epoch_acc += acc * bs
                seen += bs

                # wandb logging per step
                global_step += 1
                experiment.log({'train loss': loss.item(),
                                'train acc': acc,
                                'step': global_step,
                                'epoch': epoch})
                
                # tqdm progress bar update
                pbar.update(bs)
                pbar.set_postfix(**{'loss (batch)': loss.item(), 'acc (batch)': acc})

                # mid-epoch evaluation
                division_step = max(len(train_set) // (5 * max(bs, 1)), 0)
                if division_step > 0 and (global_step % division_step == 0):
                    val_acc = evaluate(model, val_loader, device, amp=amp)   # call separate evaluator
                    scheduler.step(val_acc)
                    logging.info(f'Validation accuracy: {val_acc:.4f}')
                    try:
                        experiment.log({'learning rate': optimiser.param_groups[0]['lr'],
                                        'validation acc': val_acc,
                                        'step': global_step, 'epoch': epoch})
                    except:
                        pass

        # end-of-epoch averages
        epoch_loss /= max(seen, 1)
        epoch_acc /= max(seen, 1)
        logging.info(f'Epoch {epoch} done | loss {epoch_loss:.4f} | acc {epoch_acc:.4f}')

        # final epoch evaluation
        val_acc = evaluate(model, val_loader, device, amp=amp)
        scheduler.step(val_acc) # update LR scheduler with validation accuracy
        logging.info(f'End-epoch validation accuracy: {val_acc:.4f}')
        try:
            experiment.log({'epoch loss': epoch_loss, 'epoch acc:': epoch_acc,
                            'validation acc (end)': val_acc, 'epoch': epoch})
        except:
            pass
        
        # save checkpoints
        if save_checkpoint:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            state_dict_path = dir_checkpoint / f'checkpoint_epoch{epoch}.pth'
            torch.save(model.state_dict(), str(state_dict_path))
            logging.info(f'Checkpoint {epoch} saved to {state_dict_path}')

def get_args():
    """CLI args"""
    parser = argparse.ArgumentParser(description='Train Twin U-Net on Morphea-Control pairs')
    parser.add_argument('--epochs', '-e', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--learning-rate', '-l', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='not used by head')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')
    parser.add_argument('--in-channels', type=int, default=204, help='Input channels (bands)')
    parser.add_argument('--dir-export', type=str, default='data/export_miller', help='Folder with *_cube.dat + CSV')
    parser.add_argument('--csv-name', type=str, default='morphea_image_metadat_anon.csv', help='CSV filename')
    parser.add_argument('--dir-checkpoint', type=str, default='checkpoints/twin_unet', help='Checkpoint folder')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()

    # logging = device
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # build model
    model = TwinUNetClassifier(n_channels=args.in_channels, n_classes=args.classes, bilinear=args.bilinear)
    # expose attributes for familiar logging lines
    model.n_channels = args.in_channels
    model.n_classes = args.classes
    model.bilinear = args.bilinear
    model = model.to(memory_format=torch.channels_last).to(device)

    logging.info(f'Network:\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output classes \n'
                 f'\t{"Bilinear" if model.bilinear else "Transposed conv"} upscaling')
    
    # train with OOM fallback
    try:
        train_model(
            model=model,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            amp=args.amp,
            export_root=args.dir_export,
            csv_name=args.csv_name
        )
    except torch.cuda.OutOfMemoryError:
        logging.error('Detected OutOfMemoryError! '
                      'Enabling checkpointing to reduce memory usage, but this slows down training. '
                      'Consider enabling AMP (--amp) for fast and memory efficient training')
        torch.cuda.empty_cache()
        model.use_checkpointing()
        train_model(
            model=model,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            amp=args.amp,
            export_root=args.dir_export,
            csv_name=args.csv_name
        )
