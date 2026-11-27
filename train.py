#!/usr/bin/env python3
"""Train SLIDE on a paired hazy/clear dataset.

    python train.py --config configs/nhhaze.yaml --data-root data/NH-HAZE
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from slide import SLIDE
from slide.data import ImagePairDataset, has_split
from slide.losses import VGGContentLoss
from slide.utils import IterLRScheduler, load_config, remove_prefix, resolve_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', required=True, help='Folder with trainA/trainB, testA/testB and optional valA/valB.')
    parser.add_argument('--job-name', default=None, help='Run name (default: config file name).')
    parser.add_argument('--resume', default=None, help='Training checkpoint to resume from (weights, optimizer, epoch).')
    parser.add_argument('--init', default=None, help='Checkpoint to initialize weights from, e.g. for fine-tuning.')
    parser.add_argument('--device', default=None)
    return parser.parse_args()


def append_csv(path, row):
    exists = path.exists()
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def evaluate_during_training(model, loader, device):
    """Monitoring metric used for checkpoint selection during training.

    Kept identical to the original training loop: PSNR/SSIM are averaged over (at most
    the first five) images of each batch, then over batches. Use tools/evaluate.py for
    the per-image numbers reported in the paper.
    """
    batch_psnr, batch_ssim = [], []
    for hazy, clear in loader:
        output = torch.clamp(model(hazy.to(device)), 0, 1)
        psnrs, ssims = [], []
        for i in range(min(output.size(0), 5)):
            out_img = output[i].cpu().permute(1, 2, 0).numpy().astype(np.float32)
            gt_img = clear[i].permute(1, 2, 0).numpy().astype(np.float32)
            psnrs.append(compare_psnr(gt_img, out_img, data_range=1.0))
            ssims.append(compare_ssim(gt_img, out_img, data_range=1.0, channel_axis=-1))
        batch_psnr.append(np.mean(psnrs))
        batch_ssim.append(np.mean(ssims))
    return float(np.mean(batch_psnr)), float(np.mean(batch_ssim))


def save_checkpoint(path, model, optimizer, scheduler, epoch, metrics):
    torch.save({
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'metrics': metrics,
    }, path)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    job_name = args.job_name or Path(args.config).stem
    set_seed(cfg.get('seed', 0))
    device = resolve_device(args.device)

    out_dir = Path(cfg.get('output', './output')) / job_name
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / 'config.yaml')

    img_size = (cfg['img_w'], cfg['img_h'])
    batch_size = cfg['batch_size']
    train_set = ImagePairDataset(args.data_root, 'train', img_size, augment=cfg.get('aug', False))
    test_set = ImagePairDataset(args.data_root, 'test', img_size)
    val_set = ImagePairDataset(args.data_root, 'val', img_size) if has_split(args.data_root, 'val') else None

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=2) if val_set else None
    print(f'train: {len(train_set)}  val: {len(val_set) if val_set else 0}  test: {len(test_set)}')

    model = SLIDE.from_config(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])

    # Learning-rate milestones are counted in iterations. `lr_step_epochs` is a
    # convenience that converts epochs to iterations for the current dataset.
    milestones = cfg.get('lr_steps') or [e * len(train_loader) for e in cfg.get('lr_step_epochs', [])]
    scheduler = IterLRScheduler(optimizer, milestones, cfg.get('lr_mults', 0.5))
    criterion = VGGContentLoss(cfg['vgg']).to(device)
    content_weight = cfg.get('content_weight', 1.0)
    pixel_weight = cfg.get('p_weight', 1.0)

    start_epoch = 0
    if args.init:
        ckpt = torch.load(args.init, map_location='cpu')
        model.load_state_dict(remove_prefix(ckpt.get('state_dict', ckpt), 'module.'))
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(remove_prefix(ckpt['state_dict'], 'module.'))
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt.get('epoch', -1) + 1

    val_freq = cfg.get('val_freq', 10)
    test_freq = cfg.get('test_freq', 10)
    best = {}

    for epoch in range(start_epoch, cfg['total_epoch']):
        model.train()
        losses = []
        bar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for hazy, clear in bar:
            hazy, clear = hazy.to(device), clear.to(device)
            output = torch.clamp(model(hazy), 0, 1)

            loss_content = criterion(output, clear) * content_weight
            loss_pixel = F.l1_loss(output, clear) * pixel_weight
            loss = loss_content + loss_pixel

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.append([loss.item(), loss_content.item(), loss_pixel.item()])
            bar.set_postfix(loss=f'{loss.item():.4f}')

        mean_losses = np.mean(losses, axis=0)
        append_csv(out_dir / 'training_metrics.csv', {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'loss_total': mean_losses[0],
            'loss_content': mean_losses[1],
            'loss_pixel': mean_losses[2],
        })

        for split, loader, freq in (('val', val_loader, val_freq), ('test', test_loader, test_freq)):
            if loader is None or freq <= 0 or epoch % freq != 0:
                continue
            model.eval()
            psnr, ssim = evaluate_during_training(model, loader, device)
            print(f'[{split}] epoch {epoch}: PSNR {psnr:.4f}  SSIM {ssim:.4f}')
            row = {'epoch': epoch, 'psnr': psnr, 'ssim': ssim}
            append_csv(out_dir / f'{split}_metrics.csv', row)
            save_checkpoint(ckpt_dir / f'epoch_{epoch:03d}_{split}.pth.tar', model, optimizer, scheduler, epoch, row)
            for metric in ('psnr', 'ssim'):
                key = f'best_{split}_{metric}'
                if key not in best or row[metric] > best[key][metric]:
                    best[key] = row
                    save_checkpoint(ckpt_dir / f'{key}.pth.tar', model, optimizer, scheduler, epoch, row)
            with open(out_dir / 'best_metrics.json', 'w') as f:
                json.dump(best, f, indent=2)

        save_checkpoint(ckpt_dir / 'last.pth.tar', model, optimizer, scheduler, epoch, {})


if __name__ == '__main__':
    main()
