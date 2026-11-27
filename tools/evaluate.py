#!/usr/bin/env python3
"""Per-image PSNR / SSIM of a checkpoint on the train, val and test splits.

This is the evaluation used for the reported results. Metrics are computed on the
clamped float outputs at the model resolution (256 x 256), against the resized ground
truth, with skimage defaults (7 x 7 SSIM window, RGB channels averaged), and averaged
over images.

    python tools/evaluate.py --config configs/nhhaze.yaml \
        --checkpoint weights/slide_nhhaze.pth.tar --data-root data/NH-HAZE --out results/nhhaze
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slide import SLIDE  # noqa: E402
from slide.data import ImagePairDataset, has_split  # noqa: E402
from slide.utils import load_config, load_weights, resolve_device  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--out', required=True, help='Output folder for metrics (and images with --save-images).')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--save-images', action='store_true', help='Also save input, ground truth and result images.')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default=None)
    return parser.parse_args()


@torch.no_grad()
def evaluate_split(model, data_root, split, img_size, device, out_dir, args):
    dataset = ImagePairDataset(data_root, split, img_size, return_filename=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for hazy, clear, names in tqdm(loader, desc=f'Evaluating {split}'):
        output = torch.clamp(model(hazy.to(device)), 0, 1).cpu()
        for i, name in enumerate(names):
            out_img = output[i].permute(1, 2, 0).numpy().astype(np.float32)
            gt_img = clear[i].permute(1, 2, 0).numpy().astype(np.float32)
            psnr = compare_psnr(gt_img, out_img, data_range=1.0)
            ssim = compare_ssim(gt_img, out_img, data_range=1.0, channel_axis=-1)
            rows.append({'filename': name, 'psnr': float(psnr), 'ssim': float(ssim)})
            if args.save_images:
                stem, ext = Path(name).stem, Path(name).suffix or '.png'
                save_image(hazy[i], split_dir / f'{stem}_input{ext}')
                save_image(clear[i], split_dir / f'{stem}_gt{ext}')
                save_image(output[i], split_dir / f'{stem}_result{ext}')

    with open(split_dir / 'metrics.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'psnr', 'ssim'])
        writer.writeheader()
        writer.writerows(rows)

    return {
        'num_images': len(rows),
        'psnr': float(np.mean([r['psnr'] for r in rows])),
        'ssim': float(np.mean([r['ssim'] for r in rows])),
    }


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(args.device)
    model = load_weights(SLIDE.from_config(cfg), args.checkpoint, device='cpu').to(device).eval()
    img_size = (cfg['img_w'], cfg['img_h'])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {'config': args.config, 'checkpoint': args.checkpoint, 'data_root': args.data_root, 'splits': {}}
    for split in args.splits:
        if not has_split(args.data_root, split):
            print(f'{split}: not present, skipped')
            continue
        report['splits'][split] = evaluate_split(model, args.data_root, split, img_size, device, out_dir, args)

    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(report, f, indent=2)

    lines = ['| Split | Images | PSNR (dB) | SSIM |', '| --- | ---: | ---: | ---: |']
    for split, s in report['splits'].items():
        lines.append(f"| {split} | {s['num_images']} | {s['psnr']:.4f} | {s['ssim']:.4f} |")
    table = '\n'.join(lines)
    (out_dir / 'report.md').write_text(f'# Evaluation\n\n- Checkpoint: `{args.checkpoint}`\n\n{table}\n')
    print(table)


if __name__ == '__main__':
    main()
