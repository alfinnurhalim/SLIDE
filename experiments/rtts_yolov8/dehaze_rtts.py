#!/usr/bin/env python3
"""Dehaze RTTS images with a SLIDE checkpoint (outputs resized back to the original size)."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slide import SLIDE  # noqa: E402
from slide.utils import load_config, load_weights, resolve_device  # noqa: E402

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def read_image_set(rtts_root, split, limit=None):
    path = Path(rtts_root) / 'ImageSets' / 'Main' / f'{split}.txt'
    stems = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return stems[:limit] if limit else stems


def resolve_image(images_dir, stem):
    for ext in IMG_EXTS:
        path = Path(images_dir) / f'{stem}{ext}'
        if path.exists():
            return path
    raise FileNotFoundError(f'No image for {stem} in {images_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--rtts-root', default='./data/RTTS')
    parser.add_argument('--split', default='test')
    parser.add_argument('--output-root', default='./output/rtts_dehazed')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--device', default=None)
    parser.add_argument('--force', action='store_true', help='Overwrite existing dehazed images.')
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(args.device)
    model = load_weights(SLIDE.from_config(cfg), args.checkpoint, device='cpu').to(device).eval()
    model_size = (cfg['img_w'], cfg['img_h'])
    to_tensor = transforms.ToTensor()

    images_dir = Path(args.rtts_root) / 'JPEGImages'
    out_dir = Path(args.output_root) / 'JPEGImages'
    out_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for stem in read_image_set(args.rtts_root, args.split, args.limit):
        path = resolve_image(images_dir, stem)
        out_path = out_dir / path.name
        if args.force or not out_path.exists():
            pending.append((path, out_path))

    with torch.no_grad():
        for start in tqdm(range(0, len(pending), args.batch_size), desc=f'Dehazing RTTS {args.split}'):
            batch = pending[start:start + args.batch_size]
            originals = [Image.open(p).convert('RGB') for p, _ in batch]
            x = torch.stack([to_tensor(img.resize(model_size, Image.BICUBIC)) for img in originals]).to(device)
            outputs = torch.clamp(model(x), 0, 1).cpu()
            for output, original, (_, out_path) in zip(outputs, originals, batch):
                output = torch.nn.functional.interpolate(
                    output.unsqueeze(0), size=(original.height, original.width), mode='bilinear', align_corners=False
                )
                save_image(output[0], out_path)

    print(f'Saved {len(pending)} dehazed images to {out_dir}')


if __name__ == '__main__':
    main()
