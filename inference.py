#!/usr/bin/env python3
"""Dehaze one image or a folder of images with a trained SLIDE checkpoint.

    python inference.py --config configs/nhhaze.yaml --checkpoint weights/slide_nhhaze.pth.tar \
        --input examples/hazy.png --output results/
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from slide import SLIDE
from slide.utils import load_config, load_weights, resolve_device

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path, help='Image file or folder.')
    parser.add_argument('--output', required=True, type=Path, help='Output folder (or file, for a single input image).')
    parser.add_argument('--keep-size', action='store_true', help='Resize outputs back to the input resolution.')
    parser.add_argument('--device', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = resolve_device(args.device)
    model = load_weights(SLIDE.from_config(cfg), args.checkpoint, device='cpu').to(device).eval()

    if args.input.is_file():
        inputs, root = [args.input], args.input.parent
    else:
        root = args.input
        inputs = sorted(p for p in args.input.rglob('*') if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not inputs:
        raise FileNotFoundError(f'No images found at {args.input}')

    model_size = (cfg['img_w'], cfg['img_h'])
    to_tensor = transforms.ToTensor()
    with torch.inference_mode():
        for path in tqdm(inputs, desc='Dehazing'):
            original = Image.open(path).convert('RGB')
            x = to_tensor(original.resize(model_size, Image.BICUBIC)).unsqueeze(0).to(device)
            restored = torch.clamp(model(x), 0, 1).cpu()
            if args.keep_size:
                restored = torch.nn.functional.interpolate(
                    restored, size=(original.height, original.width), mode='bilinear', align_corners=False
                )
            if args.input.is_file() and args.output.suffix:
                out_path = args.output
            else:
                out_path = args.output / path.relative_to(root)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(restored[0], out_path)

    print(f'Saved {len(inputs)} image(s) to {args.output}')


if __name__ == '__main__':
    main()
