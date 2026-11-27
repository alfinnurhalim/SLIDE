#!/usr/bin/env python3
"""Drop optimizer state from a training checkpoint (about 3x smaller).

    python tools/strip_checkpoint.py output/nhhaze/checkpoints/best_test_psnr.pth.tar weights/slide_nhhaze.pth.tar
"""

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('src')
    parser.add_argument('dst')
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location='cpu')
    stripped = {'state_dict': ckpt['state_dict']}
    for key in ('epoch', 'metrics'):
        if key in ckpt:
            stripped[key] = ckpt[key]
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(stripped, args.dst)
    print(f'{args.src} ({Path(args.src).stat().st_size / 1e6:.1f} MB) -> '
          f'{args.dst} ({Path(args.dst).stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
