#!/usr/bin/env python3
"""Parameters, GMACs, weight size and latency of SLIDE configurations (Tables 9 and 10).

GMACs count multiply-accumulates of one forward pass (encoding + selective decoding)
for a 1 x 3 x 256 x 256 input. Latency is averaged over --runs timed passes after
warm-up. VGG-19 is used only for the training loss and is not counted.

    python tools/profile_model.py --blocks 1 --flows 4      # SLIDE-Lite
    python tools/profile_model.py --blocks 3 --flows 8      # SLIDE
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from slide import SLIDE  # noqa: E402
from slide.layers import InvConv2dLU  # noqa: E402


def count_macs(model, x):
    macs = [0]

    def conv_hook(module, inputs, output):
        kernel = module.kernel_size[0] * module.kernel_size[1] * module.in_channels // module.groups
        macs[0] += output.numel() // output.shape[0] * kernel

    def linear_hook(module, inputs, output):
        macs[0] += module.in_features * module.out_features

    def invconv_hook(module, inputs, output):
        # 1x1 invertible conv runs once when encoding and once (inverted) when decoding.
        macs[0] += 2 * output.numel() // output.shape[0] * inputs[0].shape[1]

    handles = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, InvConv2dLU):
            handles.append(module.register_forward_hook(invconv_hook))
    with torch.no_grad():
        model(x)
    for handle in handles:
        handle.remove()
    return macs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--flows', type=int, default=8)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = SLIDE(n_flow=args.flows, n_block=args.blocks).to(device).eval()
    x = torch.rand(1, 3, args.size, args.size, device=device)

    with torch.no_grad():
        model(x)  # initializes ActNorm

    params = sum(p.numel() for p in model.parameters())
    macs = count_macs(model, x)

    with torch.no_grad():
        for _ in range(args.warmup):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.runs):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) / args.runs * 1000

    print(f'Config        : {args.blocks} block(s), {args.flows} flow(s), {args.size}x{args.size}')
    print(f'Params        : {params / 1e6:.2f} M')
    print(f'Weights (fp32): {params * 4 / 1e6:.1f} MB')
    print(f'GMACs         : {macs / 1e9:.1f}')
    print(f'Latency       : {latency_ms:.2f} ms ({1000 / latency_ms:.1f} img/s) on {device}')


if __name__ == '__main__':
    main()
