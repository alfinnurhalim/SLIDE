"""SLIDE: Glow backbone with CBAM-guided self-conditioned modulation and soft gating."""

import torch
from torch import nn

from .layers import ActNorm, ChannelAttention, InvConv2dLU, SpatialAttention, ZeroConv2d
from .modulation import SelfConditionedModulation


class AdditiveCoupling(nn.Module):
    """Additive coupling: one half is shifted by a translation predicted from the other.

    The Jacobian determinant is 1, so the layer adds nothing to the log-determinant.
    """

    def __init__(self, in_channel, filter_size=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channel // 2, filter_size, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(filter_size, filter_size, 1),
            nn.ReLU(inplace=True),
            ZeroConv2d(filter_size, in_channel // 2),
        )
        self.net[0].weight.data.normal_(0, 0.05)
        self.net[0].bias.data.zero_()
        self.net[2].weight.data.normal_(0, 0.05)
        self.net[2].bias.data.zero_()

    def forward(self, x):
        in_a, in_b = x.chunk(2, 1)
        return torch.cat([in_a, in_b - self.net(in_a)], 1)

    def reverse(self, y):
        out_a, out_b = y.chunk(2, 1)
        return torch.cat([out_a, out_b + self.net(out_a)], 1)


class Flow(nn.Module):
    """One Glow step: ActNorm -> invertible 1x1 conv -> additive coupling."""

    def __init__(self, in_channel):
        super().__init__()
        self.actnorm = ActNorm(in_channel)
        self.invconv = InvConv2dLU(in_channel)
        self.coupling = AdditiveCoupling(in_channel)

    def forward(self, x):
        return self.coupling(self.invconv(self.actnorm(x)))

    def reverse(self, y):
        return self.actnorm.reverse(self.invconv.reverse(self.coupling.reverse(y)))


class Block(nn.Module):
    """Squeeze + n_flow flow steps. The reverse pass applies the selective latent edit."""

    def __init__(self, in_channel, n_flow, squeeze=4):
        super().__init__()
        squeeze_dim = in_channel * squeeze
        self.flows = nn.ModuleList()
        self.modulate = SelfConditionedModulation(squeeze_dim)
        self.spatial_attn = SpatialAttention()
        self.channel_attn = ChannelAttention(squeeze_dim, reduction=squeeze)
        self.last_attention = None
        for _ in range(n_flow):
            self.flows.append(Flow(squeeze_dim))

    def forward(self, x):
        b, c, h, w = x.shape
        out = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        out = out.contiguous().view(b, c * 4, h // 2, w // 2)
        for flow in self.flows:
            out = flow(out)
        return out

    def reverse(self, z, use_attention=True):
        if use_attention:
            attended = z * self.channel_attn(z)          # Eq. (10)
            gate = self.spatial_attn(attended)           # Eq. (11), m = M_s(z')
            attended = attended * gate                   # Eq. (12)
            self.last_attention = gate.detach()
        else:
            # Ablation without attention: a zero gate leaves the latent unedited.
            attended = z
            gate = torch.zeros_like(z[:, :1])

        modulated = self.modulate(attended, z)           # Eq. (13)
        x = z * (1 - gate) + modulated * gate            # Eq. (14)

        for flow in reversed(self.flows):
            x = flow.reverse(x)

        b, c, h, w = x.shape
        x = x.view(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).contiguous()
        return x.view(b, c // 4, h * 2, w * 2)


class Glow(nn.Module):
    def __init__(self, in_channel=3, n_flow=8, n_block=3, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.blocks = nn.ModuleList()
        n_channel = in_channel
        for _ in range(n_block):
            self.blocks.append(Block(n_channel, n_flow))
            n_channel *= 4

    def encode(self, x):
        for block in self.blocks:
            x = block(x)
        return x

    def decode(self, z):
        for block in self.blocks[::-1]:
            z = block.reverse(z, use_attention=self.use_attention)
        return z


class SLIDE(nn.Module):
    """Hazy image -> invertible encoding -> selective latent edit -> restored image."""

    def __init__(self, n_flow=8, n_block=3, use_attention=True):
        super().__init__()
        self.glow = Glow(in_channel=3, n_flow=n_flow, n_block=n_block, use_attention=use_attention)

    @classmethod
    def from_config(cls, cfg):
        return cls(
            n_flow=cfg['n_flow'],
            n_block=cfg['n_block'],
            use_attention=cfg.get('attention') is not None,
        )

    def forward(self, x):
        return self.glow.decode(self.glow.encode(x))
