"""Self-conditioned modulation (SCM), Eq. (13)."""

import torch
from torch import nn
from torch.nn import functional as F


class SelfConditionedModulation(nn.Module):
    """Predicts channel-wise mean/scale corrections from the attended latent.

    The attended tensor ``content`` (c in the paper) supplies the base statistics and
    the corrections; the original latent ``original`` (z) is normalized and re-scaled:

        z_hat = (z - mu_z) / sigma_z * (sigma_c + softplus(d_sigma)) + (mu_c + d_mu)
    """

    def __init__(self, in_channels, hidden_channels=None):
        super().__init__()
        hidden_channels = hidden_channels or in_channels // 2

        self.content_encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(hidden_channels, affine=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
        )
        self.mean_head = nn.Sequential(
            nn.Linear(hidden_channels, in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, in_channels),
        )
        self.var_head = nn.Sequential(
            nn.Linear(hidden_channels, in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, in_channels),
        )

    def forward(self, content, original):
        b, c = content.shape[:2]

        base_mean = content.mean(dim=[2, 3], keepdim=True)
        base_std = content.std(dim=[2, 3], keepdim=True) + 1e-6
        original_mean = original.mean(dim=[2, 3], keepdim=True)
        original_std = original.std(dim=[2, 3], keepdim=True) + 1e-6

        proj = self.projector(self.content_encoder(content).view(b, -1))
        d_mean = self.mean_head(proj).view(b, c, 1, 1)
        d_var = self.var_head(proj).view(b, c, 1, 1)

        modulated_mean = base_mean + d_mean
        modulated_std = base_std + F.softplus(d_var)

        normed = (original - original_mean) / original_std
        return normed * modulated_std + modulated_mean
