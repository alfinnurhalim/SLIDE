import random

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device=None):
    if device:
        return torch.device(device)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def remove_prefix(state_dict, prefix):
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}


def load_weights(model, checkpoint_path, device='cpu'):
    """Load a SLIDE checkpoint (full training checkpoint or stripped weights)."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(remove_prefix(state_dict, 'module.'), strict=True)
    return model


class IterLRScheduler:
    """Multiplies the learning rate by ``lr_mults`` when the iteration count hits a milestone.

    Milestones are counted in optimizer steps (batches), not epochs.
    """

    def __init__(self, optimizer, milestones, lr_mults, last_iter=0):
        self.optimizer = optimizer
        self.milestones = list(milestones)
        self.lr_mults = lr_mults
        self.last_iter = last_iter

    def step(self):
        self.last_iter += 1
        if self.last_iter in self.milestones:
            for group in self.optimizer.param_groups:
                group['lr'] = group['lr'] * self.lr_mults

    def state_dict(self):
        return {'last_iter': self.last_iter}

    def load_state_dict(self, state):
        self.last_iter = state['last_iter']
