"""VGG-19 content loss (relu1_1 and relu2_1, L1)."""

import os

import torch
from torch import nn
from torch.nn import functional as F

# Google Drive id of the normalized VGG-19 weights (vgg_normalised.pth, from AdaIN).
VGG_DRIVE_ID = '15CeUI3FMgSFGSUPAldAzGAWAhMNL5iIO'


def build_vgg():
    """Normalized VGG-19 encoder layout matching vgg_normalised.pth."""
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(3, 64, (3, 3)), nn.ReLU(),        # relu1_1
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 64, (3, 3)), nn.ReLU(),       # relu1_2
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(64, 128, (3, 3)), nn.ReLU(),      # relu2_1
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 128, (3, 3)), nn.ReLU(),     # relu2_2
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(128, 256, (3, 3)), nn.ReLU(),     # relu3_1
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),     # relu3_2
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),     # relu3_3
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 256, (3, 3)), nn.ReLU(),     # relu3_4
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(256, 512, (3, 3)), nn.ReLU(),     # relu4_1
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu4_2
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu4_3
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu4_4
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu5_1
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu5_2
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu5_3
        nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(512, 512, (3, 3)), nn.ReLU(),     # relu5_4
    )


def ensure_vgg(path):
    """Return the path to vgg_normalised.pth, downloading it with gdown if missing."""
    if not os.path.exists(path):
        try:
            import gdown
        except ImportError as exc:
            raise FileNotFoundError(
                f'{path} not found. Install gdown (pip install gdown) or download vgg_normalised.pth manually.'
            ) from exc
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        gdown.download(id=VGG_DRIVE_ID, output=path, quiet=False)
    return path


class VGGContentLoss(nn.Module):
    """Mean absolute error between VGG-19 relu1_1 and relu2_1 features of output and target."""

    def __init__(self, vgg_path):
        super().__init__()
        vgg = build_vgg()
        vgg.load_state_dict(torch.load(ensure_vgg(vgg_path), map_location='cpu'))
        layers = list(vgg.children())
        self.enc_1 = nn.Sequential(*layers[:4])     # input   -> relu1_1
        self.enc_2 = nn.Sequential(*layers[4:11])   # relu1_1 -> relu2_1
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, output, target):
        loss = 0
        for encoder in (self.enc_1, self.enc_2):
            output = encoder(output)
            target = encoder(target)
            loss = loss + F.l1_loss(output, target)
        return loss
