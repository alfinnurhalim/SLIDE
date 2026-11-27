"""Paired hazy / clear dataset.

Layout::

    <root>/trainA  hazy      <root>/trainB  clear
    <root>/valA    (optional) <root>/valB
    <root>/testA              <root>/testB

Hazy and clear files are paired by sorted filename order.
"""

import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.bmp')


def has_split(root, phase):
    return os.path.isdir(os.path.join(root, f'{phase}A')) and os.path.isdir(os.path.join(root, f'{phase}B'))


class ImagePairDataset(Dataset):
    def __init__(self, root_dir, phase, img_size=(256, 256), augment=False, return_filename=False):
        """img_size is (width, height)."""
        super().__init__()
        self.img_size = img_size
        self.augment = augment
        self.return_filename = return_filename
        self.hazy_dir = os.path.join(root_dir, f'{phase}A')
        self.clear_dir = os.path.join(root_dir, f'{phase}B')
        self.hazy_files = sorted(f for f in os.listdir(self.hazy_dir) if f.lower().endswith(IMAGE_EXTENSIONS))
        self.clear_files = sorted(f for f in os.listdir(self.clear_dir) if f.lower().endswith(IMAGE_EXTENSIONS))
        assert len(self.hazy_files) == len(self.clear_files), 'Mismatch in number of hazy and clear images'
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.hazy_files)

    @staticmethod
    def paired_transform(hazy, clear):
        """Random horizontal flip and random rotation by 0/90/180/270 degrees."""
        if random.random() > 0.5:
            hazy = hazy.transpose(Image.FLIP_LEFT_RIGHT)
            clear = clear.transpose(Image.FLIP_LEFT_RIGHT)
        angle = random.choice([0, 90, 180, 270])
        if angle != 0:
            hazy = hazy.rotate(angle, expand=True)
            clear = clear.rotate(angle, expand=True)
        return hazy, clear

    def __getitem__(self, idx):
        hazy = Image.open(os.path.join(self.hazy_dir, self.hazy_files[idx])).convert('RGB')
        clear = Image.open(os.path.join(self.clear_dir, self.clear_files[idx])).convert('RGB')
        if self.augment:
            hazy, clear = self.paired_transform(hazy, clear)
        hazy = self.to_tensor(hazy.resize(self.img_size, Image.BICUBIC))
        clear = self.to_tensor(clear.resize(self.img_size, Image.BICUBIC))
        if self.return_filename:
            return hazy, clear, self.hazy_files[idx]
        return hazy, clear
