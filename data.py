import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

MEAN, STD = 0.5, 0.5  # simple grayscale normalisation to ~[-1, 1]


class Gray3:
    """1-channel tensor -> 3 channels (stock CCT tokenizer expects 3).
    A named class (not a lambda) so DataLoader workers can pickle it on Windows/macOS."""

    def __call__(self, x):
        return x.repeat(3, 1, 1)


def preprocess(img: Image.Image, size: int = 224, clahe: bool = True) -> Image.Image:
    """grayscale -> optional CLAHE -> resize. Returns a PIL 'L' image."""
    g = np.array(img.convert("L"))
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(g)


def train_tf():
    # mild, medically plausible augmentation (no vertical flip, no hue shifts)
    return T.Compose([
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize([MEAN], [STD]),
        Gray3(),
    ])


def eval_tf():
    return T.Compose([
        T.ToTensor(),
        T.Normalize([MEAN], [STD]),
        Gray3(),
    ])


class MRIDataset(Dataset):
    def __init__(self, csv, size=224, train=False, clahe=True):
        self.df = pd.read_csv(csv)
        self.size, self.clahe = size, clahe
        self.tf = train_tf() if train else eval_tf()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = preprocess(Image.open(r.path), self.size, self.clahe)
        return self.tf(img), int(r.label)
