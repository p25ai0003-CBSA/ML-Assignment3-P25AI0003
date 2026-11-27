# models.py
# The three kinds of network used in the assignment.
# Run "python models.py" to print every parameter count.

import torch
import torch.nn as nn


class Normalize(nn.Module):
    """(image - mean) / std per colour channel, using training-split statistics.
    Kept inside the model so every model sees inputs in [0,1]."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class MLP(nn.Module):
    """Flattens the image (3*32*32 = 3072 numbers) and uses fully connected layers.
    Default 3072 -> 512 -> 256 -> 10 = 1.71M parameters."""

    def __init__(self, mean, std, hidden=(512, 256), dropout=0.0, batchnorm=True):
        super().__init__()
        self.norm = Normalize(mean, std)
        layers, size = [], 3072
        for h in hidden:
            layers.append(nn.Linear(size, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            size = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(size, 10)

    def forward(self, x):
        x = self.norm(x).flatten(1)
        return self.head(self.body(x))


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1),
                         nn.BatchNorm2d(c_out), nn.ReLU())


class CNN(nn.Module):
    """Small VGG-style CNN, 1.61M parameters (close to the MLP's 1.71M).
    32x32 -> conv64,conv64 -> pool -> 16x16 -> conv128,conv128 -> pool -> 8x8
          -> conv256 -> pool -> 4x4 -> FC 256 -> 10
    Same BatchNorm + ReLU as the MLP. The real difference is that convolutions
    look at small neighbourhoods (locality) and reuse the same filter everywhere
    (weight sharing)."""

    def __init__(self, mean, std):
        super().__init__()
        self.norm = Normalize(mean, std)
        self.conv = nn.Sequential(
            conv_block(3, 64), conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 128), conv_block(128, 128), nn.MaxPool2d(2),
            conv_block(128, 256), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, 256),
                                nn.BatchNorm1d(256), nn.ReLU())
        self.head = nn.Linear(256, 10)

    def features(self, x):
        """The 256 numbers just before the last layer. Used as the fixed representation in Q4."""
        return self.fc(self.conv(self.norm(x)))

    def forward(self, x):
        return self.head(self.features(x))


class AutoEncoder(nn.Module):
    """Convolutional autoencoder. Encoder: 32 -> 16 -> 8 -> 4 (128 channels),
    then a 1x1 conv down to k channels. Bottleneck size = k * 4 * 4.
    ONLY k changes between the three models in Q3a:
        k=2 -> 32 numbers,  k=16 -> 256 numbers,  k=128 -> 2048 numbers."""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.code_size = k * 16
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),     # 16x16
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),    # 8x8
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),  # 4x4
            nn.Conv2d(128, k, 1),                                                        # bottleneck
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(k, 128, 1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),  # output in [0,1]
        )

    def encode(self, x):
        return self.encoder(x).flatten(1)

    def forward(self, x):
        return self.decoder(self.encoder(x))


if __name__ == "__main__":
    def n(m):
        return sum(p.numel() for p in m.parameters())
    m, s = [0.5] * 3, [0.25] * 3
    print("MLP 3072-512-256-10       :", f"{n(MLP(m, s)):,}")
    print("big MLP 3x1024 (Q1b)      :", f"{n(MLP(m, s, hidden=(1024, 1024, 1024), batchnorm=False)):,}")
    print("CNN                       :", f"{n(CNN(m, s)):,}")
    for k in (2, 16, 128):
        print(f"AutoEncoder k={k:<3d} ({k*16:4d}-d):", f"{n(AutoEncoder(k)):,}")
