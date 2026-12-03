"""SID U-Net with parameter names compatible with the original denoiser."""

import torch
from torch import nn


class UNetSeeInDark(nn.Module):
    def __init__(self, features=32):
        super().__init__()
        nf = int(features)
        for level in range(1, 6):
            channels = nf * 2 ** (level - 1)
            incoming = 4 if level == 1 else channels // 2
            setattr(self, f'conv{level}_1', nn.Conv2d(incoming, channels, 3, padding=1))
            setattr(self, f'conv{level}_2', nn.Conv2d(channels, channels, 3, padding=1))
            if level < 5:
                setattr(self, f'pool{level}', nn.MaxPool2d(2))
        for level in range(6, 10):
            channels = nf * 2 ** (9 - level)
            setattr(self, f'upv{level}', nn.ConvTranspose2d(channels * 2, channels, 2, stride=2))
            setattr(self, f'conv{level}_1', nn.Conv2d(channels * 2, channels, 3, padding=1))
            setattr(self, f'conv{level}_2', nn.Conv2d(channels, channels, 3, padding=1))
        self.conv10_1 = nn.Conv2d(nf, 4, 1)
        self.relu = nn.LeakyReLU(.2, inplace=True)

    def forward(self, value):
        skips = []
        for level in range(1, 6):
            value = self.relu(getattr(self, f'conv{level}_1')(value))
            value = self.relu(getattr(self, f'conv{level}_2')(value))
            if level < 5:
                skips.append(value)
                value = getattr(self, f'pool{level}')(value)
        for level, skip in zip(range(6, 10), reversed(skips)):
            value = getattr(self, f'upv{level}')(value)
            value = torch.cat((value, skip), dim=1)
            value = self.relu(getattr(self, f'conv{level}_1')(value))
            value = self.relu(getattr(self, f'conv{level}_2')(value))
        return self.conv10_1(value)
