import math

import torch
import torch.nn.functional as F

SCALE = math.sqrt(2.)


def subtract_reference(noisy, dark, ratio):
    if noisy.shape != dark.shape:
        raise ValueError('Noisy RAW and same-ISO dark frame must have identical packed sizes')
    return ((noisy - dark) * float(ratio)).clamp(-100, 1)


@torch.no_grad()
def denoise(model, value, tta=True):
    if value.ndim != 4 or value.shape[1] != 4:
        raise ValueError('Expected B x 4 x H x W Bayer tensor')
    transforms = ((), (-1,), (-2,), (-2, -1)) if tta else ((),)
    result = torch.zeros_like(value)
    for dims in transforms:
        patch = torch.flip(value, dims) if dims else value
        patch = patch / SCALE
        h, w = patch.shape[-2:]
        dh, dw = (-h) % 16, (-w) % 16
        top, left = dh // 2, dw // 2
        if dh or dw:
            patch = F.pad(patch, (left, dw - left, top, dh - top), mode='reflect')
        pred = model(patch)
        if dh or dw:
            pred = pred[..., top:top + h, left:left + w]
        if dims:
            pred = torch.flip(pred, dims)
        result += pred * (SCALE / len(transforms))
    return result.clamp(0, 1)
