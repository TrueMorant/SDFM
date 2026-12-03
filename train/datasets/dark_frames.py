from pathlib import Path
import re

import numpy as np

from .raw_io import augment, normalize

RAW_SUFFIXES = {'.arw', '.dng', '.nef', '.cr2', '.raf', '.raw', '.npy'}


class DarkFrames:
    def __init__(self, root, store, black=512, white=16383, count=20):
        self.root, self.store = Path(root), store
        self.black, self.white, self.count = black, white, count
        self.paths = {}
        if not self.root.is_dir():
            raise FileNotFoundError(f'Missing dark-frame directory: {root}')
        for folder in sorted(self.root.iterdir()):
            match = re.fullmatch(r'(?:ISO)?(\d+)', folder.name, re.IGNORECASE)
            if not folder.is_dir() or not match:
                continue
            candidates = sorted(p for p in folder.iterdir() if p.suffix.lower() in RAW_SUFFIXES)
            if len(candidates) < count:
                raise ValueError(f'{folder.name}: need {count} dark frames, found {len(candidates)}')
            iso = int(match.group(1))
            if iso in self.paths:
                raise ValueError(f'Duplicate ISO directory: {iso}')
            self.paths[iso] = candidates[:count]
        self.isos = np.asarray(sorted(self.paths), dtype=np.int32)
        if len(self.isos) < 2:
            raise ValueError('At least two dark-frame ISO directories are required')

    def delta_patch(self, iso, pair, y, x, size, mode, expected_shape=None):
        first, second = pair
        if first == second or min(pair) < 0 or max(pair) >= self.count:
            raise ValueError('Invalid ordered dark-frame pair')
        frames = [self.store.read(self.paths[int(iso)][index]) for index in pair]
        for frame in frames:
            if expected_shape is not None and tuple(frame.shape) != tuple(expected_shape):
                raise ValueError('Dark-frame and clean-frame full Bayer sizes differ')
            if y + size > frame.shape[-2] or x + size > frame.shape[-1]:
                raise ValueError('Dark-frame and clean-frame spatial sizes do not match')
        a, b = (v[:, y:y + size, x:x + size].astype(np.float32) for v in frames)
        return augment((a - b) / float(self.white - self.black), mode)

    def residual_patch(self, spec, y, x, size, mode, expected_shape=None):
        low = self.delta_patch(spec.low_iso, spec.low_pair, y, x, size, mode, expected_shape)
        if spec.low_iso == spec.high_iso:
            return low
        high = self.delta_patch(spec.high_iso, spec.high_pair, y, x, size, mode, expected_shape)
        return (1 - spec.high_weight) * low + spec.high_weight * high

    def fixed(self, iso, index=0):
        iso = int(iso)
        if iso not in self.paths:
            raise KeyError(f'No same-ISO dark reference for ISO{iso}')
        return normalize(self.store.read(self.paths[iso][index]), self.black, self.white)
