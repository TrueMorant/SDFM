from collections import OrderedDict
import hashlib
import os
from pathlib import Path

import numpy as np


def pack_raw(raw):
    raw = np.asarray(raw)
    if raw.ndim == 3 and raw.shape[0] == 4:
        return raw
    if raw.ndim != 2 or raw.shape[0] % 2 or raw.shape[1] % 2:
        raise ValueError(f'Expected even-sized RAW mosaic or four packed channels, got {raw.shape}')
    return np.stack((raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 1::2], raw[1::2, 0::2]))


def decode_dn(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        # NPY inputs contain unnormalized sensor DN, not display RGB or normalized RAW.
        return pack_raw(np.load(path, allow_pickle=False))
    import rawpy
    with rawpy.imread(str(path)) as raw:
        return pack_raw(raw.raw_image_visible.copy())


def normalize(value, black=512, white=16383, clip=False):
    value = (np.asarray(value, np.float32) - float(black)) / float(white - black)
    return value.clip(0, 1) if clip else value


def augment(value, mode):
    if mode % 2:
        value = np.rot90(value, 2, axes=(-2, -1))
    if mode // 2:
        value = value[..., ::-1]
    return np.ascontiguousarray(value)


class FrameStore:
    """Per-process bounded mmap cache of packed sensor DN; no template estimation."""

    def __init__(self, cache_dir=None, max_open=8):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_open = max_open
        self.frames = OrderedDict()

    def read(self, path):
        path = Path(path)
        key = str(path)
        if key not in self.frames:
            if self.cache_dir is None:
                frame = decode_dn(path)
            else:
                stat = path.stat()
                token = f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:packed-rgbg-v1'
                name = hashlib.sha256(token.encode()).hexdigest()[:24] + '.npy'
                cache = self.cache_dir / name
                if not cache.exists():
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp = cache.with_name(cache.name + f'.tmp.{os.getpid()}')
                    with tmp.open('wb') as stream:
                        np.save(stream, decode_dn(path), allow_pickle=False)
                    os.replace(tmp, cache)
                frame = np.load(cache, mmap_mode='r', allow_pickle=False)
            self.frames[key] = frame
            while len(self.frames) > self.max_open:
                self.frames.popitem(last=False)
        self.frames.move_to_end(key)
        return self.frames[key]

    def __getstate__(self):
        return dict(cache_dir=self.cache_dir, max_open=self.max_open, frames=OrderedDict())
