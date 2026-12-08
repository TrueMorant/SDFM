import numpy as np
from torch.utils.data import Dataset

from .dark_frames import DarkFrames
from .dfr_sampling import interval_table, sample_residual
from .raw_io import FrameStore, augment, normalize
from utils.runtime import read_manifest, relative_path


class TrainDataset(Dataset):
    def __init__(self, config):
        self.config = config
        self.rows = read_manifest(relative_path(config['paths']['train_manifest']))
        self.root = relative_path(config['paths']['data'])
        self.store = FrameStore(relative_path(config['paths']['cache']))
        self.black = config['raw']['black_level']
        self.white = config['raw']['white_level']
        self.dark = DarkFrames(relative_path(config['paths']['dark']), self.store,
                               self.black, self.white, config['training']['dark_frames_per_iso'])
        self.epoch = 0
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        cfg = self.config['training']
        self.table = interval_table(self.dark.isos, epoch, cfg['iso_samples_per_interval'], cfg['iso_seed'])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = self.store.read(relative_path(row['long'], self.root))
        cfg = self.config['training']
        size, count = cfg['patch_size'], cfg['crops_per_image']
        h, w = raw.shape[-2:]
        if h < size or w < size:
            raise ValueError('Clean RAW is smaller than the configured Bayer patch')
        start = index * count + max(0, self.epoch - 1) * count
        isos = self.table[(start + np.arange(count)) % len(self.table)]
        ratios = np.unique(np.asarray(row['ratios'], dtype=np.float32))
        ratio = float(np.random.choice(ratios))
        clean, residuals, requested, used = [], [], [], []
        for iso in isos:
            y = int(np.random.randint(h - size + 1))
            x = int(np.random.randint(w - size + 1))
            mode = int(np.random.randint(4))
            patch = normalize(raw[:, y:y + size, x:x + size], self.black, self.white, clip=True)
            clean.append(augment(patch, mode))
            spec = sample_residual(self.dark.isos, float(iso), np.random,
                                   cfg['div_probability'], cfg['dark_frames_per_iso'])
            residuals.append(self.dark.residual_patch(spec, y, x, size, mode, raw.shape))
            requested.append(spec.div_requested)
            used.append(spec.div_used)
        clean = np.stack(clean).astype(np.float32)
        residuals = np.stack(residuals).astype(np.float32)
        return dict(clean=clean, noisy=clean + residuals,
                    iso=isos, ratio=np.full(count, ratio, np.float32),
                    div_requested=np.asarray(requested), div_used=np.asarray(used))
