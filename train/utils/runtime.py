import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def relative_path(value, root=ROOT):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a package-relative path: {value}')
    return root / path


def load_config(path='configs/standard.yml'):
    path = relative_path(path)
    with path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    paths = config['paths']
    for key, value in paths.items():
        for item in value if isinstance(value, list) else [value]:
            relative_path(item)
    train = config['training']
    if train['dark_frames_per_iso'] != 20 or train['div_probability'] != .5:
        raise ValueError('This package supports the standard 20-frame, 50%/50% experiment only')
    if train['patch_size'] < 16 or train['patch_size'] % 16:
        raise ValueError('patch_size must be a positive multiple of 16')
    for key in ('epochs', 'batch_size', 'crops_per_image', 'iso_samples_per_interval',
                'save_every', 'validate_every'):
        if int(train[key]) <= 0:
            raise ValueError(f'{key} must be positive')
    if config['evaluation']['fixed_dark_index'] not in range(20):
        raise ValueError('fixed_dark_index must be within the same first 20 dark frames')
    return config


def read_manifest(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    if not rows:
        raise ValueError(f'Empty manifest: {path}')
    for row in rows:
        relative_path(row['long'])
        if 'short' in row:
            relative_path(row['short'])
    return rows


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def rng_state(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), loader=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state, generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    generator.set_state(state['loader'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    torch.save(state, str(temporary))
    os.replace(temporary, path)


def load_model(model, path, device='cpu'):
    # Resume checkpoints contain NumPy/Python RNG states; load only trusted files.
    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(path), map_location=device)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    state = {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}
    unwrap(model).load_state_dict(state, strict=True)
    return checkpoint
