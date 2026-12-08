import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.noise import sample_noise
from datasets.train_dataset import TrainDataset
from engine.evaluator import evaluate
from engine.inference import SCALE
from models import UNetSeeInDark
from utils.runtime import (load_model, relative_path, restore_rng, rng_state,
                           save_checkpoint, save_json, seed_all, seed_worker, unwrap)


def learning_rate(epoch, config):
    period = int(config['epochs'])
    peak = int(config['lr_peak_epoch'])
    cycle, step = divmod(int(epoch), period)
    if step <= peak and cycle > 0:
        multiplier = step / max(peak, 1)
    else:
        multiplier = .8 * (.5 * math.cos((step - peak) / max(period - peak, 1) * math.pi) + .5) + .2
    return config['learning_rate'] * multiplier / 2 ** cycle


def prepare_batch(batch, config, device):
    clean = batch['clean'].flatten(0, 1).to(device, dtype=torch.float32)
    noisy = batch['noisy'].flatten(0, 1).to(device, dtype=torch.float32)
    iso = batch['iso'].flatten().to(device)
    ratio = batch['ratio'].flatten().to(device)
    saturation = config['raw']['white_level'] - config['raw']['black_level']
    residual = sample_noise(clean, iso, ratio, config['noise'], saturation)
    return (noisy + residual).clamp(-100, 1) / SCALE, clean.clamp(0, 1) / SCALE


def train(config, device='cuda', resume=None):
    cfg = config['training']
    seed_all(int(cfg['seed']))
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available; use --device cpu for smoke tests')
    model = UNetSeeInDark(config['model']['features']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    generator = torch.Generator().manual_seed(int(cfg['seed']))
    first_epoch, best = 1, -float('inf')
    checkpoint = None
    if resume:
        checkpoint = load_model(model, relative_path(resume))
        if checkpoint.get('config') != config:
            raise ValueError('Resume configuration differs from the saved experiment')
        optimizer.load_state_dict(checkpoint['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        first_epoch, best = int(checkpoint['epoch']) + 1, float(checkpoint['best_psnr'])
    if str(device).startswith('cuda') and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    dataset = TrainDataset(config)
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        num_workers=cfg['workers'], worker_init_fn=seed_worker,
                        generator=generator, pin_memory=False)
    if checkpoint:
        restore_rng(checkpoint['rng'], generator)
    output = relative_path(config['paths']['output'])
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / 'last_checkpoint.pth').exists():
        raise FileExistsError('Existing training run; use --resume or a different relative output path')
    save_json(output / 'run_config.json', config)
    save_json(output / 'dark_frame_manifest.json', {
        str(iso): [str(path.relative_to(dataset.dark.root)) for path in paths]
        for iso, paths in dataset.dark.paths.items()})
    for epoch in range(first_epoch, cfg['epochs'] + 1):
        dataset.set_epoch(epoch)
        lr = learning_rate(epoch - 1, cfg)
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        losses, wanted, used, count = [], 0, 0, 0
        start = time.monotonic()
        bar = tqdm(loader, desc=f'Epoch {epoch}')
        for batch in bar:
            value, truth = prepare_batch(batch, config, device)
            optimizer.zero_grad()
            pred = model(value)
            loss = F.l1_loss(pred, truth)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            wanted += int(batch['div_requested'].sum())
            used += int(batch['div_used'].sum())
            count += batch['div_used'].numel()
            bar.set_postfix(loss=f'{np.mean(losses):.6f}', lr=f'{lr:.2e}', div=f'{used/count:.3f}')
        validation = None
        if epoch % cfg['validate_every'] == 0:
            validation = evaluate(unwrap(model), config, device)
            save_json(output / f'eval_e{epoch:04d}.json', validation)
            if validation['selection_psnr'] > best:
                best = validation['selection_psnr']
                save_checkpoint(output / 'best_model.pth', unwrap(model).state_dict())
        record = dict(epoch=epoch, loss=float(np.mean(losses)), lr=lr,
                      div_requested_fraction=wanted/max(count, 1), div_used_fraction=used/max(count, 1),
                      patches=count, seconds=time.monotonic()-start,
                      validation=validation['summary'] if validation else None)
        save_json(output / f'train_e{epoch:04d}.json', record)
        state = dict(model=unwrap(model).state_dict(), optimizer=optimizer.state_dict(),
                     epoch=epoch, best_psnr=best, config=config, rng=rng_state(generator))
        save_checkpoint(output / 'last_checkpoint.pth', state)
        if epoch % cfg['save_every'] == 0:
            save_checkpoint(output / f'model_e{epoch:04d}.pth', unwrap(model).state_dict())
        print(record, flush=True)
