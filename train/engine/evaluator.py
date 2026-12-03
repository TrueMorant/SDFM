import numpy as np
import torch
from tqdm import tqdm

from datasets.dark_frames import DarkFrames
from datasets.raw_io import FrameStore, normalize
from engine.inference import denoise, subtract_reference
from engine.metrics import raw_metrics, selection_score, summarize
from utils.runtime import read_manifest, relative_path


def evaluate(model, config, device, progress=True):
    root = relative_path(config['paths']['data'])
    raw = config['raw']
    store = FrameStore(relative_path(config['paths']['cache']))
    dark = DarkFrames(relative_path(config['paths']['dark']), store,
                      raw['black_level'], raw['white_level'], 20)
    rows = []
    for path in config['paths']['eval_manifests']:
        rows.extend(read_manifest(relative_path(path)))
    ratios = config['evaluation']['ratios']
    rows = [r for r in rows if int(r['ratio']) in ratios.get(r['dataset'], [])]
    if not rows:
        raise ValueError('No evaluation samples match the configured datasets and ratios')
    was_training = model.training
    model.eval()
    results = []
    try:
        for row in tqdm(rows, desc='Evaluate', disable=not progress):
            noisy = normalize(store.read(relative_path(row['short'], root)),
                              raw['black_level'], raw['white_level'])
            truth = normalize(store.read(relative_path(row['long'], root)),
                              raw['black_level'], raw['white_level'], clip=True)
            reference = dark.fixed(row['iso'], config['evaluation']['fixed_dark_index'])
            noisy = torch.from_numpy(np.ascontiguousarray(noisy)).unsqueeze(0).to(device)
            reference = torch.from_numpy(np.ascontiguousarray(reference)).unsqueeze(0).to(device)
            value = subtract_reference(noisy, reference, row['ratio'])
            prediction = denoise(model, value, config['evaluation']['tta'])[0].cpu().numpy()
            score = raw_metrics(prediction, truth)
            results.append(dict(name=row['name'], group=f"{row['dataset']}_{int(row['ratio'])}",
                                iso=int(row['iso']), **score))
    finally:
        model.train(was_training)
    summary = summarize(results)
    return dict(rows=results, summary=summary, selection_psnr=selection_score(summary),
                protocol='same-ISO fixed raw dark; sqrt2; single stage; optional x4 flip TTA')
