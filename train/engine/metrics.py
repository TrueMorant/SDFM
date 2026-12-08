import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def raw_metrics(pred, truth):
    pred = np.moveaxis(np.clip(pred, 0, 1), 0, -1) * 255
    truth = np.moveaxis(np.clip(truth, 0, 1), 0, -1) * 255
    psnr = peak_signal_noise_ratio(truth, pred, data_range=255)
    try:
        ssim = structural_similarity(truth, pred, data_range=255, channel_axis=-1)
    except TypeError:
        ssim = structural_similarity(truth, pred, data_range=255, multichannel=True)
    return dict(psnr=float(psnr), ssim=float(ssim))


def summarize(rows):
    groups = {}
    for group in sorted({row['group'] for row in rows}):
        subset = [row for row in rows if row['group'] == group]
        groups[group] = dict(n=len(subset), psnr=float(np.mean([r['psnr'] for r in subset])),
                             ssim=float(np.mean([r['ssim'] for r in subset])))
    return groups


def selection_score(summary):
    datasets = {}
    for group, value in summary.items():
        dataset = group.split('_')[0]
        datasets.setdefault(dataset, []).append(value['psnr'])
    return float(np.mean([np.mean(values) for values in datasets.values()]))
