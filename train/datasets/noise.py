"""The existing Poisson/Tukey-Lambda/row training recipe, without extra branches."""

import torch

G_SHAPES = (.11428571, .12857143, .05714286, .04285714, 0., 0.,
            -.04285714, -.05714286, -.08571429, -.08571429, -.08571429,
            -.08571429, -.11428571, -.11428571, -.14285714, -.12857143,
            -.14285714, -.14285714)
G_PROFILE = (.46210495986526035, .5657147358616816, .2633712220097871)
R_PROFILE = (.5275360468633209, -.5917002648887661, .29428813016491145)


def sample_scale(log_k, profile):
    slope, bias, sigma = profile
    return torch.exp(log_k * slope + bias + torch.randn_like(log_k) * sigma)


def tukey_lambda(scale, reference):
    choices = torch.tensor(G_SHAPES, device=reference.device, dtype=reference.dtype)
    indexes = torch.randint(len(choices), (reference.shape[0],), device=reference.device)
    lam = choices[indexes].view(-1, 1, 1, 1)
    uniform = torch.rand_like(reference).clamp_(1e-6, 1 - 1e-6)
    safe_lam = torch.where(lam.abs() < 1e-6, torch.ones_like(lam), lam)
    value = (uniform.pow(safe_lam) - (1 - uniform).pow(safe_lam)) / safe_lam
    logistic = torch.log(uniform) - torch.log1p(-uniform)
    return torch.where(lam.abs() < 1e-6, logistic, value) * scale


@torch.no_grad()
def sample_noise(clean, iso, ratio, config, saturation=15871):
    iso = iso.to(device=clean.device, dtype=clean.dtype).reshape(-1, 1, 1, 1)
    ratio = ratio.to(device=clean.device, dtype=clean.dtype).reshape(-1, 1, 1, 1)
    k = .0009546 * iso - .00193
    jitter = float(config['k_jitter'])
    if jitter:
        k = k * (1 + (torch.rand_like(k) * 2 - 1) * jitter)
    k = k.clamp(min=1e-6)
    rate = clean.clamp(min=0) * float(saturation) / ratio / k
    residual = (torch.poisson(rate) - rate) * k * ratio / float(saturation)
    if config['read_scale']:
        scale = sample_scale(torch.log(k), G_PROFILE) * config['read_scale']
        residual += tukey_lambda(scale, clean) * ratio / float(saturation)
    if config['row_scale']:
        scale = sample_scale(torch.log(k), R_PROFILE) * config['row_scale']
        b, _, h, _ = clean.shape
        even = torch.randn((b, 1, h, 1), device=clean.device, dtype=clean.dtype) * scale
        odd = torch.randn((b, 1, h, 1), device=clean.device, dtype=clean.dtype) * scale
        residual += torch.cat((even, even, odd, odd), dim=1) * ratio / float(saturation)
    return residual
