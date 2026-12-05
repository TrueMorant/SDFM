

from collections import OrderedDict
import hashlib
import io
from pathlib import Path
import sys

import cv2
import numpy as np
import rawpy
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from archs import UNetSeeInDark

TTA20 = '045887a36c79d4487de0c61b761acda7ac3f09b6811810c9a1a82d1d5a269d28'


def read_raw(path):
    with rawpy.imread(str(path)) as raw:
        if raw.white_level!=16383 or any(value!=512 for value in raw.black_level_per_channel):
            raise ValueError('Expected SonyA7S2 white=16383 and black=512')
        x = raw.raw_image_visible.astype(np.float32)
        return (np.stack([x[::2,::2],x[::2,1::2],x[1::2,1::2],x[1::2,::2]])-512)/15871


def TTA1(x, size):
    return np.stack([cv2.blur(v, (size, size), borderType=cv2.BORDER_REFLECT_101) for v in x])
def TTA2(iso, ratio):
    u, v = (np.log2(float(iso) / 1600) / 4, np.log2(float(ratio) / 200)); return np.array([1, u, v, u * u, u * v, v * v, u ** 3, u * u * v, u * v * v, v ** 3, u ** 4, u ** 3 * v, u * u * v * v, u * v ** 3, v ** 4], np.float32)
def TTA3(x, raw, iso, ratio):
    TTA22 = x.clip(0, 1); TTA23 = raw - x; TTA24 = np.median(TTA23[:, ::8, ::8], axis=(1, 2)).reshape(4, 1, 1)
    TTA25 = TTA23 - TTA24; TTA26 = np.median(np.abs(TTA25[:, ::8, ::8]), axis=(1, 2)).reshape(4, 1, 1); TTA27 = np.maximum(3 * 1.4826 * TTA26, 0.001)
    TTA25 = np.clip(TTA25, -TTA27, TTA27); TTA28 = TTA1(TTA25, 51); TTA29 = TTA25 - TTA28
    TTA30 = np.median(TTA29, axis=2, keepdims=True); TTA30 -= np.median(TTA30, axis=1, keepdims=True); TTA31 = np.median(TTA29 - TTA30, axis=1, keepdims=True)
    TTA31 -= np.median(TTA31, axis=2, keepdims=True); return dict(x=x, TTA22=TTA22, TTA28=TTA28, TTA30=TTA30, TTA31=TTA31, TTA24=TTA24, TTA32=TTA2(iso, ratio))
def TTA4(TTA21, TTA24, stride=1, extended=False):
    x, TTA22 = (TTA21['x'], TTA21['TTA22']); xi, b = (x[TTA24, ::stride, ::stride], TTA22[TTA24, ::stride, ::stride]); TTA33 = [x[i, ::stride, ::stride] for i in range(4)]
    TTA33 += [np.ones_like(xi), b * b, b * np.log(np.maximum(b, 1e-05)), TTA21['TTA28'][TTA24, ::stride, ::stride], np.broadcast_to(TTA21['TTA30'][TTA24, ::stride], xi.shape), np.broadcast_to(TTA21['TTA31'][TTA24, :, ::stride], xi.shape)]
    for i in range(4):
        TTA33 += [np.full_like(xi, TTA21['TTA24'][i, 0, 0]), b * TTA21['TTA24'][i, 0, 0]]
    for radius in (1, 4):
        smoothed = cv2.blur(x[TTA24], (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT_101); TTA33.append(smoothed[::stride, ::stride] - xi)
    h, w = x.shape[-2:]; yy = np.linspace(-1, 1, h, dtype=np.float32)[::stride, None]; xx = np.linspace(-1, 1, w, dtype=np.float32)[None, ::stride]
    TTA33.extend((np.broadcast_to(v, xi.shape) for v in (xx, yy, xx * yy, xx * xx - 1 / 3, yy * yy - 1 / 3))); TTA33.extend((np.maximum(b - knot, 0) for knot in (0.01, 0.05, 0.2, 0.5))); TTA33.append(b - xi)
    if extended:
        TTA28 = TTA21['TTA28'][TTA24, ::stride, ::stride]; TTA30 = np.broadcast_to(TTA21['TTA30'][TTA24, ::stride], xi.shape); TTA31 = np.broadcast_to(TTA21['TTA31'][TTA24, :, ::stride], xi.shape)
        dark = 1 / (1 + np.maximum(b, 0) / 0.05); TTA33.extend([TTA28 * b, TTA30 * b, TTA31 * b, TTA28 * dark, TTA30 * dark, TTA31 * dark])
        for radius in (1, 4):
            smoothed = cv2.blur(x[TTA24], (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT_101); difference = smoothed[::stride, ::stride] - xi; TTA33.extend([difference * dark, difference * b])
    return TTA33
def TTA5(image, size):
    return cv2.blur(image, (size, size), borderType=cv2.BORDER_REFLECT_101)
def TTA6(source, guidance, size, epsilon):
    mean_g, mean_s = (TTA5(guidance, size), TTA5(source, size)); variance = np.maximum(TTA5(guidance * guidance, size) - mean_g * mean_g, 0); covariance = TTA5(guidance * source, size) - mean_g * mean_s
    a = covariance / (variance + epsilon); b = mean_s - a * mean_g; return TTA5(a, size) * guidance + TTA5(b, size)
def TTA7(TTA21, raw, TTA24, stride=1):
    TTA33 = TTA4(TTA21, TTA24, stride, extended=True); x = TTA21['x'][TTA24]; TTA23 = raw[TTA24] - x - TTA21['TTA24'][TTA24, 0, 0]
    TTA26 = np.median(np.abs(TTA23[::8, ::8])); TTA27 = max(3 * 1.4826 * float(TTA26), 0.001); TTA23 = np.clip(TTA23, -TTA27, TTA27)
    TTA33.extend((TTA5(TTA23, size)[::stride, ::stride] for size in (17, 101, 201)))
    for (size, epsilon) in ((15, 0.0001), (51, 0.0001), (151, 0.001)):
        TTA33.append((TTA6(raw[TTA24], x, size, epsilon) - x)[::stride, ::stride])
    for (size, epsilon) in ((15, 0.001), (51, 0.01)):
        TTA33.append((TTA6(x, raw[TTA24], size, epsilon) - x)[::stride, ::stride])
    return TTA33
def TTA8(x, raw, iso, ratio):
    TTA23 = raw - x; TTA28 = TTA1(TTA23, 17); TTA36 = TTA1(x, 9) - x
    h, w = x.shape[-2:]; TTA37 = np.stack([x.mean(0), np.full((h, w), np.log2(iso / 1600) / 4, np.float32), np.full((h, w), np.log2(ratio / 200), np.float32)]); return np.concatenate([x, TTA28 / 0.02, np.clip(TTA23, -0.1, 0.1) / 0.1, TTA36 / 0.02, TTA37]).astype(np.float32)
def TTA9(TTA21):
    x = TTA21['x']; h, w = x.shape[-2:]; yy, xx = np.meshgrid(np.linspace(4, h - 5, 10).astype(int), np.linspace(4, w - 5, 12).astype(int), indexing='ij')
    samples = np.stack([x[:, yy.ravel() + dy, xx.ravel() + dx] for dy in range(-3, 4) for dx in range(-3, 4)], axis=-1).astype(np.float64); mean, variance = (samples.mean(-1).astype(np.float32), samples.var(-1, ddof=1).astype(np.float32)); base = np.concatenate([TTA21['TTA32'], mean.mean(1), np.sqrt(variance).mean(1), np.median(mean, axis=1), TTA21['TTA24'].reshape(-1)]).astype(np.float32)
    tail = np.concatenate([np.quantile(mean, [0.1, 0.9], axis=-1).reshape(-1), np.quantile(variance, [0.25, 0.5, 0.75], axis=-1).reshape(-1), variance.mean(-1)]); return np.concatenate([base, tail]).astype(np.float32)
def TTA10(reference, ratio):
    TTA25 = reference - np.median(reference[:, ::8, ::8], axis=(1, 2), keepdims=True); TTA28 = TTA1(TTA25, 51); TTA30 = np.median(TTA25 - TTA28, axis=2, keepdims=True)
    TTA31 = np.median(TTA25 - TTA28 - TTA30, axis=1, keepdims=True); TTA30 -= np.median(TTA30, axis=1, keepdims=True); TTA31 -= np.median(TTA31, axis=2, keepdims=True)
    high = TTA25 - TTA28 - TTA30 - TTA31; sigma = np.maximum(1.4826 * np.median(np.abs(high[:, ::8, ::8]), axis=(1, 2), keepdims=True), 1e-06); high = np.clip(high, -3 * sigma, 3 * sigma)
    return np.concatenate([high, TTA1(high, 9)]) * np.float32(ratio)


class Predictor:
    def __init__(self,checkpoint,dark_root,device='cuda:0'):
        self.device,self.dark_root,self.cache = device,Path(dark_root),OrderedDict()
        self.net = UNetSeeInDark(dict(nf=32,in_nc=4,out_nc=4,nframes=1,res=False)).to(device).eval()
        self.net.load_state_dict(torch.load(str(checkpoint),map_location='cpu'),strict=True)
        self.net.requires_grad_(False)
        self.calls = 0
        self.TTA18 = self.dark_root / 'camera_hot_parameters.npz'
        payload = self.TTA18.read_bytes()
        if hashlib.sha256(payload).hexdigest() != TTA20:
            raise ValueError('Correction parameter archive is damaged')
        with np.load(io.BytesIO(payload), allow_pickle=False) as values:
            self.TTA13, self.TTA14, self.TTA15 = (
                values[key] for key in ('feature_scale', 'condition_mean', 'condition_std'))
            self.TTA17 = {key.split(':', 1)[1]: torch.from_numpy(values[key])
                      for key in values.files if key.startswith(('state:', 'rgate:'))}

    def __call__(self,noisy,iso,ratio):
        if iso!=int(iso) or iso<=0 or ratio<=0:
            raise ValueError('Expected a positive discrete ISO and amplification ratio')
        iso = int(iso)
        if iso not in self.cache:
            paths = sorted(path for path in (self.dark_root/('ISO%d'%iso)).iterdir()
                           if path.is_file() and path.suffix.lower()=='.arw')
            if not paths:
                raise FileNotFoundError('First reference unavailable at ISO%d'%iso)
            self.cache[iso] = read_raw(paths[0])
            while len(self.cache)>2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(iso)
        dark = self.cache[iso]
        if noisy.shape!=dark.shape:
            raise ValueError('Image/reference geometry mismatch')
        raw = np.clip((noisy-dark)*ratio,-100,1)
        return self.TTA(raw, iso, ratio, dark)

    def TTA11(self, x, key, padding=0, groups=1):
        return F.conv2d(x, self.TTA17[key + '.weight'], self.TTA17.get(key + '.bias'), padding=padding, groups=groups)
    def TTA12(self, image, reference):
        TTA38 = self.TTA11(reference, 'reference', 2); TTA12 = 0.3 * torch.tanh(self.TTA11(F.silu(self.TTA11(image, 'gate.0')), 'gate.2')).reshape(-1, 4, 8, *image.shape[-2:]); TTA35 = (TTA12 * TTA38[:, None]).sum(2)
        TTA39 = F.silu(self.TTA11(image, 'image_response.0', 1)); TTA39 = F.silu(self.TTA11(TTA39, 'image_response.2', 3, 16)); return 0.01 * torch.tanh(TTA35 / 0.01) + 0.01 * torch.tanh(self.TTA11(TTA39, 'image_response.4'))

    @torch.no_grad()
    def TTA(self, raw, iso, ratio, dark):

        value = torch.from_numpy(raw[None]).to(self.device)
        total = torch.zeros_like(value)
        with torch.no_grad():
            for dims in ((),(-1,),(-2,),(-2,-1)):
                inp = (torch.flip(value,dims) if dims else value)/2**.5
                pad = inp.shape[-1]%16!=0
                if pad:
                    inp = F.pad(inp,(4,4,4,4),mode='reflect')
                prediction = self.net(inp)
                self.calls += 1
                if pad:
                    prediction = prediction[...,4:-4,4:-4]
                if dims:
                    prediction = torch.flip(prediction,dims)
                total += prediction*(2**.5/4)
                del inp,prediction
        prediction = total[0].cpu().numpy()
        if prediction.ndim != 3 or prediction.shape[0] != 4 or raw.shape != prediction.shape or (dark.shape != prediction.shape):
            raise ValueError('Expected equally sized normalized Bayer arrays [4,H,W]')
        if min(prediction.shape[-2:]) < 16 or iso <= 0 or ratio <= 0:
            raise ValueError('Invalid native geometry, ISO or amplification ratio')
        prediction = prediction.clip(0, 1); TTA21 = TTA3(prediction, raw, iso, ratio); TTA32 = np.clip((TTA9(TTA21) - self.TTA14) / self.TTA15, -12, 12)
        with torch.no_grad():
            hidden = torch.tanh(F.linear(torch.from_numpy(TTA32[None]), self.TTA17['layers.0.weight'], self.TTA17['layers.0.bias'])); TTA34 = F.linear(hidden, self.TTA17['layers.2.weight'], self.TTA17['layers.2.bias']).reshape(4, 48).numpy() / self.TTA13
        result = prediction.copy()
        for c in range(4):
            for (TTA41, TTA42) in zip(TTA7(TTA21, raw, c), TTA34[c]):
                result[c] += TTA41 * np.float32(TTA42)
        base = result.clip(0, 1); image, reference = (TTA8(base, raw, iso, ratio), TTA10(dark, ratio)); result = base.copy()
        h, w = base.shape[-2:]
        with torch.no_grad():
            for y in range(0, h, 256):
                for x in range(0, w, 256):
                    top, left, bottom, right = (max(y - 4, 0), max(x - 4, 0), min(y + 260, h), min(x + 260, w)); a, b = (torch.from_numpy(image[None, :, top:bottom, left:right]), torch.from_numpy(reference[None, :, top:bottom, left:right])); TTA40 = self.TTA12(a, b)[0].numpy()
                    rh, rw = (min(256, h - y), min(256, w - x)); result[:, y:y + rh, x:x + rw] += TTA40[:, y - top:y - top + rh, x - left:x - left + rw]
        return result.clip(0, 1)
