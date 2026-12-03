import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

from datasets.dark_frames import DarkFrames
from datasets.dfr_sampling import interval_table, sample_residual
from datasets.noise import sample_noise
from datasets.raw_io import FrameStore, normalize, pack_raw
from engine.inference import SCALE, denoise, subtract_reference
from engine.trainer import prepare_batch
from models import UNetSeeInDark
from utils.runtime import ROOT, load_config, relative_path


class SamplingTests(unittest.TestCase):
    def test_div_reuses_local_weights(self):
        spec = sample_residual([50, 80, 100, 200], 90, np.random.RandomState(8), 1.)
        self.assertTrue(spec.div_used)
        self.assertEqual((spec.low_iso, spec.high_iso), (50, 200))
        self.assertAlmostEqual(spec.high_weight, .5)
        self.assertEqual(spec.low_pair, spec.high_pair)
        spec = sample_residual([50, 80, 100, 200], 86, np.random.RandomState(8), 1.)
        self.assertAlmostEqual(spec.high_weight, .3)

    def test_air_local_weights(self):
        spec = sample_residual([50, 80, 100, 200], 86, np.random.RandomState(8), 0.)
        self.assertFalse(spec.div_used)
        self.assertEqual((spec.low_iso, spec.high_iso), (80, 100))
        self.assertAlmostEqual(spec.high_weight, .3)

    def test_discrete_and_boundary(self):
        spec = sample_residual([50, 80, 100, 200], 80, np.random.RandomState(8), 1.)
        self.assertEqual((spec.low_iso, spec.high_iso), (80, 80))
        spec = sample_residual([50, 80, 100, 200], 60, np.random.RandomState(8), 1.)
        self.assertTrue(spec.div_requested)
        self.assertFalse(spec.div_used)
        self.assertEqual((spec.low_iso, spec.high_iso), (50, 80))

    def test_half_probability_and_pair_range(self):
        rng = np.random.RandomState(2026)
        samples = [sample_residual([50, 80, 100, 200], 90, rng) for _ in range(10000)]
        self.assertLess(abs(np.mean([r.div_used for r in samples]) - .5), .02)
        pairs = set()
        for row in samples:
            for pair in (row.low_pair, row.high_pair):
                self.assertNotEqual(pair[0], pair[1])
                self.assertTrue(all(0 <= i < 20 for i in pair))
                pairs.add(pair)
        self.assertEqual(len(pairs), 380)

    def test_epoch_table(self):
        a = interval_table([50, 80, 100, 200], 1)
        np.testing.assert_array_equal(a, interval_table([50, 80, 100, 200], 1))
        self.assertFalse(np.array_equal(a, interval_table([50, 80, 100, 200], 2)))
        self.assertEqual(a.shape, (24,))


class InferenceTests(unittest.TestCase):
    def test_reference_scaling_and_tta(self):
        class Identity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, value):
                self.calls += 1
                return value

        value = torch.rand(1, 4, 24, 40) * .008
        dark = torch.ones_like(value) * .001
        z = subtract_reference(value, dark, 100)
        for use_tta, calls in ((False, 1), (True, 4)):
            model = Identity()
            pred = denoise(model, z, use_tta)
            torch.testing.assert_allclose(pred, z.clamp(0, 1), atol=2e-7, rtol=1e-5)
            self.assertEqual(model.calls, calls)

    def test_training_scaling(self):
        config = load_config()
        config['noise'].update(k_jitter=0., read_scale=0., row_scale=0.)
        batch = dict(clean=torch.zeros(1, 2, 4, 16, 16),
                     noisy=torch.ones(1, 2, 4, 16, 16) * .3,
                     iso=torch.ones(1, 2) * 100, ratio=torch.ones(1, 2) * 100)
        value, truth = prepare_batch(batch, config, 'cpu')
        torch.testing.assert_allclose(value, torch.full_like(value, .3 / SCALE))
        self.assertEqual(float(truth.abs().max()), 0.)

    def test_network_and_noise_shapes(self):
        model = UNetSeeInDark(2)
        value = torch.ones(2, 4, 32, 48) * .02
        pred = model(value)
        self.assertEqual(pred.shape, value.shape)
        pred.mean().backward()
        noise = sample_noise(value, torch.tensor([100., 800.]),
                             torch.tensor([100., 250.]), load_config()['noise'])
        self.assertEqual(noise.shape, value.shape)
        self.assertTrue(torch.isfinite(noise).all())


class DataTests(unittest.TestCase):
    def test_first_twenty_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for iso in [50, 100]:
                directory = root / f'ISO{iso}'
                directory.mkdir()
                for i in range(23):
                    np.save(directory / f'{i:03d}.npy', np.full((4, 16, 16), 512 + i, np.uint16))
            store = FrameStore(root / 'cache', max_open=2)
            dark = DarkFrames(root, store)
            self.assertEqual(len(dark.paths[50]), 20)
            self.assertEqual(dark.paths[50][-1].name, '019.npy')
            value = dark.delta_patch(50, (19, 0), 0, 0, 16, 0)
            np.testing.assert_allclose(value, 19 / 15871, atol=1e-9)
            self.assertEqual(len(list((root / 'cache').glob('*.npy'))), 2)
            np.testing.assert_allclose(dark.fixed(50), 0.)
            with self.assertRaises(ValueError):
                dark.delta_patch(50, (19, 0), 0, 0, 16, 0, expected_shape=(4, 32, 32))

    def test_packed_channel_order(self):
        raw = np.arange(16).reshape(4, 4)
        packed = pack_raw(raw)
        np.testing.assert_array_equal(packed[:, 0, 0], [0, 1, 5, 4])
        self.assertEqual(normalize(np.array([512, 16383]), clip=True).tolist(), [0., 1.])

    def test_relative_paths_only(self):
        with self.assertRaises(ValueError):
            relative_path('/tmp/input')
        with self.assertRaises(ValueError):
            relative_path('../input')
        config = load_config()
        for value in config['paths'].values():
            for path in value if isinstance(value, list) else [value]:
                self.assertFalse(Path(path).is_absolute())


class SmokeTests(unittest.TestCase):
    def test_train_and_evaluate_in_isolated_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / 'package'
            shutil.copytree(ROOT, package, ignore=shutil.ignore_patterns('__pycache__', 'outputs'))
            config = load_config()
            config['model']['features'] = 2
            config['training'].update(epochs=1, batch_size=1, workers=0, patch_size=16,
                                      crops_per_image=2, validate_every=1, save_every=1,
                                      lr_peak_epoch=0)
            config['paths']['train_manifest'] = 'manifests/smoke_train.json'
            config['paths']['eval_manifests'] = ['manifests/smoke_eval.json']
            (package / 'configs' / 'smoke.yml').write_text(yaml.safe_dump(config))
            data = package / 'data'
            data.mkdir(exist_ok=True)
            rng = np.random.RandomState(8)
            np.save(data / 'clean.npy', rng.randint(700, 1200, (4, 32, 32)).astype(np.uint16))
            np.save(data / 'short.npy', rng.randint(512, 530, (4, 32, 32)).astype(np.uint16))
            for iso in [50, 80, 100, 200]:
                directory = data / 'dark' / f'ISO{iso}'
                directory.mkdir(parents=True)
                for i in range(20):
                    np.save(directory / f'{i:03d}.npy', rng.randint(505, 520, (4, 32, 32)).astype(np.uint16))
            (package / 'manifests' / 'smoke_train.json').write_text(json.dumps([
                dict(name='synthetic', long='clean.npy', ratios=[100])]))
            (package / 'manifests' / 'smoke_eval.json').write_text(json.dumps([
                dict(name='synthetic', dataset='SID', iso=100, ratio=100,
                     long='clean.npy', short='short.npy')]))
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1')
            for command in ([sys.executable, 'check_data.py', '-f', 'configs/smoke.yml'],
                            [sys.executable, 'train.py', '-f', 'configs/smoke.yml', '--device', 'cpu'],
                            [sys.executable, 'train.py', '-f', 'configs/smoke.yml', '--device', 'cpu',
                             '--resume', 'outputs/standard/last_checkpoint.pth'],
                            [sys.executable, 'evaluate.py', '-f', 'configs/smoke.yml', '--device', 'cpu']):
                result = subprocess.run(command, cwd=package, env=env, capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = package / 'outputs' / 'standard'
            self.assertTrue((output / 'best_model.pth').exists())
            state = torch.load(output / 'last_checkpoint.pth', map_location='cpu')
            self.assertIn('optimizer', state)
            self.assertIn('rng', state)
            self.assertEqual(state['epoch'], 1)
            metrics = json.loads((output / 'test_metrics.json').read_text())
            self.assertEqual(len(metrics['rows']), 1)
            self.assertEqual(list((ROOT / 'data').iterdir()), [])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
