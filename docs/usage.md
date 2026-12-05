# SDFM Usage Guide

This guide describes the released implementation. Paper metrics in the root README are reported results and are not automatically reproduced by running the default configuration.

## Environment

Install PyTorch for your CUDA driver and Python version, then install dependencies from the repository root:

```bash
python -m pip install -r train/requirements.txt
python -m pip install -r test/requirements.txt
```

The training requirements include `numpy>=1.20,<2`, `torch>=1.7`, rawpy, PyYAML, scikit-image, and tqdm. Independent testing additionally requires OpenCV and torchsummary. The test implementation uses `torch.nn.functional.silu`, so its PyTorch build must provide that function. Dependency lower bounds do not imply that every version combination has been validated. When installing both requirement files, retain the training NumPy constraint.

CUDA is the default device. Use `--device cpu` for small checks; full-resolution evaluation and standard training are computationally expensive on CPU. Training automatically uses `DataParallel` when multiple CUDA devices are visible.

## Data Preparation

### Datasets and manifests

Prepare licensed copies of the SID Sony and ELD SonyA7S2 RAW datasets. Image data are not bundled. The existing manifests contain 161 clean long-exposure SID training records and the following evaluation records:

| Dataset | Amplification | Images |
| --- | --- | ---: |
| SID Sony | x100 | 40 |
| SID Sony | x250 | 40 |
| SID Sony | x300 | 49 |
| ELD SonyA7S2 | x100 | 30 |
| ELD SonyA7S2 | x200 | 30 |
| Total | | 189 |

The default layout is:

```text
train/data/
  SID/Sony/long/*.ARW
  SID/Sony/short/*.ARW
  ELD/SonyA7S2/scene-1/*.ARW
  ...
  ELD/SonyA7S2/scene-10/*.ARW
  dark/ISO50/*.ARW
  dark/ISO64/*.ARW
  ...
  dark/ISO25600/*.ARW
```

`long` and `short` entries in `train/manifests/*.json` are relative to `paths.data`. For example, `SID/Sony/long/00001_00_10s.ARW` resolves to `train/data/SID/Sony/long/00001_00_10s.ARW` with the standard configuration.

All `train/` configuration paths, configuration filenames, checkpoint arguments, and output arguments are resolved relative to `train/`. Absolute paths and paths containing `..` are rejected. External datasets can be linked into `train/data/` using symbolic links. Dataset and output directories are ignored by Git.

### Dark frames

The paper describes 28 ISO settings from ISO 50 to ISO 25600, captured on a Sony A7S2 in a lightless environment at 1/30 s. Standard training uses the first 20 filename-sorted supported files in each ISO folder.

- ISO folders may be named `ISO800` or `800`; duplicate folders for the same ISO are rejected.
- At least two ISO folders are required. Each discovered ISO folder must have at least 20 supported files; prepare the full paper ISO coverage for the standard experiment.
- Evaluation also requires a reference at each evaluated ISO.
- Dark frames and clean images must have identical full packed Bayer geometry.
- `test/dark_frames/` contains one reference per ISO, so it cannot replace the 20-frame-per-ISO training dataset.

The additional captured dark-frame download will be linked from the [root README](../README.md#data); the Baidu Netdisk URL is currently blank.

### RAW representation

The standard black and white levels are 512 and 16383. Normalization is `(RAW - 512) / 15871`. Bayer mosaics are packed in `(R, G1, B, G2)` order. A `patch_size` of 512 means 512 x 512 pixels in the packed four-channel representation.

The training reader also accepts `.npy` arrays containing **unnormalized sensor DN**, either as an even-sized two-dimensional Bayer mosaic or a `[4, H, W]` packed array. RGB images and already normalized RAW arrays are not interchangeable with these inputs. The independent test reader expects Sony A7S2 RAW files with the specified black and white levels.

### Check the data

From `train/`:

```bash
python check_data.py -f configs/standard.yml
```

This checks manifest paths, 20-frame selections, and reference ISO availability without generating caches. RAW decoding and geometry are checked when samples are actually read.

## Training

From `train/`:

```bash
python train.py -f configs/standard.yml --device cuda
```

Key standard parameters:

| Parameter | Default |
| --- | --- |
| Model | Four-channel U-Net, 32 base features |
| Optimizer / objective | Adam / L1 |
| Epochs | 2400 |
| Base learning rate | 0.0002, using the schedule in `engine/trainer.py` |
| DataLoader batch size | 1 clean image |
| Crops per image | 8 patches per step with the default batch size |
| Packed patch size | 512 x 512 |
| Workers | 16 |
| Dark frames per ISO | 20 |
| Div-DFR request probability | 0.5 |
| ISO samples per adjacent interval | 8 per epoch, log-uniform within each interval |
| Validation / periodic model saving | Every 20 epochs |
| Seed | 2369861386 |

Reduce `patch_size`, `crops_per_image`, or `workers` if needed for local resource limits. Patch size must be a multiple of 16 and at least 16. The configuration loader restricts the dark-frame count to 20 and the Div-DFR probability to 0.5.

### Outputs and resuming

Default outputs are written to `train/outputs/standard/`:

| File | Purpose |
| --- | --- |
| `run_config.json` | Experiment configuration |
| `dark_frame_manifest.json` | Actual selected dark-frame filenames |
| `last_checkpoint.pth` | Model, optimizer, epoch, config, and random states |
| `best_model.pth` | Model state with the highest validation selection score |
| `model_eXXXX.pth` | Periodically saved model state |
| `train_eXXXX.json` | Epoch loss, learning rate, branch fractions, and timing |
| `eval_eXXXX.json` | Per-image and grouped validation scores |

```bash
python train.py -f configs/standard.yml \
  --resume outputs/standard/last_checkpoint.pth --device cuda
```

Resuming requires exactly the saved configuration. An existing `last_checkpoint.pth` prevents accidental restart into the same output directory; resume or choose another relative output directory. RAW decoding caches are created under `train/outputs/cache/` as images are read and may consume substantial disk space.

The validation selection score first averages the group PSNRs within each dataset, then averages the SID and ELD dataset scores. It is not a direct average over all 189 images.

## Evaluation

### Independent pretrained-model entry

From the repository root:

```bash
python test/evaluate.py \
  --data-root /path/to/dataset-parent \
  --output test/outputs/paper_eval \
  --device cuda:0
```

The dataset parent must contain `SID/` and `ELD/`. Default assets are:

- Checkpoint: `test/checkpoints/SonyA7S2/paper_SonyA7S2_best_model.pth`.
- References: the first filename-sorted ARW in each `test/dark_frames/ISO*/` directory.
- Correction parameters: `camera_hot_parameters.npz` inside the selected dark-frame root, checked against the SHA256 expected by `test/inference.py`.
- Evaluation records: `test/infos/ELD_SonyA7S2.info` and `test/infos/SID_evaltest.info`.

Override locations using `--checkpoint`, `--dark-root`, and `--infos`. The output directory must not exist. The evaluator requires all 189 records, updates `progress.json`, and writes `metrics.json` with per-image and group scores, U-Net call counts, and asset hashes. Four U-Net calls are made per image, followed by the independent implementation's parameterized corrections.

### Newly trained model

From `train/`:

```bash
python evaluate.py -f configs/standard.yml \
  --checkpoint outputs/standard/best_model.pth \
  --output outputs/standard/test_metrics.json \
  --device cuda
```

An existing metric file will not be overwritten. This entry uses the configured reference index within the first 20 frames (index 0 by default), subtracts the same-ISO reference, and applies `clip((noisy - dark) * ratio, -100, 1)` before inference.

The full input is divided by `sqrt(2)` and the prediction multiplied by `sqrt(2)`. With `evaluation.tta: true`, predictions from the original, horizontal flip, vertical flip, and both flips are averaged. Set it to `false` for one forward pass.

Both evaluators calculate PSNR/SSIM on four-channel RAW values clipped to `[0, 1]`, rescaled to 255 for the metric functions. These are not rendered RGB metrics. Checkpoints and pickle-based evaluation indexes should come from trusted sources.

## Implementation Notes

The pipeline image is cropped from Figure 1 of the supplied paper. It describes the paper method; the released implementations also have the following specific choices:

- Training combines real DFR with Poisson shot noise and additional Tukey-lambda read noise and row noise. Default `read_scale` and `row_scale` are both 0.5. The synthesis code uses fixed ISO/noise relationships.
- ISO samples are log-uniform within each adjacent ISO interval, with eight samples per interval per epoch, rather than a single global uniform ISO draw.
- Div-DFR reuses the nearest-neighbor interval weights after selecting wider ISO anchors. Boundary intervals fall back to AIR-DFR, so the actual Div-DFR usage can be below the requested 0.5 rate.
- Twenty dark frames yield 380 ordered differences per ISO. These combinations share frames and are not 380 independent samples.
- Independent `test/` inference includes parameterized corrections after four-flip U-Net averaging. The `train/` evaluator does not include these corrections. Their protocols should be reported separately.
- Dividing the complete input and clean target by `sqrt(2)` changes numerical scale. It does not improve input SNR or undo the extra reference noise.

The repository's code and included assets alone do not establish reproduction of the paper's full training run or reported metrics. A complete experiment also needs the datasets, training dark frames, and a documented environment and evaluation protocol.

## Validation

Run existing synthetic-data tests from `train/`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m unittest discover -s tests -p 'test_*.py' -v
```

The tests cover residual sampling, RAW packing, scaling, and a small isolated training/resume/evaluation run. They do not replace a complete benchmark evaluation. The smoke test expects an empty `train/data/` directory in the source checkout; create it before running the tests in a clean clone and use a separate clean checkout if your data directory is already populated.

`test/assets.json` records release assets and earlier verification metadata. Those records are not evidence that the full 189-image benchmark has been rerun on the current checkout.
