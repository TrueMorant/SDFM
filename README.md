# SDFM

**Subtraction over Calibration: Rethinking Sensor Noise Modeling for Extreme Low-Light Photography**

This repository contains the currently released training code, configuration,
data manifests, and a Sony A7S2 denoiser checkpoint for Subtractive Dark-Frame
Modeling (SDFM). Additional code and data will be released as they become ready.

## Contents

```text
.
├── train/
│   ├── train.py              # Training entry point
│   ├── evaluate.py           # RAW PSNR/SSIM evaluation
│   ├── check_data.py         # Dataset and dark-frame checks
│   ├── configs/standard.yml  # Relative-path configuration
│   ├── models/               # SID-style U-Net
│   ├── datasets/             # RAW loading, dark-frame differences, sampling
│   ├── engine/               # Training, single-stage inference and metrics
│   ├── manifests/            # Relative-path image indexes, not image data
│   ├── tests/                # Synthetic-data regression and smoke tests
│   ├── utils/                # Configuration and checkpoint utilities
│   ├── requirements.txt
│   └── README.md             # Detailed setup and usage instructions
└── test/
    └── model/
        └── paper_SonyA7S2_best_model.pth
```

`test/` currently contains the checkpoint only; the runnable evaluation entry
point is `train/evaluate.py`. Image datasets, dark frames, generated caches,
training outputs, and private credentials are not included.

## Method And Configuration

The released training configuration uses the first 20 dark frames at each ISO.
AIR-DFR uses the nearest ISO neighbors. Div-DFR selects a wider pair of ISO
anchors but retains the weights computed from the nearest interval. Each patch
has a 0.5 probability of requesting Div-DFR; if a wider bracket does not exist
at a boundary, sampling falls back to AIR-DFR. The observed branch counts need
not be exactly equal in a batch.

The configuration retains Poisson shot noise with a linear ISO-to-gain relation,
Tukey-Lambda read noise, row noise, and L1 training. Both training input and
target are divided by `sqrt(2)`. Evaluation subtracts one fixed, same-ISO raw
dark reference, uses reciprocal `sqrt(2)` scaling, and optionally averages four
flip transformations. The public training package does not contain the
historical template-fitting, two-stage, MLP-calibration, or output-postprocessing
experiments.

The checkpoint is provided as a separate artifact. This release has code-level
and synthetic-data checks; a fresh end-to-end training run reproducing every
published metric has not been verified with this standalone package.

## Setup And Data

Install a CUDA-compatible PyTorch build for your machine, then install the
remaining requirements:

```bash
python -m pip install -r train/requirements.txt
```

Obtain SID and ELD from their original providers and prepare your same-camera
dark frames. Follow `train/README.md` and the relative paths in
`train/configs/standard.yml`. Create the local data directory after cloning:

```bash
mkdir -p train/data
cd train
python check_data.py -f configs/standard.yml
```

All paths in the configuration are resolved relative to `train/`. Empty
directories are not tracked by Git; no dataset files are distributed here.

## Training

From `train/`, after the data check passes:

```bash
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
python train.py -f configs/standard.yml
```

Resume a trusted local checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py -f configs/standard.yml \
  --resume outputs/standard/last_checkpoint.pth
```

The supplied configuration uses the included ELD/SID evaluation manifests for
validation and model selection. For an independent held-out test, provide
non-overlapping validation and test manifests and report the split explicitly.

## Evaluation

To evaluate a newly trained model, run from `train/`:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py -f configs/standard.yml \
  --checkpoint outputs/standard/best_model.pth \
  --output outputs/standard/test_metrics.json
```

To evaluate the supplied checkpoint, first run these commands from the
repository root:

```bash
mkdir -p train/outputs/reference
cp test/model/paper_SonyA7S2_best_model.pth train/outputs/reference/
cd train
CUDA_VISIBLE_DEVICES=0 python evaluate.py -f configs/standard.yml \
  --checkpoint outputs/reference/paper_SonyA7S2_best_model.pth \
  --output outputs/reference/test_metrics.json
```

Only load checkpoints from trusted sources. Evaluation requires the datasets
and same-ISO reference dark frames; the checkpoint alone is not sufficient.

## Tests

From `train/`:

```bash
python -m unittest discover -s tests -v
```

Tests create synthetic data in temporary directories, not in `train/data/`.

## Citation

If you use SDFM in your research, please cite this repository:

```bibtex
@misc{sdfm_code,
  title        = {{SDFM}: Subtraction over Calibration: Rethinking Sensor Noise Modeling for Extreme Low-Light Photography},
  year         = {2026},
  howpublished = {\url{https://github.com/TrueMorant/SDFM}},
  note         = {Software repository}
}
```

This is a repository citation. The final paper citation, including its author
list and publication identifiers, will be added when those details are provided.
