<h1 align="center">SDFM（AAAI 2027）</h1>

<p align="center">
  <strong>Subtraction over Calibration:<br>
  Rethinking Sensor Noise Modeling for Extreme Low-Light Photography</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#data">Data</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  Subtractive dark-frame modeling for extreme low-light RAW denoising.<br>
  Cancel stable dark shading through same-ISO dark-frame subtraction,<br>
  and sample continuous-ISO residuals with AIR-DFR and Div-DFR.
</p>

## Overview

**SDFM** replaces direct dark-frame modeling with pairwise **dark-frame residuals (DFR)**. Subtracting two dark frames captured at the same ISO cancels their common, temporally stable dark shading. AIR-DFR interpolates residuals between neighboring ISOs, while Div-DFR increases diversity by sampling a wider ISO bracket.

<p align="center">
  <img src="assets/pipeline.png" alt="SDFM pipeline: pairwise dark-frame subtraction, AIR-DFR and Div-DFR sampling, training with residual variance rectification, and reference-subtracted inference." width="1100">
</p>

<p align="center"><em>Figure 1 from the paper. Both the complete noisy training input and clean target are divided by √2; inference restores the output scale by multiplying by √2. This scaling does not remove the SNR cost of reference subtraction.</em></p>

- **Subtractive modeling:** cancel common dark shading without estimating a dark-shading template.
- **Continuous ISO coverage:** combine AIR-DFR and Div-DFR using 20 training dark frames per ISO in the standard setting.
- **Consistent input construction:** subtract one same-ISO reference dark frame at inference.

## Results

Results below are **reported in Table 2 of the paper**, rather than measurements from a new run of this repository. PSNR and SSIM are evaluated in RAW space on the Sony A7S2 subsets.

| Dataset | Amplification | PSNR ↑ (dB) | SSIM ↑ |
| :--- | :---: | ---: | ---: |
| SID Sony | ×100 | 43.82 | 0.965 |
| SID Sony | ×250 | 41.61 | 0.952 |
| SID Sony | ×300 | 38.12 | 0.932 |
| ELD SonyA7S2 | ×100 | 47.45 | 0.988 |
| ELD SonyA7S2 | ×200 | 45.66 | 0.979 |

## Getting Started

### Environment

Install a CUDA-compatible PyTorch build for your machine, then install the requirements from the repository root:

```bash
python -m pip install -r train/requirements.txt
python -m pip install -r test/requirements.txt
```

The dependency files specify broad version ranges rather than a fully pinned environment. See [the usage guide](docs/usage.md#environment) for compatibility notes.

### Data

Prepare the SID Sony and ELD SonyA7S2 RAW datasets using the relative paths in the supplied manifests. Training also requires **20 dark frames per ISO** from the same camera; the single references included under `test/dark_frames/` are for inference.

**我们额外拍摄的暗场放在了百度网盘：** <!-- 百度网盘链接待补充 -->

The link to our additionally captured dark frames will be added here. The paper uses 28 ISO settings from ISO 50 to ISO 25600, with dark frames captured at an exposure time of 1/30 s.

```text
train/data/
├── SID/Sony/
│   ├── long/
│   └── short/
├── ELD/SonyA7S2/
│   ├── scene-1/
│   └── ...
└── dark/
    ├── ISO50/              # At least 20 dark frames per ISO
    ├── ISO64/
    ├── ...
    └── ISO25600/
```

For the independent pretrained-model evaluation, `--data-root` points to the parent directory containing `SID/` and `ELD/`. See [data preparation](docs/usage.md#data-preparation) for the full path rules and evaluation split sizes.

### Training

Run from `train/` after preparing the datasets and training dark frames:

```bash
cd train
python check_data.py -f configs/standard.yml
python train.py -f configs/standard.yml --device cuda
```

The standard configuration uses a four-channel U-Net, Adam, L1 loss, and 2400 epochs. Training outputs are saved under `train/outputs/standard/`.

Resume the same experiment:

```bash
python train.py -f configs/standard.yml \
  --resume outputs/standard/last_checkpoint.pth --device cuda
```

### Evaluation

**Pretrained model.** Run from the repository root using the included checkpoint, same-ISO reference frames, and correction parameters:

```bash
python test/evaluate.py \
  --data-root /path/to/dataset-parent \
  --output test/outputs/paper_eval \
  --device cuda:0
```

The output directory must not already exist. This entry evaluates the full 189-image protocol and writes `progress.json` and `metrics.json`.

**Your trained model.** Run from `train/`:

```bash
python evaluate.py -f configs/standard.yml \
  --checkpoint outputs/standard/best_model.pth \
  --output outputs/standard/test_metrics.json \
  --device cuda
```

The two entries have different inference implementations. The independent `test/` entry includes parameterized corrections in addition to four-flip averaging; `train/evaluate.py` uses single-stage inference with optional four-flip averaging. The released training recipe also includes additional read and row noise. See [implementation notes](docs/usage.md#implementation-notes) before comparing results.

## Code Structure

```text
.
├── assets/pipeline.png          # Pipeline figure from the paper
├── docs/usage.md                # Detailed setup and implementation notes
├── train/
│   ├── configs/standard.yml     # Standard experiment configuration
│   ├── manifests/              # Relative-path dataset indexes
│   ├── datasets/               # RAW loading, DFR sampling and noise synthesis
│   ├── models/                 # Four-channel U-Net
│   ├── engine/                 # Training, inference and RAW metrics
│   ├── tests/                  # Synthetic-data regression and smoke tests
│   ├── train.py
│   ├── evaluate.py
│   └── check_data.py
└── test/
    ├── archs/                  # Pretrained-model architecture
    ├── checkpoints/SonyA7S2/   # Included denoiser checkpoint
    ├── dark_frames/            # 28 references and correction parameters
    ├── infos/                  # SID/ELD evaluation indexes
    ├── inference.py
    └── evaluate.py
```

Image datasets, generated caches, and training/evaluation outputs are excluded from Git. Detailed commands, configuration parameters, and validation instructions are in [docs/usage.md](docs/usage.md).

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{SDFM,
  title     = {Subtraction over Calibration: Rethinking Sensor Noise Modeling for Extreme Low-Light Photography},
  author    = {Zhang, Fangzhou and Cao, Yue and Zhang, Liguo and Li, Sizhao and Zhang, Yu and Chen, Zhenghao and Zhou, Wei},
  booktitle = {AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```
