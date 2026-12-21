# DSFP: Differential Sensitivity Fusion for Structured Filter Pruning

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

DSFP is a filter-pruning method for CNNs. For every convolutional filter it computes three importance signals (gradient sensitivity, a first-order Taylor score, and an activation-deviation score), normalizes them within the layer, and fuses them into one score. A differential term rewards filters on which the signals disagree. Low-scoring filters are then physically removed: new, narrower `Conv2d` layers are built, so the parameter and FLOP savings are real rather than just zeroed weights. A small epsilon-greedy bandit adjusts the pruning rate per layer around a global target, and the pruned network is fine-tuned with knowledge distillation from the unpruned model.

This is the revised code from a review cycle. The docstring at the top of `dsfp_fixed_core.py` lists the reviewer-driven fixes.

## Method

For filter *i* in a layer, with G, T and D min-max normalized to [0, 1] within that layer:

```
score_i = α·G_i + β·T_i + γ·D_i
        + λ·[ exp|G_i − T_i| + exp|T_i − D_i| + 0.5·exp|G_i − D_i| ]
```

- **G**, gradient sensitivity: mean |∂L/∂A| over batch and spatial positions.
- **T**, Taylor score: gradient times the filter's L2 weight norm.
- **D**, activation deviation: KL divergence between each sample's channel-wise activation distribution and the batch mean, computed on one mini-batch.
- Defaults: α = 0.4, β = 0.4, γ = 0.2, λ = 0.3.

Baselines in the same pipeline: L1-norm, Taylor-only and random filter selection. Ablations drop one or two of the three signals.

## Experimental setup

- **Dataset:** CIFAR-10 (downloaded through `torchvision`).
- **Models:** AlexNet (5 conv layers) and VGG-16 (13 conv layers), adapted to 32×32 inputs and trained from scratch.
- **Baseline training:** 200 epochs, SGD with Nesterov momentum, cosine schedule, label smoothing 0.1.
- **Pruning rates:** 50%, 60% and 70% of filters.
- **Fine-tuning:** with KD (AdamW, temperature 4, α = 0.7) and without KD (SGD).
- **Seeds:** 42, 123, 456. Results are mean ± std over the three seeds.
- **Hardware:** one NVIDIA RTX 4070 SUPER, PyTorch 2.10, CUDA 12.6.

## Results

All numbers are copied from the notebook outputs. Accuracy is CIFAR-10 test accuracy in %.

**Unpruned baselines**

| Model | Accuracy | Params | FLOPs | Filters |
|---|---:|---:|---:|---:|
| AlexNet | 92.77 ± 0.07 | 6.98 M | 171.6 M | 1,152 |
| VGG-16 | 94.77 ± 0.09 | 14.86 M | 314.4 M | 4,224 |

**VGG-16**

| Method | Rate | No-KD acc. | KD acc. | Params (M) | FLOPs (M) | Param red. | FLOP red. |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSFP | 50% | 93.15 ± 0.25 | **93.72 ± 0.23** | 3.87 | 85.3 | 73.9% | 72.9% |
| L1 | 50% | 93.15 ± 0.50 | 93.44 ± 0.56 | 3.83 | 80.1 | 74.2% | 74.5% |
| Taylor | 50% | 92.67 ± 0.47 | 93.07 ± 0.59 | 3.83 | 80.1 | 74.2% | 74.5% |
| Random | 50% | 92.67 ± 0.52 | 93.14 ± 0.49 | 3.83 | 80.1 | 74.2% | 74.5% |
| DSFP | 60% | 92.13 ± 0.66 | 92.40 ± 0.71 | 2.37 | 52.2 | 84.0% | 83.4% |
| L1 | 60% | 92.62 ± 0.33 | **92.64 ± 0.52** | 2.21 | 51.5 | 85.1% | 83.6% |
| Taylor | 60% | 91.87 ± 0.67 | 92.16 ± 0.86 | 2.21 | 51.5 | 85.1% | 83.6% |
| Random | 60% | 91.77 ± 0.55 | 91.87 ± 0.56 | 2.06 | 50.9 | 86.1% | 83.8% |
| DSFP | 70% | 90.18 ± 0.59 | **90.38 ± 0.71** | 1.26 | 27.6 | 91.5% | 91.2% |
| L1 | 70% | 89.77 ± 0.15 | 89.35 ± 0.34 | 1.27 | 26.4 | 91.5% | 91.6% |
| Taylor | 70% | 89.10 ± 0.34 | 88.89 ± 0.30 | 1.27 | 26.4 | 91.5% | 91.6% |
| Random | 70% | 88.82 ± 0.30 | 88.16 ± 0.35 | 1.27 | 26.4 | 91.5% | 91.6% |

**AlexNet**

| Method | Rate | No-KD acc. | KD acc. | Params (M) | FLOPs (M) | Param red. | FLOP red. |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSFP | 50% | 90.88 ± 0.42 | 91.47 ± 0.20 | 3.37 | 47.6 | 51.7% | 72.3% |
| L1 | 50% | 91.03 ± 0.19 | **91.67 ± 0.21** | 3.37 | 47.6 | 51.7% | 72.3% |
| Taylor | 50% | 90.89 ± 0.37 | 91.56 ± 0.38 | 3.37 | 47.6 | 51.7% | 72.3% |
| Random | 50% | 90.18 ± 0.13 | 90.90 ± 0.18 | 3.37 | 47.6 | 51.7% | 72.3% |
| DSFP | 60% | 90.08 ± 0.47 | 90.46 ± 0.51 | 2.74 | 31.5 | 60.7% | 81.6% |
| L1 | 60% | 90.24 ± 0.22 | **90.71 ± 0.34** | 2.74 | 31.5 | 60.7% | 81.6% |
| Taylor | 60% | 90.04 ± 0.17 | 90.53 ± 0.20 | 2.74 | 31.5 | 60.7% | 81.6% |
| Random | 60% | 88.98 ± 0.23 | 89.72 ± 0.35 | 2.74 | 31.5 | 60.7% | 81.6% |
| DSFP | 70% | 88.17 ± 0.90 | **89.04 ± 0.60** | 2.16 | 18.9 | 69.1% | 89.0% |
| L1 | 70% | 88.02 ± 1.20 | 88.75 ± 0.79 | 2.01 | 15.7 | 71.2% | 90.8% |
| Taylor | 70% | 86.06 ± 0.44 | 87.85 ± 0.31 | 1.60 | 12.2 | 77.0% | 92.9% |
| Random | 70% | 84.88 ± 1.23 | 87.19 ± 0.24 | 1.60 | 12.2 | 77.0% | 92.9% |

DSFP is the best method at the 70% rate on both networks and at 50% on VGG-16. At moderate rates, plain L1 pruning is as good or slightly better, and the differences are mostly within one standard deviation.

**Ablation** (50% pruning, KD fine-tuning)

| Signals used | AlexNet | VGG-16 |
|---|---:|---:|
| G only | 91.28 ± 0.06 | 93.41 ± 0.08 |
| T only | 91.62 ± 0.15 | 93.55 ± 0.17 |
| D only | 91.19 ± 0.03 | 93.36 ± 0.23 |
| G + T | 91.47 ± 0.15 | 93.47 ± 0.12 |
| G + D | 91.26 ± 0.17 | 93.35 ± 0.17 |
| T + D | 91.60 ± 0.11 | 93.61 ± 0.01 |
| Full DSFP | 91.22 ± 0.06 | 93.42 ± 0.08 |

The ablation runs use uniform per-layer rates without the bandit, which is why the full-DSFP numbers differ from the main tables.

The VGG-16 notebook also prints a per-layer channel table at 70% pruning: 4,224 → 1,273 filters, 14.86 M → 1.38 M parameters and 314.4 M → 29.6 M FLOPs for seed 42.

## Repository structure

```
.
├── dsfp_fixed_core.py              # Importance scores (DSFP, L1, Taylor, random, ablations),
│                                   # structural pruning, bandit rate agent, param/FLOP counting
├── alexnet-cifar10-revised.ipynb   # AlexNet: baselines, main pruning grid, ablation
├── vgg16-cifar10-revised.ipynb     # VGG-16: baselines, main pruning grid, ablation, per-layer table
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/pramanik-souvik/DSFP-The-Differential-Sensitivity-Fusion-Approach.git
cd DSFP-The-Differential-Sensitivity-Fusion-Approach
pip install -r requirements.txt
jupyter notebook vgg16-cifar10-revised.ipynb
```

The notebooks import `dsfp_fixed_core` from the repository root and download CIFAR-10 on first run. A CUDA GPU is needed for reasonable run times: the full grid trains 3 baselines for 200 epochs and then fine-tunes each of the 36 pruned models (3 rates × 4 methods × 3 seeds) both with and without KD, per network.

Minimal use of the core module:

```python
from dsfp_fixed_core import compute_dsfp_importance, structurally_prune_model

importance = compute_dsfp_importance(model, train_loader, device="cuda")
pruned = structurally_prune_model(model, importance, lambda layer_idx: 0.5, device="cuda")
```

## License

[MIT](LICENSE)

## Author

**Souvik Pramanik**, Research Assistant, North South University, Dhaka, Bangladesh. GitHub: [@pramanik-souvik](https://github.com/pramanik-souvik)
