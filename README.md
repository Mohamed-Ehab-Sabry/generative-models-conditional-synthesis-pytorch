# generative-models-conditional-synthesis-pytorch

> Unified PyTorch Conditional GAN (cGAN) framework for image and text synthesis, evaluating generator label obedience and discriminator conditioning via ablation studies.

## Overview

This repository implements a **Conditional Generative Adversarial Network (cGAN)** from scratch in **PyTorch** and evaluates it across two distinct data modalities mapped into a unified **784-dimensional** feature space (`[0, 1]` range):

1. **Images (`D1` — Fashion-MNIST):** `28x28` grayscale clothing images scaled to `[0, 1]` and flattened into 784-D continuous vectors (`K = 10` classes).
2. **Text (`D2` — Emotion):** Sentences encoded as 784-D binary multi-hot presence vectors over the top 784 most frequent non-stopword tokens in the training split (`K = 6` emotion classes).

Because both modalities share the exact same input dimensionality, an identical cGAN architecture and training loop run on both datasets—isolating the impact of data sparsity, class overlap, and discriminator label conditioning.

---

## Architecture & Experimental Setup

### Network Specifications
* **Generator (`G`):** Concatenates 100-D standard normal noise `z` with a one-hot class vector `y` of size `K` (`dim = 100 + K`), passing through `Linear -> LeakyReLU(0.2)` layers (`256 -> 512 -> 784`) with a final `Sigmoid` activation.
* **Discriminator (`D`):** Concatenates sample `x` (784-D vector) with one-hot label `y` of size `K` (`dim = 784 + K`), passing through `Linear -> LeakyReLU(0.2) -> Dropout(0.3)` layers (`512 -> 256 -> 1`) outputting a raw logit trained with `BCEWithLogitsLoss`.
* **Judge Classifier:** A standalone MLP (`784 -> 256 -> K`) trained exclusively on real training splits to benchmark real test accuracy (reference ceiling) and measure **label-obedience accuracy** on generated samples.

### Hyperparameters
| Parameter | Value |
| :--- | :--- |
| Random Seed | `42` (`torch.manual_seed(42)`) |
| Latent Dimension (`z`) | `100` |
| Optimizer | `Adam` (`lr=2e-4`, `betas=(0.5, 0.999)`) |
| Batch Size | `128` |
| Training Epochs | `30` (Fashion-MNIST) / `40` (Emotion) |

---

## Repository Structure

```text
generative-models-conditional-synthesis-pytorch/
├── notebooks/
│   └── CGAN_Team<No>_<Name1>_<Name2>.ipynb   # End-to-end reproducible Colab notebook
├── report/
│   └── CGAN_Team<No>_<Name1>_<Name2>.pdf     # 2-page analytical report & figures
├── outputs/
│   ├── figures/                              # Class balance charts, loss curves, confusion matrices
│   └── grids/                                # Generated image grids (Epochs 1, 10, 30) & fixed-noise tests
├── requirements.txt
└── README.md
