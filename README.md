# Deep Learning Project with Custom PyTorch Library & **SGD_aggMo** Optimizer

[![Build](https://img.shields.io/badge/ci-passing-brightgreen)](#)
[![Python](https://img.shields.io/badge/python-3.9–3.11-blue)](#)
[![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A5%201.13-red)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#license)

A production-ready deep learning project built on a custom PyTorch library. It includes **SGD_aggMo** (Aggregated Momentum), our optimizer that outperforms Adam and vanilla SGD on our benchmarks while staying drop-in compatible with `torch.optim`.

---

## Table of Contents

* [Repo Structure](#repo-structure)
* [Installation](#installation)
* [Quick Start](#quick-start)
* [Using SGD_aggMo](#using-SGD_aggMo)
* [Training & Evaluation](#training--evaluation)
* [Results (Benchmarks)](#results-benchmarks)
* [Reproducibility](#reproducibility)
* [Configuration](#configuration)
* [Troubleshooting](#troubleshooting)
* [Contributing](#contributing)
* [License](#license)
* [Cite Us](#cite-us)


---

## Installation

### Steps

```bash
# 1) Clone
git clone https://github.com/<your-org>/<your-repo>.git
cd <your-repo>

# 2) Create env (choose one)
conda create -n dlproj python=3.11 -y && conda activate dlproj
# or:
python -m venv .venv && source .venv/bin/activate

# 3) Install project
pip install --upgrade pip
pip install -e .

# 4) (Optional) compile custom ops
python setup.py build_ext --inplace
```
---

## Quick Start

Train a baseline with SGD_aggMo:

```bash
python project_2/test.py \
  --config configs/default.yaml \
  trainer.max_epochs=50 \
  optimizer.name=SGD_aggMo optimizer.lr=3e-4 optimizer.betas="[0.5,0.9,0.99]" \
  data.root=/path/to/data
```



---

---

### Appendix: Minimal Example

```python
# minimal_train.py
import torch, torch.nn as nn, torch.utils.data as data
from project_2 import optimizers

x = torch.randn(2048, 32)
y = (x.sum(dim=1) > 0).long()
ds = data.TensorDataset(x, y)
loader = data.DataLoader(ds, batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 2))
opt = optimizers.SGD_aggMo(model.parameters(), lr=0.005)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    for xb, yb in loader:
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        opt.step()
    print(f"epoch={epoch} loss={loss.item():.4f}")
```
