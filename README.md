# ReactBC: Bond-Change Encoding for Transition-State Structure Prediction

[![CI](https://github.com/SII-ljh/ReactBC/actions/workflows/ci.yml/badge.svg)](https://github.com/SII-ljh/ReactBC/actions/workflows/ci.yml)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31014/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE)

ReactBC extends [React-OT](https://github.com/deepprinciple/react-ot) with an explicit representation of the bonds
that break, form, or remain unchanged during a reaction. The representation is injected into LEFTNet as an edge
feature and an optional attention bias, providing the transition-state predictor with direct information about the
reaction center.

This repository contains the implementation, training and evaluation entry points, compact result artifacts, and
analysis utilities. Transition1x data and model checkpoints are not distributed in the repository.

## Method

ReactBC builds reactant and product molecular graphs from their 3D coordinates and computes
`delta_A = A_product - A_reactant`. Each candidate edge receives one of four labels:

| Label | Reactant | Product | Interpretation |
| ---: | :---: | :---: | --- |
| 0 | no bond | no bond | none |
| 1 | bond | no bond | breaking |
| 2 | no bond | bond | forming |
| 3 | bond | bond | unchanged |

The central implementation is [`reactot/utils/bond_change.py`](reactot/utils/bond_change.py). Two independently
switchable pathways inject the labels into LEFTNet:

- `USE_BC_EDGE=1` adds a learned bond-change embedding to the edge representation.
- `USE_BC_ATTN=1` adds a learned, layer-specific bias to attention scores.

## Results

The table below reports the committed evaluation artifacts on the 1,073-reaction held-out Transition1x validation
split. All rows use ODE midpoint sampling with NFE=100, evaluation seed 42, and batch size 72. The full configuration
reduces mean RMSD from 0.1800 Å to 0.1603 Å (11.0%) while increasing the parameter count from 10.65M to 10.83M.

| Model | Training seed | Parameters | Mean RMSD (Å) | Median RMSD (Å) | RMSD < 0.10 Å | RMSD < 0.20 Å |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| React-OT baseline | 42 | 10.65M | 0.1800 | 0.1524 | 29.7% | 64.4% |
| ReactBC, attention only | 42 | 10.83M | 0.1761 | 0.1496 | 30.4% | 66.4% |
| ReactBC, edge only | 42 | 10.83M | 0.1606 | 0.1314 | 34.5% | 73.0% |
| ReactBC, full | 44 | 10.83M | **0.1603** | **0.1307** | 34.3% | 72.9% |

Exact machine-readable summaries are under [`results/eval_output/`](results/eval_output/). See
[`results/experiment_results.md`](results/experiment_results.md) for protocol details and limitations. Checkpoint
paths stored in the summaries are identifiers only; weights are intentionally excluded.

## Installation

The supported environment uses Python 3.10 and PyTorch 2.2.1. Creating the Conda environment is recommended because
the PyTorch Geometric extension wheels must match the installed PyTorch and CUDA versions.

```bash
conda env create -f env.yaml
conda activate reactot
pip install -e ".[test]" --no-deps
```

For a different CUDA runtime, install the matching PyTorch and PyTorch Geometric wheels first, then install ReactBC
in editable mode. The dependency versions used for the reported experiments are recorded in `env.yaml`.

## Data

Download the Transition1x pickle files from the
[React-OT data record on Zenodo](https://zenodo.org/records/13131875) and arrange them as follows:

```text
data/
└── transition1x/
    ├── train_rpsb_all.pkl
    ├── valid_rpsb_all.pkl
    └── test.pkl                 # optional; used only by test-specific workflows
```

`reactot/data` is a relative symbolic link to the repository-level `data/` directory. Data files are ignored by Git.
You can instead set `DATA_DIR` when using the canonical training entry points.

## Training

Run the canonical full configuration with a fixed seed:

```bash
SEED=42 USE_BC_EDGE=1 USE_BC_ATTN=1 BC_VARIANT=full \
  python -m reactot.trainer.train_rpsb_bc_canonical
```

The main ablations use the same entry point:

```bash
SEED=42 USE_BC_EDGE=1 USE_BC_ATTN=0 BC_VARIANT=edgeonly \
  python -m reactot.trainer.train_rpsb_bc_canonical

SEED=42 USE_BC_EDGE=0 USE_BC_ATTN=1 BC_VARIANT=attnonly \
  python -m reactot.trainer.train_rpsb_bc_canonical
```

Run the matched baseline with:

```bash
SEED=42 python -m reactot.trainer.train_rpsb_baseline
```

Cluster and sharded-evaluation helpers are in `scripts/`. They resolve the repository root automatically; optional
locations can be overridden with `PROJECT_ROOT`, `CODE_DIR`, `DATA_DIR`, and `EVAL_OUTPUT_ROOT`.

## Evaluation

Evaluate one checkpoint with the protocol used for the table:

```bash
python evaluation.py \
  --checkpoint PATH_TO_CHECKPOINT \
  --data-dir data/transition1x \
  --solver ode \
  --nfe 100
```

For sharded multi-GPU evaluation, use `scripts/eval_ckpt_4gpu.sh`; the script merges per-shard RMSDs into one summary.

## Tests

The CPU-only unit tests cover the four bond-change labels and inter-fragment edge handling:

```bash
pytest -q
```

Training and full evaluation additionally require Transition1x and a CUDA-capable environment. The reported runs use
deterministic data seeding, but GPU kernels and distributed execution can still introduce small numerical variation.

## Repository layout

```text
reactot/model/                 LEFTNet and EGNN architectures
reactot/utils/bond_change.py   bond-change encoding
reactot/dynamics/              transport and diffusion dynamics
reactot/diffusion/             sampling processes and schedules
reactot/dataset/               dataset adapters
reactot/trainer/               training entry points
reactot/evaluate/              evaluation utilities
scripts/                       cluster and sharded-evaluation helpers
analysis/                      analysis code and compact derived artifacts
results/                       committed summaries and figures
tests/                         CPU-only regression tests
```

## Attribution and license

ReactBC is a research fork of React-OT by Duan et al. Please cite the original React-OT work when using the inherited
model and training code. ReactBC-specific changes are identified in this repository's history and source comments.

The repository is distributed under the inherited
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](LICENSE). In particular, commercial
use is not granted by this license.
