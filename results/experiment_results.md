# ReactBC experiment record

This document describes the compact evaluation artifacts committed to `results/eval_output/`. It is intended to make
the headline numbers in the repository traceable without distributing Transition1x or model checkpoints.

## Experimental setup

### Model

| Configuration | React-OT baseline | ReactBC |
| --- | ---: | ---: |
| Backbone | LEFTNet | LEFTNet |
| Hidden channels | 196 | 196 |
| Message-passing layers | 6 | 6 |
| Radial basis functions | 96 | 96 |
| Interaction cutoff | 10 Å | 10 Å |
| Bond-change labels | none | 4 labels, 32-dimensional embedding |
| Parameters | 10,644,747 | 10,834,351 |

ReactBC adds 189,604 parameters (1.78%). The edge and attention pathways are controlled independently by
`USE_BC_EDGE` and `USE_BC_ATTN`.

### Training

The baseline and ablation checkpoints were trained from random initialization for 200 epochs. The canonical settings
are recorded directly in `reactot/trainer/train_rpsb_bc_canonical.py` and
`reactot/trainer/train_rpsb_baseline.py`:

- AdamW, learning rate `1e-4`, betas `(0.9, 0.999)`, AMSGrad enabled;
- exponential moving average with decay `0.999`;
- bfloat16 training;
- dynamic `node^2` sampling with `max_num=24000`;
- 200 training batches and 20 validation batches per epoch;
- Schrödinger Bridge schedule with 3,000 time steps and `beta_max=0.3`.

### Evaluation

All committed rows contain 1,073 reactions from the held-out Transition1x validation split. Evaluation uses ODE
midpoint sampling, NFE=100, batch size 72, and evaluation seed 42. RMSD is reported in angstroms.

## Results

| Model | Training seed | Mean | Median | Std. dev. | < 0.05 Å | < 0.10 Å | < 0.20 Å | < 0.30 Å |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| React-OT baseline | 42 | 0.1800 | 0.1524 | 0.1231 | 10.0% | 29.7% | 64.4% | 84.7% |
| ReactBC, attention only | 42 | 0.1761 | 0.1496 | 0.1211 | 11.1% | 30.4% | 66.4% | 85.2% |
| ReactBC, edge only | 42 | 0.1606 | 0.1314 | 0.1160 | 12.5% | 34.5% | 73.0% | 88.3% |
| ReactBC, full | 44 | 0.1603 | 0.1307 | 0.1161 | 12.6% | 34.3% | 72.9% | 88.6% |

Source artifacts:

- baseline: `results/eval_output/Repro_vanilla/summary.json`;
- attention only: `results/eval_output/perlayer_attnonly/summary_merged.json`;
- edge only: `results/eval_output/perlayer_edgeonly/summary_merged.json`;
- full: `results/eval_output/perlayer_seed44/summary_merged.json`.

The edge-only and full variants reduce mean RMSD by 10.8% and 11.0%, respectively, relative to the committed
baseline. The attention-only result is much closer to the baseline, indicating that most of the measured gain comes
from the edge-feature pathway.

## Scope and limitations

- The repository does not distribute the training data or checkpoint weights, so the JSON summaries support result
  auditing but are not a substitute for rerunning inference.
- The table contains one training seed per row. Differences between variants should not be interpreted as a
  multi-seed uncertainty estimate.
- The full row uses training seed 44, while inference sampling uses seed 42 for every row.
- The reported metrics are for the held-out validation split and should not be described as an external benchmark.
- Absolute cluster paths have been removed from the public artifacts; checkpoint fields are stable run identifiers.
