"""
Quick Bond-Change React-OT Evaluation (CPU-friendly)
Evaluates only the first N batches to get a fast estimate.
Usage: python evaluate_quick.py <checkpoint_path> [num_batches]
"""
import sys
import os
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from pytorch_lightning import seed_everything

from reactot.trainer.pl_trainer import SBModule
from reactot.dataset import ProcessedTS1x, DynamicBatchSampler

seed_everything(42, workers=True)

# ---- Args ----
ckpt_path = sys.argv[1]
max_batches = int(sys.argv[2]) if len(sys.argv) > 2 else 5
print(f"Loading checkpoint: {ckpt_path}")
print(f"Quick eval: first {max_batches} batches only")

module = SBModule.load_from_checkpoint(ckpt_path, map_location="cpu")


# Inject sampling config (not saved in checkpoint)
class OPT:
    def __init__(self, solver="ddpm", method="midpoint", atol=1e-2, rtol=1e-2,
                 order=1, normalize=False, diz="linear"):
        self.solver = solver
        self.method = method
        self.atol = atol
        self.rtol = rtol
        self.order = order
        self.normalize = normalize
        self.diz = diz


module.ddpm.opt = OPT()
module.eval()

device = torch.device("cpu")
print(f"Model loaded on {device}")

# ---- Load data ----
training_config = module.training_config.copy()
training_config["reflection"] = False
training_config["swapping_react_prod"] = False
training_config["num_workers"] = 0  # avoid multiprocessing overhead on CPU

datadir = training_config["datadir"]
test_path = Path(datadir, "test_rpsb_all.pkl")
val_path = Path(datadir, "valid_rpsb_all.pkl")

data_path = test_path if test_path.exists() else val_path
split_name = "test" if test_path.exists() else "valid"
print(f"Evaluating on {split_name} set: {data_path}")

dataset = ProcessedTS1x(data_path, **training_config)

loader = DataLoader(
    dataset,
    batch_size=8,  # small batch for CPU
    shuffle=False,
    num_workers=0,
    collate_fn=dataset.collate_fn,
)

total_batches = len(loader)
eval_batches = min(max_batches, total_batches)
print(f"Dataset size: {len(dataset)}, Total batches: {total_batches}, Evaluating: {eval_batches}")

# ---- Evaluate ----
print("=== Running quick evaluation (RMSD) ===")
all_rmsds = []

with torch.no_grad():
    for i, batch in enumerate(loader):
        if i >= eval_batches:
            break
        print(f"batch #{i+1} / {eval_batches} ...", flush=True)
        try:
            res, _rmsds = module.eval_sample_batch(
                batch, return_rmsd=True, batch_idx=i,
                write_xyz=False,
            )
            all_rmsds.extend(_rmsds)
            print(f"  -> {len(_rmsds)} samples, mean RMSD: {np.mean(_rmsds):.4f}", flush=True)
        except Exception as e:
            print(f"  -> Error in batch {i}: {e}", flush=True)
            continue

# ---- Report ----
if all_rmsds:
    rmsds = np.array(all_rmsds)
    print("\n" + "=" * 50)
    print(f"Checkpoint: {ckpt_path}")
    print(f"Split:      {split_name} (quick: {eval_batches}/{total_batches} batches)")
    print(f"Samples:    {len(rmsds)}")
    print("=" * 50)
    print(f"RMSD Mean:   {np.mean(rmsds):.4f}")
    print(f"RMSD Median: {np.median(rmsds):.4f}")
    print(f"RMSD Std:    {np.std(rmsds):.4f}")
    print(f"< 0.1 A:     {(rmsds < 0.1).mean() * 100:.1f}%")
    print(f"< 0.3 A:     {(rmsds < 0.3).mean() * 100:.1f}%")
    print(f"< 0.5 A:     {(rmsds < 0.5).mean() * 100:.1f}%")
    print("=" * 50)
else:
    print("No results collected.")
