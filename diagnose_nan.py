"""Diagnose NaN source in ReactBC forward pass.
Hooks into the LEFTNet layers to identify exactly where NaN first appears.
"""
import sys
import torch
import torch.nn as nn
from pathlib import Path
from pytorch_lightning import seed_everything
from reactot.trainer.pl_trainer import SBModule
from reactot.dataset import ProcessedTS1x
from torch.utils.data import DataLoader

seed_everything(42, workers=True)

ckpt_path = sys.argv[1]
module = SBModule.load_from_checkpoint(ckpt_path, map_location="cpu")

class OPT:
    def __init__(self):
        self.solver = "ddpm"
        self.method = "midpoint"
        self.atol = 1e-2
        self.rtol = 1e-2
        self.order = 1
        self.normalize = False
        self.diz = "linear"

module.ddpm.opt = OPT()
module.eval()

training_config = module.training_config.copy()
training_config["reflection"] = False
training_config["swapping_react_prod"] = False
training_config["num_workers"] = 0

datadir = training_config["datadir"]
val_path = Path(datadir, "valid_rpsb_all.pkl")
dataset = ProcessedTS1x(val_path, **training_config)
loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

# Register hooks on all layers to detect NaN
nan_report = []

def make_hook(name):
    def hook(module, input, output):
        if isinstance(output, tuple):
            for i, o in enumerate(output):
                if isinstance(o, torch.Tensor) and torch.isnan(o).any():
                    nan_count = torch.isnan(o).sum().item()
                    total = o.numel()
                    nan_report.append(f"  NaN in {name} output[{i}]: {nan_count}/{total} ({nan_count/total*100:.2f}%)")
                    nan_report.append(f"    shape={o.shape}, min={o[~torch.isnan(o)].min():.4f}, max={o[~torch.isnan(o)].max():.4f}" if (~torch.isnan(o)).any() else f"    ALL NaN")
        elif isinstance(output, torch.Tensor) and torch.isnan(output).any():
            nan_count = torch.isnan(output).sum().item()
            total = output.numel()
            nan_report.append(f"  NaN in {name}: {nan_count}/{total} ({nan_count/total*100:.2f}%)")
    return hook

leftnet = module.ddpm.dynamics.model
for name, mod in leftnet.named_modules():
    if name:  # skip root
        mod.register_forward_hook(make_hook(name))

# Also hook on the dynamics module
dynamics = module.ddpm.dynamics
for name, mod in dynamics.named_modules():
    if name and not name.startswith("model"):
        mod.register_forward_hook(make_hook(f"dynamics.{name}"))

print("Running eval on first batch...")
batch = next(iter(loader))

with torch.no_grad():
    try:
        res, rmsds = module.eval_sample_batch(
            batch, return_rmsd=True, batch_idx=0, write_xyz=False,
        )
        print(f"Batch completed. RMSD: mean={sum(rmsds)/len(rmsds):.4f}")
    except Exception as e:
        print(f"Error during eval: {e}")

if nan_report:
    print(f"\n{'='*60}")
    print(f"NaN DETECTED in {len(nan_report)} locations:")
    print(f"{'='*60}")
    # Deduplicate and show first occurrence of each location
    seen = set()
    for line in nan_report:
        loc = line.split(":")[0].strip() if "NaN in" in line else None
        if loc and loc not in seen:
            seen.add(loc)
            print(line)
    print(f"\nTotal unique NaN locations: {len(seen)}")
else:
    print("\nNo NaN detected in any layer.")
