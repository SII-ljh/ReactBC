"""
Bond-Change React-OT Evaluation Script
Usage: python evaluate.py <checkpoint_path>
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

# ---- Load checkpoint ----
ckpt_path = sys.argv[1]
print(f"Loading checkpoint: {ckpt_path}")
module = SBModule.load_from_checkpoint(ckpt_path, map_location="cpu")

# Inject sampling config (set during training via ddpm.opt = opt, not saved in checkpoint)
class OPT:
    def __init__(self, solver="ddpm", method="midpoint", atol=1e-2, rtol=1e-2, order=1, normalize=False, diz="linear"):
        self.solver = solver
        self.method = method
        self.atol = atol
        self.rtol = rtol
        self.order = order
        self.normalize = normalize
        self.diz = diz

module.ddpm.opt = OPT()
module.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
module = module.to(device)
print(f"Model loaded on {device}")

# ---- Load test/validation data ----
training_config = module.training_config.copy()
training_config["reflection"] = False
training_config["swapping_react_prod"] = False

datadir = training_config["datadir"]
test_path = Path(datadir, "test_rpsb_all.pkl")
val_path = Path(datadir, "valid_rpsb_all.pkl")

if test_path.exists():
    data_path = test_path
    split_name = "test"
else:
    data_path = val_path
    split_name = "valid"
print(f"Evaluating on {split_name} set: {data_path}")

dataset = ProcessedTS1x(data_path, **training_config)

if training_config.get("use_sampler", False):
    sampler_config = training_config["sampler_config"].copy()
    sampler_config["max_num"] = int(sampler_config["max_num"] * 3)
    sampler = DynamicBatchSampler(dataset=dataset, max_batch=100, **sampler_config)
    loader = DataLoader(
        dataset, batch_sampler=sampler,
        num_workers=training_config["num_workers"],
        collate_fn=dataset.collate_fn,
    )
else:
    loader = DataLoader(
        dataset, batch_size=training_config["bz"] * 4,
        shuffle=False,
        num_workers=training_config["num_workers"],
        collate_fn=dataset.collate_fn,
    )

print(f"Dataset size: {len(dataset)}, Batches: {len(loader)}")

# ---- Evaluate ----
print("=== Running evaluation (RMSD) ===")
output_dir = os.path.join("eval_output", os.path.basename(os.path.dirname(ckpt_path)))
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "gen_xyz"), exist_ok=True)
os.makedirs(os.path.join(output_dir, "ref_xyz"), exist_ok=True)

with torch.no_grad():
    res, rmsds = module.eval_rmsd(
        loader,
        verbose=True,
        write_xyz=True,
        localpath=os.path.join(output_dir, "gen_xyz/"),
        refpath=os.path.join(output_dir, "ref_xyz/"),
    )

# ---- Report ----
rmsds = np.array(rmsds)
print("\n" + "=" * 50)
print(f"Checkpoint: {ckpt_path}")
print(f"Split:      {split_name}")
print(f"Samples:    {len(rmsds)}")
print("=" * 50)
print(f"RMSD Mean:   {np.mean(rmsds):.4f}")
print(f"RMSD Median: {np.median(rmsds):.4f}")
print(f"RMSD Std:    {np.std(rmsds):.4f}")
print(f"< 0.1:       {(rmsds < 0.1).mean() * 100:.1f}%")
print(f"< 0.3:       {(rmsds < 0.3).mean() * 100:.1f}%")
print(f"< 0.5:       {(rmsds < 0.5).mean() * 100:.1f}%")
print("=" * 50)

np.save(os.path.join(output_dir, "rmsds.npy"), rmsds)
print(f"Results saved to {output_dir}/")
