"""Sharded evaluation: processes 1 / NUM_SHARDS of the test set on this GPU.

Usage:
  SHARD_IDX=0 NUM_SHARDS=4 CUDA_VISIBLE_DEVICES=0 \
      python eval_shard.py <ckpt_path>

This script mirrors the manual-batch-move pattern from evaluate_compare.sh
(which is known to work end-to-end), not the eval_rmsd path from
evaluate_bc.py (which does not move batches to the model's device on this
codebase version).

Writes:
  eval_output/<ckpt_dirname>_shard<IDX>/rmsds.npy
  eval_output/<ckpt_dirname>_shard<IDX>/gen_xyz/
  eval_output/<ckpt_dirname>_shard<IDX>/ref_xyz/
"""
import os
import sys
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from pytorch_lightning import seed_everything

from reactot.trainer.pl_trainer import SBModule
from reactot.dataset import ProcessedTS1x

seed_everything(42, workers=True)

ckpt_path = sys.argv[1]
SHARD_IDX = int(os.environ.get("SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("NUM_SHARDS", "1"))

assert 0 <= SHARD_IDX < NUM_SHARDS, f"Bad shard config: {SHARD_IDX} / {NUM_SHARDS}"

print(f"[shard {SHARD_IDX+1}/{NUM_SHARDS}] Loading: {ckpt_path}", flush=True)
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
module = module.to(device)
print(f"[shard {SHARD_IDX}] device: {device}", flush=True)


def move_to_device(obj, dev):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: move_to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(x, dev) for x in obj)
    return obj


# --- Full dataset ---
tc = module.training_config.copy()
tc["reflection"] = False
tc["swapping_react_prod"] = False
datadir = tc["datadir"]
test_p = Path(datadir, "test_rpsb_all.pkl")
val_p = Path(datadir, "valid_rpsb_all.pkl")
data_path = test_p if test_p.exists() else val_p
split_name = "test" if test_p.exists() else "valid"
print(f"[shard {SHARD_IDX}] data: {data_path} (split={split_name})", flush=True)

full_dataset = ProcessedTS1x(data_path, **tc)
n_total = len(full_dataset)
print(f"[shard {SHARD_IDX}] full set: {n_total} samples", flush=True)

# Interleaved sharding (balanced reaction-size distribution).
indices = list(range(SHARD_IDX, n_total, NUM_SHARDS))
shard_ds = Subset(full_dataset, indices)
print(f"[shard {SHARD_IDX}] this shard: {len(shard_ds)} samples", flush=True)

loader = DataLoader(
    shard_ds,
    batch_size=tc["bz"],
    shuffle=False,
    num_workers=tc.get("num_workers", 0),
    collate_fn=full_dataset.collate_fn,
)
print(f"[shard {SHARD_IDX}] batches: {len(loader)}", flush=True)

# --- Output dirs ---
ckpt_dirname = os.path.basename(os.path.dirname(ckpt_path))
out_dir = os.path.join("eval_output", f"{ckpt_dirname}_shard{SHARD_IDX}")
gen_dir = os.path.join(out_dir, "gen_xyz")
ref_dir = os.path.join(out_dir, "ref_xyz")
os.makedirs(gen_dir, exist_ok=True)
os.makedirs(ref_dir, exist_ok=True)

print(f"[shard {SHARD_IDX}] === running (manual batch loop) ===", flush=True)
all_rmsds = []
with torch.no_grad():
    for batch_idx, batch in enumerate(loader):
        batch = move_to_device(batch, device)
        # eval_sample_batch is the underlying primitive used by eval_rmsd;
        # calling it directly so we control the device transfer.
        res, _rmsds = module.eval_sample_batch(
            batch,
            return_rmsd=True,
            write_xyz=True,
            batch_idx=batch_idx,
            localpath=gen_dir + "/",
            refpath=ref_dir + "/",
        )
        all_rmsds.extend(_rmsds)
        print(f"[shard {SHARD_IDX}] batch {batch_idx+1}/{len(loader)} "
              f"-> {len(_rmsds)} samples, mean RMSD: {np.mean(_rmsds):.4f}",
              flush=True)

rmsds = np.array(all_rmsds)
np.save(os.path.join(out_dir, "rmsds.npy"), rmsds)
np.save(os.path.join(out_dir, "indices.npy"),
        np.array(indices[:len(rmsds)], dtype=np.int64))

print("=" * 60, flush=True)
print(f"[shard {SHARD_IDX}] DONE  samples={len(rmsds)}  "
      f"mean={rmsds.mean():.4f}  med={np.median(rmsds):.4f}", flush=True)
print("=" * 60, flush=True)
