#!/bin/bash
# ============================================================
# Full Evaluation: ReactBC-Max vs React-OT (Paper-Exact)
# Usage:
#   bash evaluate_compare.sh <ckpt_reactbc> <ckpt_baseline> [num_batches]
#   bash evaluate_compare.sh auto [num_batches]   # auto-find latest ckpts
# ============================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
CONDA_ROOT="${CONDA_ROOT:-$(conda info --base)}"

source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV_NAME:-reactot}"
cd "${CODE_DIR}"

export WANDB_MODE="offline"
export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"

if [ "${1:-auto}" = "auto" ]; then
    # Auto-find latest checkpoints
    CKPT_BC=$(find checkpoint/RPSB-FT-Schedule/ -path "*bc-max*" -name "*.ckpt" 2>/dev/null | sort -t= -k2 -n | tail -1)
    CKPT_BASE=$(find checkpoint/RPSB-FT-Schedule/ -path "*paper-exact*" -name "*.ckpt" 2>/dev/null | sort -t= -k2 -n | tail -1)
    NUM_BATCHES="${2:-all}"

    if [ -z "$CKPT_BC" ] || [ -z "$CKPT_BASE" ]; then
        echo "Could not auto-find checkpoints. Available runs:"
        ls -d checkpoint/RPSB-FT-Schedule/*/ 2>/dev/null
        echo ""
        echo "Usage: bash evaluate_compare.sh <ckpt_reactbc> <ckpt_baseline> [num_batches]"
        exit 1
    fi
else
    CKPT_BC="$1"
    CKPT_BASE="$2"
    NUM_BATCHES="${3:-all}"
fi

echo "=== Evaluation Setup ==="
echo "  ReactBC:  ${CKPT_BC}"
echo "  Baseline: ${CKPT_BASE}"
echo "  Batches:  ${NUM_BATCHES}"

python3 -u - "${CKPT_BC}" "${CKPT_BASE}" "${NUM_BATCHES}" << 'PYEOF'
"""Full comparative evaluation: ReactBC vs React-OT"""
import sys
import os
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from pytorch_lightning import seed_everything
from reactot.trainer.pl_trainer import SBModule
from reactot.dataset import ProcessedTS1x, DynamicBatchSampler
from tqdm import tqdm

seed_everything(42, workers=True)

ckpt_bc = sys.argv[1]
ckpt_base = sys.argv[2]
max_batches_arg = sys.argv[3]
max_batches = None if max_batches_arg == "all" else int(max_batches_arg)


class OPT:
    def __init__(self):
        self.solver = "ddpm"
        self.method = "midpoint"
        self.atol = 1e-2
        self.rtol = 1e-2
        self.order = 1
        self.normalize = False
        self.diz = "linear"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_to_device(obj, dev):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: move_to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(x, dev) for x in obj)
    return obj


def load_model(path):
    print(f"Loading: {path}")
    m = SBModule.load_from_checkpoint(path, map_location="cpu")
    m.ddpm.opt = OPT()
    m.eval()
    return m.to(device)


def build_loader(module):
    tc = module.training_config.copy()
    tc["reflection"] = False
    tc["swapping_react_prod"] = False
    datadir = tc["datadir"]
    test_p = Path(datadir, "test_rpsb_all.pkl")
    val_p = Path(datadir, "valid_rpsb_all.pkl")
    data_path = test_p if test_p.exists() else val_p
    split = "test" if test_p.exists() else "valid"
    dataset = ProcessedTS1x(data_path, **tc)
    if tc.get("use_sampler", False):
        sc = tc["sampler_config"].copy()
        sc["max_num"] = int(sc["max_num"] * 3)
        sampler = DynamicBatchSampler(dataset=dataset, max_batch=100, **sc)
        loader = DataLoader(dataset, batch_sampler=sampler,
                            num_workers=tc["num_workers"],
                            collate_fn=dataset.collate_fn)
    else:
        loader = DataLoader(dataset, batch_size=tc["bz"] * 4,
                            shuffle=False, num_workers=tc["num_workers"],
                            collate_fn=dataset.collate_fn)
    return loader, split, len(dataset)


def evaluate(module, loader, label, max_batches=None):
    total = len(loader) if max_batches is None else min(max_batches, len(loader))
    print(f"\n{'='*60}")
    print(f"Evaluating: {label}  ({total} batches)")
    print(f"{'='*60}")

    out_dir = os.path.join("eval_output", label.replace(" ", "_"))
    gen_dir = os.path.join(out_dir, "gen_xyz")
    ref_dir = os.path.join(out_dir, "ref_xyz")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)

    all_rmsds = []
    for ii, batch in tqdm(enumerate(loader), total=total):
        if max_batches is not None and ii >= max_batches:
            break
        print(f"batch #{ii} / {total}")
        batch = move_to_device(batch, device)
        with torch.no_grad():
            res, _rmsds = module.eval_sample_batch(
                batch, return_rmsd=True, write_xyz=True,
                batch_idx=ii, localpath=gen_dir + "/", refpath=ref_dir + "/",
            )
        all_rmsds.extend(_rmsds)
        print(f"  -> {len(_rmsds)} samples, mean RMSD: {np.mean(_rmsds):.4f}")

    rmsds = np.array(all_rmsds)
    np.save(os.path.join(out_dir, "rmsds.npy"), rmsds)
    return rmsds


# ---- Run ----
print(f"Device: {device}")
scope = "FULL" if max_batches is None else f"{max_batches} batches"
print(f"Scope:  {scope}")

model_bc = load_model(ckpt_bc)
loader_bc, split, n_data = build_loader(model_bc)
print(f"Split: {split}, Dataset: {n_data}, Batches: {len(loader_bc)}")
rmsds_bc = evaluate(model_bc, loader_bc, "ReactBC", max_batches)
del model_bc, loader_bc
torch.cuda.empty_cache() if torch.cuda.is_available() else None

model_base = load_model(ckpt_base)
loader_base, _, _ = build_loader(model_base)
print(f"Baseline batches: {len(loader_base)}")
rmsds_base = evaluate(model_base, loader_base, "ReactOT_Paper", max_batches)
del model_base, loader_base

# ---- Comparison ----
print("\n" + "=" * 65)
print("COMPARISON: ReactBC-Max vs React-OT (Paper-Exact)")
print(f"Split: {split} | Scope: {scope}")
print("=" * 65)
fmt = "{:<16s} {:>12s} {:>12s} {:>12s}"
print(fmt.format("Metric", "React-OT", "ReactBC", "Delta"))
print("-" * 55)

mean_b, mean_bc = np.mean(rmsds_base), np.mean(rmsds_bc)
med_b, med_bc = np.median(rmsds_base), np.median(rmsds_bc)
std_b, std_bc = np.std(rmsds_base), np.std(rmsds_bc)
r01_b, r01_bc = (rmsds_base < 0.1).mean()*100, (rmsds_bc < 0.1).mean()*100
r03_b, r03_bc = (rmsds_base < 0.3).mean()*100, (rmsds_bc < 0.3).mean()*100
r05_b, r05_bc = (rmsds_base < 0.5).mean()*100, (rmsds_bc < 0.5).mean()*100

def d(b, o, pct=False):
    diff = o - b
    return f"{diff:+.1f}pp" if pct else f"{diff/b*100:+.1f}%" if b else "N/A"

print(fmt.format("RMSD Mean",   f"{mean_b:.4f}A", f"{mean_bc:.4f}A", d(mean_b, mean_bc)))
print(fmt.format("RMSD Median", f"{med_b:.4f}A",  f"{med_bc:.4f}A",  d(med_b, med_bc)))
print(fmt.format("RMSD Std",    f"{std_b:.4f}",   f"{std_bc:.4f}",   d(std_b, std_bc)))
print(fmt.format("< 0.1 A",     f"{r01_b:.1f}%",  f"{r01_bc:.1f}%",  d(r01_b, r01_bc, True)))
print(fmt.format("< 0.3 A",     f"{r03_b:.1f}%",  f"{r03_bc:.1f}%",  d(r03_b, r03_bc, True)))
print(fmt.format("< 0.5 A",     f"{r05_b:.1f}%",  f"{r05_bc:.1f}%",  d(r05_b, r05_bc, True)))
print("=" * 65)
print(f"Samples: React-OT={len(rmsds_base)}, ReactBC={len(rmsds_bc)}")
print(f"Results saved to eval_output/")
PYEOF
