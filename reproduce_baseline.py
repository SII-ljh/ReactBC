"""Reproduce React-OT baseline: full val-set inference with fixed seed."""
import argparse, sys, time, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import seed_everything
from tqdm import tqdm
from reactot.trainer.pl_trainer import SBModule


class OPT:
    solver = "ode"
    method = "midpoint"
    atol = 1e-2
    rtol = 1e-2
    order = 1
    normalize = False
    diz = "linear"


def move_to_device(obj, dev):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: move_to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(x, dev) for x in obj)
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--nfe", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=72)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="eval_output/Baseline_Repro/rmsds.npy")
    p.add_argument("--label", default="Baseline_Repro")
    args = p.parse_args()

    seed_everything(args.seed, workers=True)
    device = "cuda"

    print(f"[load] {args.checkpoint}")
    t0 = time.time()
    model = SBModule.load_from_checkpoint(args.checkpoint, map_location=device).eval().to(device)
    print(f"[load] done in {time.time()-t0:.1f}s")

    model.training_config["use_sampler"] = False
    model.training_config["swapping_react_prod"] = False
    model.training_config["reflection"] = False
    model.training_config["datadir"] = "./reactot/data/transition1x"
    model.setup(stage="fit", device=device, swapping_react_prod=False)

    model.nfe = args.nfe
    model.ddpm.opt = OPT()

    loader = model.val_dataloader(bz=args.batch_size, shuffle=False)
    print(f"[loader] {len(loader)} batches, bz={args.batch_size}, nfe={args.nfe}")

    all_rmsds = []
    t0 = time.time()
    for ii, batch in tqdm(enumerate(loader), total=len(loader)):
        batch = move_to_device(batch, device)
        with torch.no_grad():
            res, _rmsds = model.eval_sample_batch(
                batch, return_rmsd=True, write_xyz=False,
                batch_idx=ii, bz=args.batch_size,
            )
        all_rmsds.extend(_rmsds)
        print(f"  batch #{ii}/{len(loader)} -> {len(_rmsds)} samples, batch mean = {np.mean(_rmsds):.4f}")
    dt = time.time() - t0
    rmsds = np.asarray(all_rmsds)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, rmsds)

    summary = {
        "label": args.label, "ckpt": args.checkpoint, "nfe": args.nfe,
        "bz": args.batch_size, "seed": args.seed, "n": int(len(rmsds)),
        "mean": float(rmsds.mean()), "median": float(np.median(rmsds)),
        "std": float(rmsds.std()), "min": float(rmsds.min()), "max": float(rmsds.max()),
        "lt_0.05": float((rmsds<0.05).mean()), "lt_0.1": float((rmsds<0.1).mean()),
        "lt_0.2":  float((rmsds<0.2).mean()),  "lt_0.3": float((rmsds<0.3).mean()),
        "lt_0.5":  float((rmsds<0.5).mean()),
        "p25": float(np.percentile(rmsds, 25)),
        "p75": float(np.percentile(rmsds, 75)),
        "p90": float(np.percentile(rmsds, 90)),
        "p95": float(np.percentile(rmsds, 95)),
        "wall_seconds": dt,
    }
    with open(out.parent / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print("="*60)
    print(f"[{args.label}] FINAL  (ckpt: {Path(args.checkpoint).parent.name})")
    print("="*60)
    for k,v in summary.items():
        if isinstance(v, float): print(f"  {k:>14s} = {v:.4f}")
        else:                    print(f"  {k:>14s} = {v}")
    print("="*60)


if __name__ == "__main__":
    main()
