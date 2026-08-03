"""Sharded React-OT eval (ODE solver) — mirrors reproduce_baseline.py path.

Strategy: use model.setup() + model.val_dataloader() like the known-good
script, then process only batches matching this shard (batch_idx % N == idx).
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from pathlib import Path
from pytorch_lightning import seed_everything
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
    p.add_argument("ckpt")
    p.add_argument("out_root")
    p.add_argument("--nfe", type=int, default=100)
    p.add_argument("--bz", type=int, default=72)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data/transition1x"))
    args = p.parse_args()

    SHARD_IDX = int(os.environ.get("SHARD_IDX", "0"))
    NUM_SHARDS = int(os.environ.get("NUM_SHARDS", "1"))
    assert 0 <= SHARD_IDX < NUM_SHARDS

    seed_everything(args.seed, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[shard {SHARD_IDX}/{NUM_SHARDS}] device={device} ckpt={args.ckpt}", flush=True)

    t0 = time.time()
    model = SBModule.load_from_checkpoint(args.ckpt, map_location=device).eval().to(device)
    print(f"[shard {SHARD_IDX}] load done {time.time()-t0:.1f}s", flush=True)

    model.training_config["use_sampler"] = False
    model.training_config["swapping_react_prod"] = False
    model.training_config["reflection"] = False
    model.training_config["datadir"] = args.data_dir
    model.setup(stage="fit", device=device, swapping_react_prod=False)
    model.nfe = args.nfe
    model.ddpm.opt = OPT()

    loader = model.val_dataloader(bz=args.bz, shuffle=False)
    total_batches = len(loader)
    my_batches = [i for i in range(total_batches) if i % NUM_SHARDS == SHARD_IDX]
    print(f"[shard {SHARD_IDX}] total_batches={total_batches} my_batches={my_batches} nfe={args.nfe}", flush=True)

    out_dir = Path(args.out_root) / f"shard{SHARD_IDX}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rmsds = []
    batch_indices_done = []
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi % NUM_SHARDS != SHARD_IDX:
                continue
            batch = move_to_device(batch, device)
            _, rmsds = model.eval_sample_batch(
                batch,
                return_rmsd=True,
                write_xyz=False,
                batch_idx=bi,
                bz=args.bz,
            )
            all_rmsds.extend(rmsds)
            batch_indices_done.append(bi)
            print(f"[shard {SHARD_IDX}] batch {bi}/{total_batches-1} n={len(rmsds)} mean={np.mean(rmsds):.4f}",
                  flush=True)
    dt = time.time() - t0

    rmsds = np.asarray(all_rmsds)
    np.save(out_dir / "rmsds.npy", rmsds)
    np.save(out_dir / "batch_indices.npy", np.array(batch_indices_done, dtype=np.int64))

    summary = {
        "shard_idx": SHARD_IDX,
        "num_shards": NUM_SHARDS,
        "ckpt": args.ckpt,
        "nfe": args.nfe,
        "bz": args.bz,
        "seed": args.seed,
        "n_samples": int(len(rmsds)),
        "mean": float(rmsds.mean()) if len(rmsds) else 0.0,
        "median": float(np.median(rmsds)) if len(rmsds) else 0.0,
        "std": float(rmsds.std()) if len(rmsds) else 0.0,
        "wall_seconds": dt,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 60, flush=True)
    print(
        f"[shard {SHARD_IDX}] DONE n={len(rmsds)} mean={summary['mean']:.4f} median={summary['median']:.4f} time={dt:.1f}s",
        flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
