"""Compare cached vs reproduced evals."""
import os, glob
from pathlib import Path
import numpy as np

ROOT = "eval_output"

def load(name):
    p = Path(ROOT) / name / "rmsds.npy"
    if not p.exists(): return None
    return np.load(p)

def fmt(r):
    n = len(r); m = r.mean(); md = np.median(r)
    p1 = (r<0.1).mean()*100; p2 = (r<0.2).mean()*100
    return f"n={n:4d}  mean={m:.4f}  med={md:.4f}  <0.1={p1:5.1f}%  <0.2={p2:5.1f}%"

def concat_shards(prefix):
    files = sorted(glob.glob(f"{ROOT}/{prefix}_shard*/rmsds.npy"))
    if not files: return None
    return np.concatenate([np.load(f) for f in files])

cached_base = load("Baseline_ReactOT")
cached_bc   = load("ReactBC")
repro_base  = load("Repro_vanilla")
repro_bc    = load("Repro_nebci")
repro_rA    = load("Repro_routeA_ep99")
routeA      = concat_shards("leftnet-bc-routeA-ftbase-s42-02fff48ec9fe")
routeB      = concat_shards("leftnet-bc-routeB-ftbase-s42-a89c526c1bf9")

print("=" * 92)
print("Run                                | stats")
print("-" * 92)
rows = [
    ("CACHED Baseline_ReactOT (partial)",  cached_base),
    ("CACHED ReactBC          (partial)",  cached_bc),
    ("REPRO  Baseline (vanilla,ep199)",    repro_base),
    ("REPRO  ReactBC  (NEBCI+BCE,ep199)",  repro_bc),
    ("REPRO  RouteA  (bc-ftbase,ep99)",    repro_rA),
    ("Route-A ftbase s42 ep99 (shards)",   routeA),
    ("Route-B ftbase s42 ep99 (shards)",   routeB),
]
for label, r in rows:
    if r is None:
        print(f"{label:<37s} | (not found)")
    else:
        print(f"{label:<37s} | {fmt(r)}")
print("=" * 92)

if repro_base is not None and repro_bc is not None:
    print()
    print("APPLES-TO-APPLES on FULL val (n=1073), nfe=100, ode-midpoint, seed=42:")
    sb_m, sn_m = repro_base.mean(), repro_bc.mean()
    sb_md, sn_md = np.median(repro_base), np.median(repro_bc)
    sb_p1, sn_p1 = (repro_base<0.1).mean()*100, (repro_bc<0.1).mean()*100
    print(f"  mean   : {sb_m:.4f} -> {sn_m:.4f}  ({(sn_m-sb_m)/sb_m*100:+.1f}%)")
    print(f"  median : {sb_md:.4f} -> {sn_md:.4f}  ({(sn_md-sb_md)/sb_md*100:+.1f}%)")
    print(f"  <0.1   : {sb_p1:.1f}% -> {sn_p1:.1f}%  ({sn_p1-sb_p1:+.1f}pp)")

    # Paired Wilcoxon-style test info (same data order, same seed)
    from scipy.stats import wilcoxon, ttest_rel
    if len(repro_base) == len(repro_bc):
        w_stat, w_p = wilcoxon(repro_base, repro_bc)
        t_stat, t_p = ttest_rel(repro_base, repro_bc)
        print(f"  paired Wilcoxon : W={w_stat:.1f}  p={w_p:.2e}")
        print(f"  paired t-test   : t={t_stat:.2f}  p={t_p:.2e}")
        diff = repro_base - repro_bc
        win = (diff > 0).mean() * 100
        print(f"  ReactBC < Baseline on {win:.1f}% of reactions")
