"""Failure mode analysis (Exp 3 in PLAN.md).

Slices the 1073 Transition1x test reactions along chemistry-relevant axes
and reports per-bucket RMSD for vanilla React-OT vs ReactBC.

Axes:
  1. n_bond_changes  -- number of bonds that break or form between R and P
  2. n_atoms         -- molecular size
  3. per-reaction delta (improvement / regression)

Inputs (relative to react-ot-base/):
  data/transition1x/valid_rpsb_all.pkl              -- test set (n=1073)
  eval_output/Repro_vanilla/rmsds.npy               -- 1073 per-reaction RMSDs
  eval_output/ReactBC_Original_8gpu/rmsds_merged.npy -- 1073 per-reaction RMSDs

Outputs (under react-ot-base/analysis/):
  failure_modes.json            -- all per-bucket statistics
  per_bin_rmsd_bondchanges.png  -- bar chart by n_bond_changes
  per_bin_rmsd_atoms.png        -- bar chart by atom-count bucket
  improvement_distribution.png  -- ReactBC vs vanilla scatter + delta histogram

Assumes dataset[i] corresponds to rmsds[i] (eval uses shuffle=False, plain
dataloader after disabling the node^2 sampler — see eval_shard_ode.py).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reactot.dataset.transition1x import ProcessedTS1x
from reactot.utils.bond_change import BOND_THRESHOLDS


CODE_DIR = Path(__file__).resolve().parent.parent
DATA_PKL = CODE_DIR / "data/transition1x/valid_rpsb_all.pkl"
VANILLA_RMSD = CODE_DIR / "eval_output/Repro_vanilla/rmsds.npy"
REACTBC_RMSD = CODE_DIR / "eval_output/ReactBC_Original_8gpu/rmsds_merged.npy"
OUT_DIR = CODE_DIR / "analysis"
OUT_DIR.mkdir(exist_ok=True)


def count_bond_changes(pos_r: torch.Tensor,
                       pos_p: torch.Tensor,
                       atom_type_idx: torch.Tensor) -> tuple:
    """Compare R/P adjacency using element-pair distance thresholds.

    Returns (n_breaking, n_forming, n_unchanged_bonds) where each is
    an int count over unordered atom pairs (i<j).
    """
    n = pos_r.shape[0]
    if n < 2:
        return 0, 0, 0
    iu = torch.triu_indices(n, n, offset=1)
    i, j = iu[0], iu[1]
    r_dist = (pos_r[i] - pos_r[j]).norm(dim=-1)
    p_dist = (pos_p[i] - pos_p[j]).norm(dim=-1)
    thr = BOND_THRESHOLDS[atom_type_idx[i], atom_type_idx[j]]
    r_bonded = (r_dist < thr)
    p_bonded = (p_dist < thr)
    n_breaking = int((r_bonded & ~p_bonded).sum())
    n_forming = int((~r_bonded & p_bonded).sum())
    n_unchanged = int((r_bonded & p_bonded).sum())
    return n_breaking, n_forming, n_unchanged


def bucket_bondchange(n_changes: int) -> str:
    if n_changes <= 1:
        return "1"
    if n_changes == 2:
        return "2"
    return "3+"


def bucket_size(n_atoms: int) -> str:
    if n_atoms <= 10:
        return "<=10"
    if n_atoms <= 15:
        return "11-15"
    return "16+"


def summarize(rmsds: np.ndarray) -> dict:
    rmsds = rmsds[np.isfinite(rmsds)]
    if rmsds.size == 0:
        return dict(n=0, mean=None, median=None,
                    lt_0_10=None, lt_0_20=None)
    return dict(
        n=int(rmsds.size),
        mean=float(rmsds.mean()),
        median=float(np.median(rmsds)),
        lt_0_10=float((rmsds < 0.10).mean()),
        lt_0_20=float((rmsds < 0.20).mean()),
    )


def main():
    ds = ProcessedTS1x(
        npz_path=str(DATA_PKL),
        center=True, pad_fragments=0, device="cpu",
        zero_charge=False, remove_h=False,
        single_frag_only=False, swapping_react_prod=False,
        use_by_ind=True,
    )
    n = len(ds)
    print(f"dataset size: {n}")

    rmsd_v = np.load(VANILLA_RMSD)
    rmsd_b = np.load(REACTBC_RMSD)
    assert rmsd_v.shape == (n,), f"vanilla shape {rmsd_v.shape} != ({n},)"
    assert rmsd_b.shape == (n,), f"reactbc shape {rmsd_b.shape} != ({n},)"

    n_atoms_arr = np.zeros(n, dtype=np.int64)
    n_changes_arr = np.zeros(n, dtype=np.int64)
    n_breaking_arr = np.zeros(n, dtype=np.int64)
    n_forming_arr = np.zeros(n, dtype=np.int64)

    for i in range(n):
        s = ds[i]
        pos_r = s["pos_0"].float()
        pos_p = s["pos_2"].float()
        atom_type_idx = s["one_hot_0"].long().argmax(dim=-1)
        n_atoms_arr[i] = int(s["size_0"])
        nb, nf, _ = count_bond_changes(pos_r, pos_p, atom_type_idx)
        n_breaking_arr[i] = nb
        n_forming_arr[i] = nf
        n_changes_arr[i] = nb + nf

    print(f"bond-change stats: mean={n_changes_arr.mean():.2f} "
          f"min={n_changes_arr.min()} max={n_changes_arr.max()}")
    print(f"atom count stats:  mean={n_atoms_arr.mean():.2f} "
          f"min={n_atoms_arr.min()} max={n_atoms_arr.max()}")

    n_changes_buckets = ["1", "2", "3+"]
    size_buckets = ["<=10", "11-15", "16+"]

    bc_idx = {b: np.where(np.array(
        [bucket_bondchange(int(c)) for c in n_changes_arr]) == b)[0]
              for b in n_changes_buckets}
    sz_idx = {b: np.where(np.array(
        [bucket_size(int(a)) for a in n_atoms_arr]) == b)[0]
              for b in size_buckets}

    results = {
        "n_total": int(n),
        "by_bond_change": {},
        "by_size": {},
        "deltas": {},
    }
    for b in n_changes_buckets:
        idx = bc_idx[b]
        results["by_bond_change"][b] = {
            "count": int(idx.size),
            "vanilla": summarize(rmsd_v[idx]),
            "reactbc": summarize(rmsd_b[idx]),
            "delta_mean": float(rmsd_v[idx].mean() - rmsd_b[idx].mean())
                          if idx.size else None,
        }
    for b in size_buckets:
        idx = sz_idx[b]
        results["by_size"][b] = {
            "count": int(idx.size),
            "vanilla": summarize(rmsd_v[idx]),
            "reactbc": summarize(rmsd_b[idx]),
            "delta_mean": float(rmsd_v[idx].mean() - rmsd_b[idx].mean())
                          if idx.size else None,
        }

    delta = rmsd_v - rmsd_b
    results["deltas"] = {
        "improved": int((delta > 0).sum()),
        "regressed": int((delta < 0).sum()),
        "unchanged": int((delta == 0).sum()),
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "p25_delta": float(np.percentile(delta, 25)),
        "p75_delta": float(np.percentile(delta, 75)),
        "p10_delta": float(np.percentile(delta, 10)),
        "p90_delta": float(np.percentile(delta, 90)),
    }

    out_json = OUT_DIR / "failure_modes.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_json}")

    np.savez(
        OUT_DIR / "failure_modes_arrays.npz",
        rmsd_vanilla=rmsd_v, rmsd_reactbc=rmsd_b,
        n_atoms=n_atoms_arr, n_bond_changes=n_changes_arr,
        n_breaking=n_breaking_arr, n_forming=n_forming_arr,
    )
    print(f"wrote {OUT_DIR/'failure_modes_arrays.npz'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping figures")
        return

    def bar_plot(buckets, labels, fname, title):
        x = np.arange(len(buckets))
        w = 0.35
        v_means = [results[labels[0]][b]["vanilla"]["mean"] for b in buckets]
        b_means = [results[labels[0]][b]["reactbc"]["mean"] for b in buckets]
        counts = [results[labels[0]][b]["count"] for b in buckets]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(x - w/2, v_means, w, label="vanilla",
               color="#888", edgecolor="black")
        ax.bar(x + w/2, b_means, w, label="ReactBC",
               color="#3a7", edgecolor="black")
        for xi, c in zip(x, counts):
            ax.text(xi, 0.005, f"n={c}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b}" for b in buckets])
        ax.set_ylabel("Mean RMSD (Å)")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        plt.savefig(OUT_DIR / fname, dpi=150)
        plt.close()
        print(f"wrote {OUT_DIR/fname}")

    bar_plot(n_changes_buckets, ["by_bond_change"],
             "per_bin_rmsd_bondchanges.png",
             "Per-reaction RMSD by # bond changes (R→P)")
    bar_plot(size_buckets, ["by_size"],
             "per_bin_rmsd_atoms.png",
             "Per-reaction RMSD by molecular size")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.scatter(rmsd_v, rmsd_b, s=8, alpha=0.5)
    lo = min(rmsd_v.min(), rmsd_b.min())
    hi = max(rmsd_v.max(), rmsd_b.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("vanilla RMSD (Å)")
    ax.set_ylabel("ReactBC RMSD (Å)")
    ax.set_title(f"Per-reaction comparison (n={n})")
    ax.grid(linestyle=":", alpha=0.5)

    ax = axes[1]
    ax.hist(delta, bins=60, color="#3a7", edgecolor="black", alpha=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("delta = vanilla − ReactBC RMSD (Å)")
    ax.set_ylabel("count")
    ax.set_title(
        f"ReactBC improves on {(delta>0).sum()}/{n} "
        f"({(delta>0).mean()*100:.1f}%)"
    )
    ax.grid(linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "improvement_distribution.png", dpi=150)
    plt.close()
    print(f"wrote {OUT_DIR/'improvement_distribution.png'}")


if __name__ == "__main__":
    main()
