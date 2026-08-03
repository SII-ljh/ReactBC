#!/bin/bash
# Aggregate all eval_output/*/rmsds.npy files (including sharded results)
# into one comparison table. Sharded dirs are merged by stripping _shardN suffix.

set -e

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CODE_DIR="${CODE_DIR:-$PROJECT_ROOT}"
cd "$CODE_DIR"

CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
# shellcheck disable=SC1091
source "$CONDA_BASE/bin/activate" "${CONDA_ENV_NAME:-reactot}"

python3 - << 'PYEOF'
"""Aggregate all RMSD evaluations into one comparison table.

Handles three cases:
  1. eval_output/<name>/rmsds.npy            -> one row labelled <name>
  2. eval_output/<name>_shard0/rmsds.npy
     eval_output/<name>_shard1/rmsds.npy
     ...                                     -> merge into one row labelled <name>
  3. mix of both                              -> shows merged + per-shard counts
"""
import glob, os, re
from collections import defaultdict
import numpy as np

EVAL_DIR = "eval_output"
SHARD_RE = re.compile(r"^(.*)_shard(\d+)$")

# Group dirs by base name (strip _shardN suffix)
groups = defaultdict(list)  # base -> list of (shard_idx or None, dir)
for d in sorted(glob.glob(f"{EVAL_DIR}/*")):
    if not os.path.isdir(d):
        continue
    if not os.path.exists(os.path.join(d, "rmsds.npy")):
        continue
    name = os.path.basename(d)
    m = SHARD_RE.match(name)
    if m:
        groups[m.group(1)].append((int(m.group(2)), d))
    else:
        groups[name].append((None, d))


def label_of(name: str) -> str:
    n = name.lower()
    if "baseline" in n:
        return "Baseline (React-OT)"
    if "routea" in n:
        return "ReactBC RouteA (concat, FT)"
    if "routeb" in n:
        return "ReactBC RouteB (add, FT)"
    if name == "ReactBC":
        return "ReactBC (from scratch)"
    if "ts_guess_nebci" in n:
        return f"(legacy) {name}"
    return name


# Build rows
rows = []  # (label, n, mean, med, std, p01, p02, p03, shard_info)
for base, parts in groups.items():
    parts.sort(key=lambda x: (x[0] if x[0] is not None else -1))
    if any(s is not None for s, _ in parts):
        # sharded — concat
        all_rmsds = []
        n_shards = 0
        for sid, d in parts:
            if sid is None:
                continue  # ignore stray non-shard entry under same base
            all_rmsds.append(np.load(os.path.join(d, "rmsds.npy")))
            n_shards += 1
        rmsds = np.concatenate(all_rmsds) if all_rmsds else np.array([])
        shard_info = f"(merged {n_shards} shards)"
    else:
        rmsds = np.load(os.path.join(parts[0][1], "rmsds.npy"))
        shard_info = ""

    if len(rmsds) == 0:
        continue
    rows.append((
        label_of(base),
        len(rmsds),
        rmsds.mean(),
        float(np.median(rmsds)),
        rmsds.std(),
        (rmsds < 0.1).mean() * 100,
        (rmsds < 0.2).mean() * 100,
        (rmsds < 0.3).mean() * 100,
        shard_info,
        base,
    ))

if not rows:
    print("No eval_output/*/rmsds.npy found. Run evaluate_routes_8gpu.sh first.")
    raise SystemExit(1)

# Sort: baseline first, then ReactBC variants, then others
def sort_key(r):
    lbl = r[0]
    if "Baseline" in lbl: return (0, lbl)
    if "from scratch" in lbl: return (1, lbl)
    if "RouteA" in lbl: return (2, lbl)
    if "RouteB" in lbl: return (3, lbl)
    return (4, lbl)
rows.sort(key=sort_key)

print()
print("=" * 110)
print(f"{'Run':<42}{'N':>6}{'Mean':>10}{'Median':>10}{'Std':>10}"
      f"{'<0.1A':>10}{'<0.2A':>10}{'<0.3A':>10}{'  notes':<12}")
print("=" * 110)
for r in rows:
    lbl, n, mean, med, std, p01, p02, p03, info, base = r
    print(f"{lbl:<42}{n:>6}{mean:>10.4f}{med:>10.4f}{std:>10.4f}"
          f"{p01:>9.1f}%{p02:>9.1f}%{p03:>9.1f}%   {info}")
print("=" * 110)

# Pairwise improvement vs Baseline (if present)
base_row = next((r for r in rows if "Baseline" in r[0]), None)
if base_row:
    b_mean, b_med = base_row[2], base_row[3]
    b_p01 = base_row[5]
    print()
    print("Improvement vs Baseline:")
    for r in rows:
        if r is base_row: continue
        lbl, n, mean, med, std, p01, *_ = r
        dm = (mean - b_mean) / b_mean * 100
        dM = (med  - b_med ) / b_med  * 100
        dp = p01 - b_p01
        print(f"  {lbl:<42}  Mean {dm:+.2f}%  Median {dM:+.2f}%  <0.1A {dp:+.1f}pp")

print()
print("Notes:")
print("  - All RMSDs in Angstrom. <X.X A: % of test samples below that threshold.")
print("  - Sharded eval merges per-shard rmsds.npy files (sample count = sum).")
print(f"  - Source dirs: " + ", ".join(sorted({r[-1] for r in rows})))
PYEOF
