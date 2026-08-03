"""Top / bottom 10 ReactBC improvement cases for qualitative analysis.

Loads the failure_modes_arrays.npz from the failure mode analysis and
ranks the 1073 test reactions by per-reaction delta (vanilla - ReactBC).
Pulls top-10 wins and bottom-10 regressions, dumps their R / P xyz
strings + element-type bond changes for inspection.

Output: analysis/top_bottom_cases.json (human-inspectable summary).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reactot.dataset.transition1x import ProcessedTS1x
from reactot.utils.bond_change import BOND_THRESHOLDS

ELEMENTS = ["H", "C", "N", "O", "F"]
CODE_DIR = Path(__file__).resolve().parent.parent
DATA_PKL = CODE_DIR / "data/transition1x/valid_rpsb_all.pkl"
ANALYSIS_DIR = CODE_DIR / "analysis"
ARRAYS_NPZ = ANALYSIS_DIR / "failure_modes_arrays.npz"
OUT_JSON = ANALYSIS_DIR / "top_bottom_cases.json"


def to_xyz(pos: torch.Tensor, types: list) -> str:
    n = len(types)
    lines = [f"{n}", ""]
    for sym, p in zip(types, pos.tolist()):
        lines.append(f"{sym:<2} {p[0]:>11.6f} {p[1]:>11.6f} {p[2]:>11.6f}")
    return "\n".join(lines)


def bond_pairs(pos: torch.Tensor, types: list) -> set:
    n = pos.shape[0]
    if n < 2:
        return set()
    bonds = set()
    type_idx = [ELEMENTS.index(t) for t in types]
    for i in range(n):
        for j in range(i + 1, n):
            d = (pos[i] - pos[j]).norm().item()
            thr = BOND_THRESHOLDS[type_idx[i], type_idx[j]].item()
            if d < thr:
                bonds.add((i, j))
    return bonds


def main():
    data = np.load(ARRAYS_NPZ)
    rmsd_v = data["rmsd_vanilla"]
    rmsd_b = data["rmsd_reactbc"]
    n_atoms = data["n_atoms"]
    n_changes = data["n_bond_changes"]
    delta = rmsd_v - rmsd_b
    order = np.argsort(delta)

    ds = ProcessedTS1x(
        npz_path=str(DATA_PKL),
        center=True, pad_fragments=0, device="cpu",
        zero_charge=False, remove_h=False,
        single_frag_only=False, swapping_react_prod=False,
        use_by_ind=True,
    )
    assert len(ds) == len(rmsd_v)

    top_idx = order[-10:][::-1]
    bot_idx = order[:10]

    def describe(idx):
        s = ds[int(idx)]
        types_oh = s["one_hot_0"].long().argmax(dim=-1).tolist()
        types = [ELEMENTS[t] for t in types_oh]
        pos_r = s["pos_0"].float()
        pos_p = s["pos_2"].float()
        bonds_r = bond_pairs(pos_r, types)
        bonds_p = bond_pairs(pos_p, types)
        breaking = sorted([f"{types[i]}{i}-{types[j]}{j}"
                           for i, j in (bonds_r - bonds_p)])
        forming = sorted([f"{types[i]}{i}-{types[j]}{j}"
                          for i, j in (bonds_p - bonds_r)])
        formula = "".join(
            sorted(
                ("".join(f"{e}{types.count(e)}"
                         for e in ELEMENTS if e in types),)
            )
        )
        return {
            "idx": int(idx),
            "rmsd_vanilla": float(rmsd_v[idx]),
            "rmsd_reactbc": float(rmsd_b[idx]),
            "delta": float(delta[idx]),
            "n_atoms": int(n_atoms[idx]),
            "n_bond_changes": int(n_changes[idx]),
            "formula": formula,
            "bonds_breaking": breaking,
            "bonds_forming": forming,
            "reactant_xyz": to_xyz(pos_r, types),
            "product_xyz": to_xyz(pos_p, types),
        }

    out = {
        "top_10_wins": [describe(i) for i in top_idx],
        "bottom_10_regressions": [describe(i) for i in bot_idx],
        "summary": {
            "top10_mean_delta": float(delta[top_idx].mean()),
            "bot10_mean_delta": float(delta[bot_idx].mean()),
            "top10_mean_atoms": float(n_atoms[top_idx].mean()),
            "bot10_mean_atoms": float(n_atoms[bot_idx].mean()),
            "top10_mean_changes": float(n_changes[top_idx].mean()),
            "bot10_mean_changes": float(n_changes[bot_idx].mean()),
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT_JSON}")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
