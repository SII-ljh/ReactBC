"""Bond change encoding for reaction-aware message passing.

Computes bond change matrix delta_A = A_P - A_R from R/P 3D molecular
coordinates, identifying bonds that break, form, or remain unchanged.

Bond change types:
    0 = no bond in either R or P
    1 = breaking (bonded in R, not in P)
    2 = forming (not bonded in R, bonded in P)
    3 = unchanged (bonded in both R and P)
"""

import torch
from torch import Tensor

# Single bond length thresholds in Angstrom: (bond1_pm + margin1_pm) / 100
# Element order matches ATOM_MAPPING: H=0, C=1, N=2, O=3, F=4
BOND_THRESHOLDS = torch.tensor([
    # H     C     N     O     F
    [0.84, 1.19, 1.11, 1.06, 1.02],  # H
    [1.19, 1.64, 1.57, 1.53, 1.45],  # C
    [1.11, 1.57, 1.55, 1.50, 1.46],  # N
    [1.06, 1.53, 1.50, 1.58, 1.52],  # O
    [1.02, 1.45, 1.46, 1.52, 1.52],  # F
])

NUM_BOND_CHANGE_TYPES = 4


@torch.no_grad()
def compute_bond_change_edge_type(
    xh: list,
    edge_index: Tensor,
    n_frag_switch: Tensor,
    pos_dim: int = 3,
    n_element: int = 5,
) -> Tensor:
    """Compute per-edge bond change type from clean R and P graphs.

    For each edge (i,j) in the combined graph, determines the bond change
    status by comparing the reactant (xh[0]) and product (xh[-1]) adjacency.

    Args:
        xh: List of [pos | features] tensors per fragment.
            xh[0] = reactant, xh[-1] = product (clean, unnoised).
        edge_index: [2, n_edges] combined graph edge indices.
        n_frag_switch: [n_atoms] fragment index per atom (0=R, 1=TS, 2=P).
        pos_dim: Position dimensionality (default: 3).
        n_element: Number of element types in one-hot encoding (default: 5).

    Returns:
        [n_edges] tensor of bond change types:
            0=no bond, 1=breaking, 2=forming, 3=unchanged.
    """
    device = edge_index.device
    n_edges = edge_index.size(1)
    i_idx, j_idx = edge_index

    # Clean R and P positions (detached — no gradient needed)
    r_pos = xh[0][:, :pos_dim].detach()
    p_pos = xh[-1][:, :pos_dim].detach()

    # Atom type indices from one-hot encoding
    atom_type_indices = xh[0][:, pos_dim:pos_dim + n_element].detach().argmax(dim=-1)

    # Compute per-atom fragment start offset for local index mapping
    # Atoms are laid out as [all_frag0 | all_frag1 | ... | all_fragN]
    n_frags = int(n_frag_switch.max().item()) + 1
    frag_offset = torch.zeros(n_frag_switch.size(0), dtype=torch.long, device=device)
    for f in range(n_frags):
        frag_mask = (n_frag_switch == f)
        if frag_mask.any():
            frag_offset[frag_mask] = frag_mask.nonzero(as_tuple=True)[0][0]

    # Only intra-fragment edges carry bond change information
    same_frag = (n_frag_switch[i_idx] == n_frag_switch[j_idx])
    bond_change_type = torch.zeros(n_edges, dtype=torch.long, device=device)

    if not same_frag.any():
        return bond_change_type

    intra_idx = torch.where(same_frag)[0]
    intra_i = i_idx[intra_idx]
    intra_j = j_idx[intra_idx]

    # Local atom index within fragment = global_index - fragment_start
    # This maps to the same position in r_pos / p_pos (same atom ordering)
    local_i = intra_i - frag_offset[intra_i]
    local_j = intra_j - frag_offset[intra_j]

    # Pairwise distances in R and P graphs
    r_dist = (r_pos[local_i] - r_pos[local_j]).norm(dim=-1)
    p_dist = (p_pos[local_i] - p_pos[local_j]).norm(dim=-1)

    # Element-specific bond thresholds
    thr = BOND_THRESHOLDS.to(device)
    t_i = atom_type_indices[local_i]
    t_j = atom_type_indices[local_j]
    thresholds = thr[t_i, t_j]

    # Bond presence: distance < element-pair threshold
    r_bonded = (r_dist < thresholds).long()
    p_bonded = (p_dist < thresholds).long()

    # Encode: 0=none, 1=breaking(R only), 2=forming(P only), 3=unchanged(both)
    bond_change_type[intra_idx] = r_bonded + 2 * p_bonded

    return bond_change_type
