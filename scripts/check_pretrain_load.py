"""Step-0 equivalence self-check for ReactBC pretrained loading.

Builds three LEFTNet instances with identical hyperparameters but different
BC configurations:

  (1) Baseline:     use_bond_change=False                           (reference)
  (2) ReactBC-A:    use_bond_change=True, bond_change_mode='concat' (Route A)
  (3) ReactBC-B:    use_bond_change=True, bond_change_mode='add'    (Route B)

Loads the baseline checkpoint into all three (trivially into #1; via
ckpt_expansion into #2; directly into #3). Runs the same forward pass through
each and asserts the outputs match within float tolerance.

A passing check guarantees that the BC variants START from the pretrained
baseline's exact behavior and can only diverge through training.

Usage:
    python scripts/check_pretrain_load.py \\
        --ckpt checkpoint/RPSB-FT-Schedule/leftnet-baseline-vanilla-7687136c28ed/sb-epoch=199-step=14205.ckpt

Exits non-zero if any check fails.
"""

import argparse
import sys
import torch

from reactot.model import LEFTNet
from reactot.utils.ckpt_expansion import load_pretrained_into_reactbc


LEFTNET_KW = dict(
    pos_require_grad=False,
    cutoff=10.0,
    num_layers=6,
    hidden_channels=196,
    num_radial=96,
    in_hidden_channels=8,
    reflect_equiv=True,
    legacy=True,
    update=True,
    pos_grad=False,
    single_layer_output=True,
    object_aware=True,
)


def build(use_bc: bool, mode: str = "concat", seed: int = 0) -> LEFTNet:
    torch.manual_seed(seed)
    return LEFTNet(
        **LEFTNET_KW,
        use_bond_change=use_bc,
        bond_change_dim=32,
        bond_change_mode=mode,
    )


def make_synthetic_inputs(seed: int = 7):
    """Mimic the inputs EGNNDynamics builds: h (one-hot+time+cond), pos,
    edge_index, bond_change_type, subgraph_mask."""
    torch.manual_seed(seed)
    # Two small "molecules" (R and P fragments), 5 atoms each, plus TS placeholder
    n_per_frag = 5
    n_frags = 3
    n_atoms = n_per_frag * n_frags
    # h: in_hidden_channels=8 (e.g., 5-element one-hot + 2 cond + 1 time)
    h = torch.randn(n_atoms, 8)
    pos = torch.randn(n_atoms, 3)
    # Fully connected within fragment
    idx_list = []
    for f in range(n_frags):
        offs = f * n_per_frag
        for i in range(n_per_frag):
            for j in range(n_per_frag):
                if i != j:
                    idx_list.append((offs + i, offs + j))
    edge_index = torch.tensor(idx_list, dtype=torch.long).T  # [2, E]
    n_edges = edge_index.size(1)
    bond_change_type = torch.randint(0, 4, (n_edges,), dtype=torch.long)
    subgraph_mask = torch.ones(n_edges, 1)
    return h, pos, edge_index, bond_change_type, subgraph_mask


def fwd(model: LEFTNet, h, pos, edge_index, bct, subgraph_mask, pass_bct: bool):
    """Single deterministic forward pass."""
    model.eval()
    with torch.no_grad():
        out_h, out_pos, _ = model(
            h, pos, edge_index,
            subgraph_mask=subgraph_mask,
            bond_change_type=(bct if pass_bct else None),
        )
    return out_h, out_pos


def diff(a, b):
    return (a - b).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True,
                        help="path to baseline PL checkpoint (.ckpt)")
    parser.add_argument("--tol_load", type=float, default=1e-5,
                        help="tolerance for exact-load checks (#1 baseline self-load, #2 with BCT=None, #3 with BCT=None)")
    parser.add_argument("--tol_bc_step0_A", type=float, default=1e-4,
                        help="Route A step-0 vs baseline tolerance (BC active). Should be very small since BC contributes zero via zero-init bond_change_att, but bond_change_emb is non-zero so its effect is only zeroed out via the att path — tighter check is run after --zero_emb.")
    parser.add_argument("--tol_bc_step0_B", type=float, default=1e-5,
                        help="Route B step-0 vs baseline tolerance (BC active). Should be ~0: final proj is zero-init.")
    parser.add_argument("--zero_emb", action="store_true",
                        help="also zero-init bond_change_emb in Route A for the strictest step-0 check")
    args = parser.parse_args()

    print("=" * 72)
    print("ReactBC pretrained-load step-0 equivalence check")
    print("=" * 72)

    # Build the three models with deterministic init
    base = build(use_bc=False, seed=0)
    rA = build(use_bc=True, mode="concat", seed=0)
    rB = build(use_bc=True, mode="add", seed=0)
    print(f"baseline params:  {sum(p.numel() for p in base.parameters()):,}")
    print(f"Route A params:   {sum(p.numel() for p in rA.parameters()):,}")
    print(f"Route B params:   {sum(p.numel() for p in rB.parameters()):,}")

    # Load ckpt into all three
    print("\n--- loading baseline ckpt into baseline model ---")
    info0 = load_pretrained_into_reactbc(base, args.ckpt, verbose=True)
    assert len(info0["expanded"]) == 0, "baseline should have no expansion"
    assert len(info0["skipped_unexpected_in_ckpt"]) == 0, "baseline should have no new keys"

    print("\n--- loading baseline ckpt into Route A (concat) ---")
    infoA = load_pretrained_into_reactbc(
        rA, args.ckpt, zero_init_bond_emb=args.zero_emb, verbose=True,
    )
    assert len(infoA["expanded"]) > 0, "Route A should require expansion"

    print("\n--- loading baseline ckpt into Route B (add) ---")
    infoB = load_pretrained_into_reactbc(rB, args.ckpt, verbose=True)
    assert len(infoB["expanded"]) == 0, "Route B should NOT require expansion (shapes match)"

    # Build inputs and run forward passes
    h, pos, edge_index, bct, subgraph_mask = make_synthetic_inputs()

    print("\n--- forward passes ---")
    out_h_base, out_pos_base = fwd(base, h, pos, edge_index, bct, subgraph_mask, pass_bct=False)
    out_h_A_off, out_pos_A_off = fwd(rA, h, pos, edge_index, bct, subgraph_mask, pass_bct=False)
    out_h_B_off, out_pos_B_off = fwd(rB, h, pos, edge_index, bct, subgraph_mask, pass_bct=False)
    out_h_A_on, out_pos_A_on = fwd(rA, h, pos, edge_index, bct, subgraph_mask, pass_bct=True)
    out_h_B_on, out_pos_B_on = fwd(rB, h, pos, edge_index, bct, subgraph_mask, pass_bct=True)

    # Check 1: Route A/B with BCT=None should match baseline exactly (no BC path active)
    print("\n[1] BCT=None should equal baseline (no BC path used)")
    dA_off_h = diff(out_h_A_off, out_h_base)
    dA_off_p = diff(out_pos_A_off, out_pos_base)
    dB_off_h = diff(out_h_B_off, out_h_base)
    dB_off_p = diff(out_pos_B_off, out_pos_base)
    print(f"  Route A | h: {dA_off_h:.2e}  pos: {dA_off_p:.2e}")
    print(f"  Route B | h: {dB_off_h:.2e}  pos: {dB_off_p:.2e}")
    ok1 = all(d < args.tol_load for d in (dA_off_h, dA_off_p, dB_off_h, dB_off_p))
    print(f"  -> {'PASS' if ok1 else 'FAIL'} (tol={args.tol_load})")

    # Check 2: Route B with BCT active should still equal baseline at step 0
    # (final projection is zero-init, so bc_emb contributes 0 to edgeweight,
    #  and bond_change_att is zero-init so att bias is 0)
    print("\n[2] Route B with BCT active should equal baseline at step 0")
    print("    (final proj zero-init AND att bias zero-init -> BC contributes 0)")
    dB_on_h = diff(out_h_B_on, out_h_base)
    dB_on_p = diff(out_pos_B_on, out_pos_base)
    print(f"  Route B | h: {dB_on_h:.2e}  pos: {dB_on_p:.2e}")
    ok2 = dB_on_h < args.tol_bc_step0_B and dB_on_p < args.tol_bc_step0_B
    print(f"  -> {'PASS' if ok2 else 'FAIL'} (tol={args.tol_bc_step0_B})")

    # Check 3: Route A with BCT active. Without --zero_emb the bond_change_emb
    # is randomly initialized, so bc_emb is non-zero. However the *concatenated*
    # BC cols only affect downstream Linears (edge_mlp, edge_out_trans, dir_proj)
    # whose new columns were zero-init'd by the loader. So bc_emb has NO effect
    # on the forward pass even though it is non-zero. The att bias is also
    # zero-init. Therefore Route A's output should also exactly equal baseline.
    print("\n[3] Route A with BCT active should equal baseline at step 0")
    print("    (new Linear cols zero-init by loader AND att bias zero-init -> BC contributes 0)")
    dA_on_h = diff(out_h_A_on, out_h_base)
    dA_on_p = diff(out_pos_A_on, out_pos_base)
    print(f"  Route A | h: {dA_on_h:.2e}  pos: {dA_on_p:.2e}")
    ok3 = dA_on_h < args.tol_bc_step0_A and dA_on_p < args.tol_bc_step0_A
    print(f"  -> {'PASS' if ok3 else 'FAIL'} (tol={args.tol_bc_step0_A})")

    # Sanity check: after a small random perturbation of BC weights, outputs
    # should diverge from baseline — proves the BC path is actually wired in.
    print("\n[4] perturbing BC weights -> outputs should diverge from baseline (wired-in check)")
    for m in (rA, rB):
        with torch.no_grad():
            m.bond_change_att.weight.normal_(0, 0.1)
            if m.bond_change_mode == "add":
                m.bond_change_proj[-1].weight.normal_(0, 0.1)
                m.bond_change_proj[-1].bias.normal_(0, 0.1)
    out_h_A2, out_pos_A2 = fwd(rA, h, pos, edge_index, bct, subgraph_mask, pass_bct=True)
    out_h_B2, out_pos_B2 = fwd(rB, h, pos, edge_index, bct, subgraph_mask, pass_bct=True)
    perturb_dA = max(diff(out_h_A2, out_h_base), diff(out_pos_A2, out_pos_base))
    perturb_dB = max(diff(out_h_B2, out_h_base), diff(out_pos_B2, out_pos_base))
    print(f"  Route A divergence after perturb: {perturb_dA:.2e}")
    print(f"  Route B divergence after perturb: {perturb_dB:.2e}")
    ok4 = perturb_dA > 1e-3 and perturb_dB > 1e-3
    print(f"  -> {'PASS' if ok4 else 'FAIL'} (must be > 1e-3 to prove BC is wired)")

    print("\n" + "=" * 72)
    all_ok = ok1 and ok2 and ok3 and ok4
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 72)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
