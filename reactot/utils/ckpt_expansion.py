"""Pretrained checkpoint loader with shape expansion for ReactBC.

When a baseline React-OT / LEFTNet checkpoint (without bond-change) is loaded
into a ReactBC model in 'concat' mode (Route A), several Linear layers have a
larger input/output dim because of the BC channels concatenated to the edge
weight tensor:

  baseline                                  ReactBC ('concat', bond_change_dim=32)
  --------                                  -------------------------------------
  edge_mlp.mlp.0.linear.weight (H, 1076)    (H, 1108)   in_dim grew by 32
  edge_out_trans.mlp.0.linear.weight (684, H) (716, H)  out_dim grew by 32
  edge_out_trans.mlp.0.linear.bias  (684,)    (716,)
  dir_proj.0.weight (3H, 684)               (3H, 716)   in_dim grew by 32

This utility loads the baseline weights into the corresponding ReactBC slots by
*zero-initializing* the newly added rows/columns. Combined with the fact that
`bond_change_att` is already zero-initialized in the model, the ReactBC model
at step 0 is bit-equivalent to the pretrained baseline (BC contributes nothing
until training starts). Bond-change embeddings themselves get whatever init the
model used; we can optionally zero them too.

Route B ('add' mode) does not need this utility — all shapes match baseline, so
a plain strict=False load works. The function below detects shape matches
automatically and is also safe to use in 'add' mode (it just acts as a normal
loader plus key-matching diagnostics).
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import torch
from torch import nn


# Common state-dict prefixes used when ckpts were saved via PyTorch-Lightning
# nested modules (SBModule -> ddpm -> dynamics -> model). We try each in turn
# to find the one that matches our target module's keys.
_KNOWN_PREFIXES: Tuple[str, ...] = (
    "ddpm.dynamics.model.",
    "dynamics.model.",
    "model.",
    "",
)


def _detect_prefix(src_keys: List[str], dst_keys: List[str]) -> str:
    """Find the longest known prefix such that stripping it from src_keys
    yields at least one key that exists in dst_keys."""
    dst_set = set(dst_keys)
    best_prefix = ""
    best_hits = -1
    for p in _KNOWN_PREFIXES:
        hits = sum(1 for k in src_keys if k.startswith(p) and k[len(p):] in dst_set)
        if hits > best_hits:
            best_hits = hits
            best_prefix = p
    return best_prefix


def _expand_into(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Return a tensor with dst's shape, filled with src in the overlapping
    region and zeros elsewhere. Both tensors must have the same number of dims
    and dst must be elementwise >= src on every dim."""
    if dst.shape == src.shape:
        return src.to(dtype=dst.dtype)
    if dst.dim() != src.dim():
        raise ValueError(
            f"Cannot expand tensor: rank mismatch dst={tuple(dst.shape)} src={tuple(src.shape)}"
        )
    for d, (s_dim, d_dim) in enumerate(zip(src.shape, dst.shape)):
        if s_dim > d_dim:
            raise ValueError(
                f"Cannot expand tensor on dim {d}: src={s_dim} > dst={d_dim} "
                f"(src shape={tuple(src.shape)}, dst shape={tuple(dst.shape)})"
            )
    out = torch.zeros_like(dst)
    slices = tuple(slice(0, s) for s in src.shape)
    out[slices] = src.to(dtype=dst.dtype)
    return out


def load_pretrained_into_reactbc(
    target_module: nn.Module,
    ckpt_path: str,
    *,
    state_dict_key: str = "state_dict",
    strict_keys: bool = False,
    map_location: str = "cpu",
    zero_init_bond_emb: bool = False,
    verbose: bool = True,
) -> Dict[str, List[str]]:
    """Load a baseline checkpoint into a ReactBC `LEFTNet` (or any module).

    Args:
        target_module: nn.Module to load weights into (typically a LEFTNet
            instance, but can also be any wrapper as long as the saved keys
            match after stripping a known prefix).
        ckpt_path: path to a .ckpt file (PyTorch-Lightning) or a raw state dict.
        state_dict_key: key under which the state dict lives in the ckpt; falls
            back to the ckpt object itself if the key is absent.
        strict_keys: if True, raise on missing/unexpected keys after expansion;
            otherwise only warn. Shape-incompatible keys that cannot be expanded
            always raise.
        map_location: passed through to torch.load.
        zero_init_bond_emb: if True, also zero-init `bond_change_emb.weight`
            for extra step-0 safety (combined with already-zero-init
            `bond_change_att` and any zero-init Route-B final projection, this
            guarantees identical output to the baseline at the very first
            forward pass). Defaults to False so the embedding learns from
            scratch via the small random init the model gave it.
        verbose: print summary.

    Returns:
        Dict with keys 'loaded', 'expanded', 'skipped_missing_in_ckpt',
        'skipped_unexpected_in_ckpt' — each a list of parameter names.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and state_dict_key in ckpt:
        src_sd: Dict[str, torch.Tensor] = ckpt[state_dict_key]
    else:
        src_sd = ckpt  # assume raw state dict

    dst_sd: Dict[str, torch.Tensor] = target_module.state_dict()
    prefix = _detect_prefix(list(src_sd.keys()), list(dst_sd.keys()))
    if verbose:
        print(f"[ckpt_expansion] detected prefix: {prefix!r}")

    new_sd: Dict[str, torch.Tensor] = {}
    loaded: List[str] = []
    expanded: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
    skipped_missing: List[str] = []  # in ckpt but not in target (e.g., wrong arch)
    skipped_new: List[str] = []      # in target but not in ckpt (new params, e.g., BC)

    # forward pass: try to fill every target key
    src_set_stripped: Dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        if not k.startswith(prefix):
            continue
        src_set_stripped[k[len(prefix):]] = v

    for k, v_new in dst_sd.items():
        if k not in src_set_stripped:
            skipped_new.append(k)
            new_sd[k] = v_new  # keep current (random/zero) init
            continue
        v_old = src_set_stripped[k]
        if v_old.shape == v_new.shape:
            new_sd[k] = v_old.to(dtype=v_new.dtype)
            loaded.append(k)
        else:
            try:
                new_sd[k] = _expand_into(v_new, v_old)
                expanded.append((k, tuple(v_old.shape), tuple(v_new.shape)))
            except ValueError as e:
                raise RuntimeError(
                    f"Shape mismatch on '{k}' cannot be resolved by zero-pad expansion: {e}"
                )

    # diagnostics: ckpt keys not used by target
    for k in src_set_stripped:
        if k not in dst_sd:
            skipped_missing.append(k)

    missing_keys, unexpected_keys = target_module.load_state_dict(new_sd, strict=False)
    # These should both be empty because we built new_sd from dst_sd's keys,
    # but guard for safety / odd buffers.
    if (missing_keys or unexpected_keys) and strict_keys:
        raise RuntimeError(
            f"load_state_dict reported missing={missing_keys}, unexpected={unexpected_keys}"
        )

    if zero_init_bond_emb and hasattr(target_module, "bond_change_emb"):
        with torch.no_grad():
            target_module.bond_change_emb.weight.zero_()
        if verbose:
            print("[ckpt_expansion] zeroed bond_change_emb.weight for strict step-0 equivalence")

    if verbose:
        print(f"[ckpt_expansion] loaded (exact shape):  {len(loaded)} tensors")
        print(f"[ckpt_expansion] expanded (zero-pad):    {len(expanded)} tensors")
        if expanded:
            for k, s_old, s_new in expanded[:6]:
                print(f"    {k}: {s_old} -> {s_new}")
            if len(expanded) > 6:
                print(f"    ... and {len(expanded) - 6} more")
        print(f"[ckpt_expansion] new-in-target (kept random init): {len(skipped_new)}")
        if skipped_new[:6]:
            for k in skipped_new[:6]:
                print(f"    {k}")
            if len(skipped_new) > 6:
                print(f"    ... and {len(skipped_new) - 6} more")
        print(f"[ckpt_expansion] ckpt-only (dropped):    {len(skipped_missing)}")

    return {
        "loaded": loaded,
        "expanded": [k for k, _, _ in expanded],
        "skipped_missing_in_ckpt": skipped_missing,
        "skipped_unexpected_in_ckpt": skipped_new,
    }


def load_pretrained_into_sbmodule(
    sb_module: nn.Module,
    ckpt_path: str,
    **kwargs,
) -> Dict[str, List[str]]:
    """Convenience wrapper: load a ckpt into a PL SBModule by addressing its
    inner `ddpm.dynamics.model` LEFTNet."""
    inner = sb_module.ddpm.dynamics.model  # type: ignore[attr-defined]
    return load_pretrained_into_reactbc(inner, ckpt_path, **kwargs)
