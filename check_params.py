from reactot.model import LEFTNet

def count_params(m):
    return sum(p.numel() for p in m.parameters())

base = dict(
    pos_require_grad=False, cutoff=10.0, in_hidden_channels=8,
    reflect_equiv=True, legacy=True, update=True, pos_grad=False,
    single_layer_output=True, object_aware=True,
)

configs = [
    ("React-OT paper",          dict(**base, num_layers=6, hidden_channels=196, num_radial=96,  use_bond_change=False)),
    ("ReactBC cur 196/6L/bc32", dict(**base, num_layers=6, hidden_channels=196, num_radial=96,  use_bond_change=True, bond_change_dim=32)),
    ("ReactBC-A 256/6L/bc64",   dict(**base, num_layers=6, hidden_channels=256, num_radial=96,  use_bond_change=True, bond_change_dim=64)),
    ("ReactBC-B 256/8L/bc64",   dict(**base, num_layers=8, hidden_channels=256, num_radial=96,  use_bond_change=True, bond_change_dim=64)),
    ("ReactBC-C 224/8L/bc48",   dict(**base, num_layers=8, hidden_channels=224, num_radial=96,  use_bond_change=True, bond_change_dim=48)),
    ("ReactBC-D 196/8L/bc32",   dict(**base, num_layers=8, hidden_channels=196, num_radial=96,  use_bond_change=True, bond_change_dim=32)),
]

paper_n = None
for name, cfg in configs:
    m = LEFTNet(**cfg)
    n = count_params(m)
    if paper_n is None:
        paper_n = n
    ratio = n / paper_n
    print(f"{name:30s} {n:>12,}  ({n/1e6:.1f}M)  {ratio:.2f}x")
    del m
