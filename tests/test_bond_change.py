"""CPU-only regression tests for ReactBC bond-change labels."""

import pytest
import torch

from reactot.utils.bond_change import compute_bond_change_edge_type


def _carbon_fragment(distance: float) -> torch.Tensor:
    fragment = torch.zeros((2, 8), dtype=torch.float32)
    fragment[1, 0] = distance
    fragment[:, 4] = 1.0  # Carbon is element index 1 after the three coordinates.
    return fragment


@pytest.mark.parametrize(
    ("reactant_distance", "product_distance", "expected_type"),
    [
        (2.0, 2.0, 0),
        (1.2, 2.0, 1),
        (2.0, 1.2, 2),
        (1.2, 1.2, 3),
    ],
)
def test_classifies_all_bond_change_types(
    reactant_distance: float,
    product_distance: float,
    expected_type: int,
) -> None:
    xh = [
        _carbon_fragment(reactant_distance),
        _carbon_fragment((reactant_distance + product_distance) / 2),
        _carbon_fragment(product_distance),
    ]
    edge_index = torch.tensor([[2], [3]], dtype=torch.long)
    fragment_index = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

    edge_types = compute_bond_change_edge_type(xh, edge_index, fragment_index)

    assert edge_types.tolist() == [expected_type]


def test_inter_fragment_edges_have_no_bond_change_label() -> None:
    xh = [_carbon_fragment(1.2), _carbon_fragment(1.2), _carbon_fragment(2.0)]
    edge_index = torch.tensor([[0, 1], [4, 3]], dtype=torch.long)
    fragment_index = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

    edge_types = compute_bond_change_edge_type(xh, edge_index, fragment_index)

    assert edge_types.tolist() == [0, 0]
