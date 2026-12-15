"""Rest-pose spawn height helper (pure, no Isaac)."""

import pytest
import torch

from dextrah.program.object_library import rest_spawn_height


def test_rest_spawn_height_uses_table_top_and_scales_only_the_object():
    root = torch.tensor([0.5, 0.5])
    h = rest_spawn_height(root, 0.0127, torch.tensor([0.04, 0.04]), torch.tensor([1.0, 0.5]), 0.001)
    assert h.tolist() == pytest.approx([0.5 + 0.0127 + 0.04 + 0.001, 0.5 + 0.0127 + 0.02 + 0.001])
    with pytest.raises(ValueError):
        rest_spawn_height(root, 0.0127, torch.zeros(2), torch.ones(2), -0.01)
