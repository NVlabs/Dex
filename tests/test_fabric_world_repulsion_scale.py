"""Fabric adapter world repulsion scale broadcasting."""

import torch

from dextrah.fabric.adapter import GlobalFabricAdapter

BATCH = 3


def test_adapter_broadcasts_the_scale_over_every_sphere() -> None:
    adapter = GlobalFabricAdapter.__new__(GlobalFabricAdapter)
    adapter._sphere_weights = torch.ones(BATCH, 5)

    adapter.set_world_repulsion_scale(torch.tensor([[0.0], [0.5], [1.0]]))

    torch.testing.assert_close(
        adapter._sphere_weights, torch.tensor([[0.0] * 5, [0.5] * 5, [1.0] * 5])
    )
    adapter.set_world_repulsion_scale(torch.tensor([0.25, 0.25, 0.25]))
    torch.testing.assert_close(adapter._sphere_weights, torch.full((BATCH, 5), 0.25))
