"""Only the Dextrah adapter opts into the Newton geometry-free Fabric model."""

from unittest.mock import Mock, patch

import pytest

from dextrah.fabric.adapter import GlobalFabricAdapter


@pytest.mark.parametrize("has_newton", [False, True])
def test_adapter_selects_geometry_from_fabrics_importer_backend(has_newton: bool) -> None:
    class FabricReached(Exception):
        pass

    world = Mock()
    world.get_object_ids.return_value = (None, None, None, None)
    with (
        patch("fabrics_sim.utils.warp_compat.HAS_NEWTON", has_newton),
        patch("fabrics_sim.utils.utils.initialize_warp"),
        patch("fabrics_sim.worlds.world_mesh_model.WorldMeshesModel", return_value=world),
        patch(
            "fabrics_sim.fabrics.global_fabric.GlobalFabric",
            autospec=True,
            side_effect=FabricReached,
        ) as fabric,
        pytest.raises(FabricReached),
    ):
        GlobalFabricAdapter(
            "kuka_allegro",
            2,
            "pose",
            1.0 / 120.0,
            device="cuda:0",
        )
    assert fabric.call_args.kwargs["include_collisions"] is (not has_newton)
