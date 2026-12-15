"""The randomized Rizon table must retain a kinematic FREE root in Newton."""

import pytest

newton = pytest.importorskip("newton")
from pxr import Usd, UsdPhysics  # noqa: E402

from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE, tree_file  # noqa: E402


@pytest.mark.parametrize("asset_name", ["rizon_sharpa_table.usda", "table.usd"])
@pytest.mark.asset_trees(SCENE_OBJECTS_TREE)
def test_table_imports_with_a_free_kinematic_root(asset_name: str) -> None:
    """A fixed root would move table poses out of the solver's joint state."""
    asset = tree_file(SCENE_OBJECTS_TREE, asset_name)
    stage = Usd.Stage.Open(str(asset))
    assert stage is not None
    # TableNode authors this property on existing bodies before Newton import.
    stage.SetEditTarget(stage.GetSessionLayer())
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert len(bodies) == 1
    root = bodies[0]
    UsdPhysics.RigidBodyAPI(root).CreateKinematicEnabledAttr(True)

    builder = newton.ModelBuilder()
    builder.add_usd(stage)
    assert builder.body_label == [str(root.GetPath())]
    assert builder.body_flags == [newton.BodyFlags.KINEMATIC]
    assert builder.joint_type == [newton.JointType.FREE]
    assert builder.joint_parent == [-1]
    assert builder.joint_child == [0]
    assert builder.joint_dof_dim == [(3, 3)]

    model = builder.finalize(device="cpu")
    state = model.state()
    assert model.joint_coord_count == 7
    assert model.joint_dof_count == 6
    assert state.joint_q.shape == (7,)
