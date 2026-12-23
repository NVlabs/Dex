"""The lift's LiftScene takes exactly the active source's spawn frame and forwards it whole.

The primitive object source takes its setup pose and its four spawn-centre knobs from a
``PrimitiveSpawnFrame``; the mesh source takes its four spawn-centre knobs from a
``MeshSpawnCentre`` (its ``spawn_frame`` stays None: the lift spawn, not the FMB peg's).
The scene checks the pairing before it builds a node, so the refusals need no env; the
forwarding is read back off built graphs for every registered lift (the registry walk of
``test_lift_explicit_knobs.py``), split by its object source, with distinct values set on
the cfg first so a dropped, swapped or constant knob cannot pass: the same four centre knobs
on either source, and the primitive's ``spawn_z``, the family's literal.
"""

import pytest

from dextrah.tasks.lift import (
    LiftScene,
    MeshSpawnCentre,
    PrimitiveSpawnFrame,
)
from tests.program.conftest import fake_env_for
from tests.program.test_lift_explicit_knobs import REGISTERED_LIFT_IDS, lift_cfg

FRAME = PrimitiveSpawnFrame(
    x_center=-0.55, y_center=0.1, left_right_offset=0.0, spawn_z=0.4, height_above_table=0.4
)
CENTRE = MeshSpawnCentre(
    x_center=-0.55, y_center=0.1, left_right_offset=0.0, height_above_table=0.1
)
# Four distinct values none of the registered lifts sets (left_right_offset is 0.0 on every
# one), so a forward that dropped a knob, swapped two or passed a constant cannot read all
# four back.
INJECTED_CENTRE = dict(
    x_center=-0.37, y_center=0.23, left_right_offset=0.05, height_above_table=0.17
)
# The lift family's literal (task/lift.py), not a cfg knob; distinct from the four injected
# values (the cfg's default height_above_table equals it), so a swap with spawn_z cannot read
# back either.
PRIMITIVE_SPAWN_Z = 0.4


def _lifts_with(use_mesh_objects: bool) -> tuple[str, ...]:
    """The registered lifts on one object source; an empty side is an error, never a skipped pin."""
    ids = tuple(
        task_id
        for task_id in REGISTERED_LIFT_IDS
        if lift_cfg(task_id).objects.use_mesh == use_mesh_objects
    )
    if not ids:
        raise ValueError(f"no registered lift has use_mesh_objects={use_mesh_objects}")
    return ids


MESH_LIFT_IDS = _lifts_with(use_mesh_objects=True)
PRIMITIVE_LIFT_IDS = _lifts_with(use_mesh_objects=False)


def _scene(
    *,
    use_mesh_objects: bool,
    primitive_spawn: PrimitiveSpawnFrame | None,
    mesh_spawn: MeshSpawnCentre | None,
) -> LiftScene:
    # Everything but the pairing under test is a placeholder: the check raises first.
    return LiftScene(
        None,
        tick=None,
        adr=None,
        reset_robots_on_first_only=False,
        joint_rand_lower=None,
        joint_rand_upper=None,
        ground_visible=True,
        use_mesh_objects=use_mesh_objects,
        object_scale_min=1.0,
        object_scale_max=1.0,
        primitive_spawn=primitive_spawn,
        mesh_spawn=mesh_spawn,
        world_yaml_name="kuka_allegro_boxes",
        table_usd="table.usd",
        table_max_trans=0.0,
        table_max_z_rotation=0.0,
        declared_table_pose=None,
        robot_cfg=None,
        renderer_type=None,
        objects_dir=None,
        spawn_objects_per_env=False,
    )


def test_mesh_branch_refuses_a_primitive_frame() -> None:
    with pytest.raises(ValueError, match="use_mesh_objects=True") as exc:
        _scene(use_mesh_objects=True, primitive_spawn=FRAME, mesh_spawn=CENTRE)
    assert repr(FRAME) in str(exc.value)
    assert "reach nothing" in str(exc.value)


def test_mesh_branch_needs_a_centre() -> None:
    with pytest.raises(ValueError, match="use_mesh_objects=True needs mesh_spawn"):
        _scene(use_mesh_objects=True, primitive_spawn=None, mesh_spawn=None)


def test_primitive_branch_refuses_a_mesh_centre() -> None:
    with pytest.raises(ValueError, match="use_mesh_objects=False") as exc:
        _scene(use_mesh_objects=False, primitive_spawn=FRAME, mesh_spawn=CENTRE)
    assert repr(CENTRE) in str(exc.value)
    assert "reach nothing" in str(exc.value)


def test_primitive_branch_needs_a_frame() -> None:
    with pytest.raises(ValueError, match="use_mesh_objects=False needs primitive_spawn"):
        _scene(use_mesh_objects=False, primitive_spawn=None, mesh_spawn=None)


def _object_source_cfg(cfg):
    env = fake_env_for(cfg)
    return env.cfg.build_program(env).graph.nodes["obj"].cfg


@pytest.mark.parametrize("task_id", MESH_LIFT_IDS)
def test_every_registered_mesh_lift_forwards_the_centre_set_on_its_cfg(task_id: str) -> None:
    cfg = lift_cfg(task_id)
    for name, value in INJECTED_CENTRE.items():
        setattr(cfg.spawn, name, value)
    obj = _object_source_cfg(cfg)
    assert obj.spawn_frame is None
    assert {name: getattr(obj, name) for name in INJECTED_CENTRE} == INJECTED_CENTRE


@pytest.mark.parametrize("task_id", PRIMITIVE_LIFT_IDS)
def test_every_registered_primitive_lift_forwards_the_frame_set_on_its_cfg(task_id: str) -> None:
    cfg = lift_cfg(task_id)
    for name, value in INJECTED_CENTRE.items():
        setattr(cfg.spawn, name, value)
    obj = _object_source_cfg(cfg)
    assert {name: getattr(obj, name) for name in INJECTED_CENTRE} == INJECTED_CENTRE
    assert obj.spawn_z == PRIMITIVE_SPAWN_Z
