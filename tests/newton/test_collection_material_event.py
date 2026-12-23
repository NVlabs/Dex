"""A rigid object collection's material randomization reaches the Newton model.

Newton's ``ArticulationView`` hands back the model's own storage only where one pointer and
regular strides address the collection's shapes. Any other layout is a copy, which the term
has to write back.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("isaaclab")
newton = pytest.importorskip("newton")

import warp as wp  # noqa: E402
from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: E402
from isaaclab_newton.assets import RigidObjectCollection  # noqa: E402
from newton.selection import ArticulationView  # noqa: E402

from dextrah.adr.collection_material_event import CurrentRangeCollectionMaterial  # noqa: E402
from dextrah.physics.backend import PhysicsBackend  # noqa: E402

NUM_WORLDS, NUM_OBJECTS = 2, 3
FRICTION, RESTITUTION = 0.25, 0.2


def _model(*, body_between_objects: bool) -> newton.Model:
    """Each world: a robot body of two shapes, then the collection's objects, two boxes each.

    ``body_between_objects`` puts one more body after the first object, so no single stride
    reaches every object of a world.
    """
    builder = newton.ModelBuilder()
    for world in range(NUM_WORLDS):
        builder.begin_world()
        robot = builder.add_body(label=f"/World/envs/env_{world}/Robot/base")
        builder.add_shape_sphere(robot, radius=0.1)
        builder.add_shape_sphere(robot, radius=0.1)
        for slot in range(NUM_OBJECTS):
            body = builder.add_body(
                xform=wp.transform((0.5 * slot, 0.0, 1.0), wp.quat_identity()),
                label=f"/World/envs/env_{world}/objects/object_{slot}",
            )
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
            if body_between_objects and slot == 0:
                spacer = builder.add_body(label=f"/World/envs/env_{world}/Spacer")
                builder.add_shape_sphere(spacer, radius=0.1)
        builder.end_world()
    return builder.finalize(device="cpu")


class _Collection(RigidObjectCollection):
    """Isaac Lab's Newton collection around its view alone: no stage, no simulation."""

    def __init__(self, view: ArticulationView) -> None:
        self._root_view = view
        self._body_names_list = [f"object_{slot}" for slot in range(NUM_OBJECTS)]


@pytest.mark.parametrize("body_between_objects", [False, True])
def test_a_partial_reset_writes_its_worlds_materials_into_the_model(
    body_between_objects: bool,
) -> None:
    model = _model(body_between_objects=body_between_objects)
    # The view Isaac Lab's Newton collection builds: one glob per object, in slot order. A
    # free body's articulation is labelled after it.
    view = ArticulationView(
        model,
        [f"/World/envs/env_*/objects/object_{slot}_articulation" for slot in range(NUM_OBJECTS)],
        homogeneous=False,
        verbose=False,
    )
    shapes = view.frequency_layouts[newton.Model.AttributeFrequency.SHAPE]
    assert shapes.uses_explicit_model_indices is body_between_objects
    changes: list[object] = []
    env = SimpleNamespace(
        scene={"objects": _Collection(view)},
        physics_backend=PhysicsBackend.NEWTON,
        sim=SimpleNamespace(
            backend_manager=SimpleNamespace(
                backend=SimpleNamespace(model=model), add_model_change=changes.append
            )
        ),
    )
    params = {
        "asset_cfg": SceneEntityCfg("objects"),
        "static_friction_range": (FRICTION, FRICTION),
        "dynamic_friction_range": (FRICTION, FRICTION),
        "restitution_range": (RESTITUTION, RESTITUTION),
        "num_buckets": 1,
    }
    term = CurrentRangeCollectionMaterial(
        EventTermCfg(func=CurrentRangeCollectionMaterial, mode="reset", params=params), env
    )
    before = {
        name: getattr(model, name).numpy().copy()
        for name in ("shape_material_mu", "shape_material_restitution")
    }
    assert not np.any(before["shape_material_mu"] == FRICTION)
    assert not np.any(before["shape_material_restitution"] == RESTITUTION)

    term(env, torch.tensor([1]), **params)

    # Every shape of world 1's objects, and nothing else: not its robot, not the body between
    # its objects, not world 0.
    reset = np.array(
        [
            model.body_label[body].startswith("/World/envs/env_1/objects/")
            for body in model.shape_body.numpy()
        ]
    )
    assert reset.sum() == NUM_OBJECTS * 2
    np.testing.assert_allclose(
        model.shape_material_mu.numpy(), np.where(reset, FRICTION, before["shape_material_mu"])
    )
    np.testing.assert_allclose(
        model.shape_material_restitution.numpy(),
        np.where(reset, RESTITUTION, before["shape_material_restitution"]),
    )
    assert changes == [newton.ModelFlags.SHAPE_PROPERTIES]
