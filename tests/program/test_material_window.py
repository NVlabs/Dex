"""Every program task's material terms follow the ADR curriculum to PhysX storage.

The material readback uses Isaac's EventManager and bucket randomizer and the
program's real ADR stepper. Only the simulator's material storage is replaced.
Distinct, degenerate ranges make all three properties and both assets observable
without relying on random samples landing near an endpoint.
"""

import re
import subprocess
import sys
from types import SimpleNamespace

import gymnasium as gym
import isaaclab.envs.mdp as mdp
import pytest
import torch
import warp as wp
from dex_tensors.engine import build, external
from isaaclab.assets import BaseRigidObject
from isaaclab.managers import EventManager, SceneEntityCfg
from isaaclab.utils.string import string_to_callable

from dextrah.adr.events import COLLECTION_MATERIAL
from dextrah.adr.material_event import CurrentRangeRigidBodyMaterial
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.envs import list_tasks
from dextrah.envs.droid.lift.program_env_cfg import DextrahDroidLiftProgramEnvCfg
from dextrah.envs.program_env_cfg import (
    CURRENT_RANGE_MATERIAL,
    assemble_runtime_cfg,
    freeze,
    validate_program_cfg,
)
from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaClutterLiftProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg
from dextrah.nodes.scene.adr_stepper import ADRStepperNodeCfg, adr_boundary
from dextrah.physics.backend import PhysicsBackend

MATERIAL_TERMS = ("robot_physics_material", "object_physics_material")
NUM_ENVS = 4
# Each material term's (initial, final) table entry: static friction, dynamic
# friction, restitution, each a degenerate range so the stored value is exact.
RANGES = {
    MATERIAL_TERMS[0]: ((0.2, 0.3, 0.4), (0.8, 0.9, 0.7)),
    MATERIAL_TERMS[1]: ((0.5, 0.4, 0.3), (1.5, 1.2, 0.1)),
}
PARAMS = ("static_friction_range", "dynamic_friction_range", "restitution_range")


def _entry(values: tuple[float, float, float]) -> dict[str, tuple[float, float]]:
    return {param: (value, value) for param, value in zip(PARAMS, values)}


_KIT_FREE_MATERIAL = r"""
import sys

class KitBlocker:
    # pxr (usd-core) is not Kit: a USD-backed profile parses its model at build.
    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root.startswith("isaaclab") or root in ("isaacsim", "omni", "carb"):
            raise ImportError(f"BLOCKED (Kit-free material terms): {name}")
        return None

sys.meta_path.insert(0, KitBlocker())

import pytest
from dextrah.compat.isaaclab_cfg import HAS_ISAACLAB
from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
from dextrah.deployment.program.scaffold import ScaffoldError, program_scaffold
from dextrah.envs import register_task
from dextrah.envs.program_env_cfg import CURRENT_RANGE_MATERIAL, assemble_runtime_cfg

task = sys.argv[1]
register_task(task)
bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
moved = "env.physics_adr_ranges.robot_physics_material.static_friction_range=[0.6,1.1]"
env = program_scaffold(task, "cpu", [moved])
assert not HAS_ISAACLAB
cfg = env.cfg
record = cfg.to_dict()
assemble_runtime_cfg(cfg)
assert "material_adr" not in record
assert list(record["physics_adr_ranges"]["robot_physics_material"]["static_friction_range"]) == [0.6, 1.1]
for name in ("robot_physics_material", "object_physics_material"):
    event = getattr(cfg.events, name)
    assert event.func == CURRENT_RANGE_MATERIAL
    initial = record["physics_adr_initial_ranges"][name]
    assert {key: event.params[key] for key in initial} == initial
    assert cfg.adr_cfg_dict[name] == cfg.physics_adr_ranges[name]

# A run recorded with the retired opt-in window is refused, naming the key.
with pytest.raises(ScaffoldError, match="material_adr"):
    program_scaffold(
        task, "cpu", ["env.material_adr=dextrah.envs.program.material_window:RS_LIFT_MATERIAL_WINDOW"]
    )

# The simulator resolves the material func only when it builds its event manager.
assert "dextrah.adr.material_event" not in sys.modules
assert not any(name.startswith("isaaclab") for name in sys.modules)
print("KIT-FREE-MATERIAL-OK")
"""


def test_material_terms_scaffold_without_isaaclab() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _KIT_FREE_MATERIAL, "Dextrah-KukaAllegro-Pose-Lift-Program"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr: {result.stderr}"
    assert "KIT-FREE-MATERIAL-OK" in result.stdout


def _rs_lift_cfg() -> DextrahRizonSharpaLiftProgramEnvCfg:
    cfg = resolve_presets(DextrahRizonSharpaLiftProgramEnvCfg())
    cfg.scene.num_envs = NUM_ENVS
    cfg.sim.device = "cpu"
    cfg.num_adr_increments = 4
    cfg.min_steps_for_dr_change = 1
    return cfg


def _degenerate_cfg() -> DextrahRizonSharpaLiftProgramEnvCfg:
    # The tables are launch knobs: these in-place writes are what launch lines do.
    cfg = _rs_lift_cfg()
    for name, (initial, final) in RANGES.items():
        cfg.physics_adr_initial_ranges[name] = _entry(initial)
        cfg.physics_adr_ranges[name] = _entry(final)
    return cfg


class _MaterialView:
    max_shapes = 3

    def __init__(self) -> None:
        # Unwritten storage fails the comparison. Not negative: the randomizer keeps a
        # negative restitution, which encodes a compliant contact's stiffness.
        self.values = torch.full((NUM_ENVS, self.max_shapes, 3), float("nan"))

    def get_material_properties(self) -> wp.array:
        # PhysX returns a copy: writes must cross set_material_properties.
        return wp.from_torch(self.values.clone())

    def set_material_properties(self, values: wp.array, env_ids: wp.array) -> None:
        ids = wp.to_torch(env_ids)
        assert ids.dtype == torch.int32
        self.values[ids] = wp.to_torch(values)[ids]


# The material randomizer requires a BaseRigidObject. A virtual subclass
# implements precisely its storage surface without importing a Kit asset.
@BaseRigidObject.register
class _MaterialAsset:
    def __init__(self) -> None:
        self.root_view = _MaterialView()

    @property
    def num_bodies(self) -> int:
        return 1

    @property
    def body_names(self) -> list[str]:
        return ["body"]

    def find_bodies(
        self, name_keys: str | list[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        return [0], self.body_names


class _Scene(dict[str, _MaterialAsset]):
    num_envs = NUM_ENVS


def _material_env(cfg: DextrahRizonSharpaLiftProgramEnvCfg) -> SimpleNamespace:
    assemble_runtime_cfg(cfg)
    # Other physics terms need articulation storage unrelated to the material
    # contract. Keep the assembled material terms intact and use only their ADR.
    cfg.adr_cfg_dict = {
        "num_increments": cfg.num_adr_increments,
        **{name: cfg.adr_cfg_dict[name] for name in MATERIAL_TERMS},
    }
    env = SimpleNamespace(
        cfg=cfg,
        num_envs=NUM_ENVS,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        sim=SimpleNamespace(
            cfg=cfg.sim, physics_manager=type("PhysxManager", (), {}), is_playing=lambda: True
        ),
        scene=_Scene(robot=_MaterialAsset(), object=_MaterialAsset()),
    )
    env.event_manager = EventManager(
        {name: getattr(cfg.events, name) for name in MATERIAL_TERMS}, env
    )
    with build("material_adr", info=SimpleNamespace(device="cpu")) as graph:
        env.success = external("success", shape=())
        env.stepper = ADRStepperNodeCfg(**adr_boundary(cfg)).make(
            env, mean_success=env.success, name="adr_stepper"
        )
    env.success.set(torch.tensor(0.0))
    env.program = graph.program()
    return env


def _apply_reset(env: SimpleNamespace, ids: torch.Tensor) -> None:
    env.event_manager.apply("reset", env_ids=ids, global_env_step_count=0)
    env.program.reset(ids)


def _assert_materials(env: SimpleNamespace, level: int) -> None:
    fraction = level / env.cfg.num_adr_increments
    for asset, name in zip(("robot", "object"), MATERIAL_TERMS):
        initial, final = (torch.tensor(values) for values in RANGES[name])
        expected = initial + fraction * (final - initial)
        torch.testing.assert_close(
            env.scene[asset].root_view.values, expected.expand(NUM_ENVS, 3, 3)
        )


def test_material_terms_run_on_current_range_material() -> None:
    cfg = _rs_lift_cfg()
    validate_program_cfg(cfg)
    assemble_runtime_cfg(cfg)
    for name in MATERIAL_TERMS:
        term = getattr(cfg.events, name)
        assert term.func == CURRENT_RANGE_MATERIAL
        assert string_to_callable(term.func) is CurrentRangeRigidBodyMaterial
        assert term.params["num_buckets"] == 250
        assert term.min_step_count_between_reset == 0


def test_current_ranges_reach_material_storage_on_restore_and_advance() -> None:
    cfg = _degenerate_cfg()
    validate_program_cfg(cfg)
    freeze(cfg)
    env = _material_env(cfg)
    ids = torch.arange(NUM_ENVS, dtype=torch.int32)
    for level in (0, 2, cfg.num_adr_increments):
        env.stepper.set_num_increments(level)
        _apply_reset(env, ids)
        _assert_materials(env, level)

    # A successful partial reset advances ADR and refreshes every environment.
    env.stepper.set_num_increments(1)
    _apply_reset(env, ids)
    env.success.set(torch.tensor(1.0))
    _apply_reset(env, ids[1::2])
    assert env.stepper.num_increments() == 2
    _assert_materials(env, 2)


def test_task_materials_widen_from_fixed_to_declared_range() -> None:
    # The RS lift task as registered: 1.0 everywhere at level 0, then samples
    # inside the declared physics_adr_ranges at the last level.
    cfg = _rs_lift_cfg()
    validate_program_cfg(cfg)
    freeze(cfg)
    env = _material_env(cfg)
    ids = torch.arange(NUM_ENVS, dtype=torch.int32)
    env.stepper.set_num_increments(0)
    _apply_reset(env, ids)
    for asset in env.scene.values():
        torch.testing.assert_close(asset.root_view.values, torch.ones(NUM_ENVS, 3, 3))
    env.stepper.set_num_increments(cfg.num_adr_increments)
    _apply_reset(env, ids)
    for asset, name in zip(("robot", "object"), MATERIAL_TERMS):
        values = env.scene[asset].root_view.values
        for column, param in enumerate(PARAMS):
            lower, upper = cfg.physics_adr_ranges[name][param]
            assert bool(((values[..., column] >= lower) & (values[..., column] <= upper)).all())
        assert bool((values[..., 0] != 1.0).any())


@pytest.mark.parametrize("table", ["physics_adr_initial_ranges", "physics_adr_ranges"])
@pytest.mark.parametrize(
    "param,bounds",
    [
        ("static_friction_range", (-0.1, 1.0)),
        ("dynamic_friction_range", (1.0, 0.5)),
        ("restitution_range", (0.0, 1.1)),
        ("restitution_range", [0.9, 0.8]),
    ],
)
def test_validation_refuses_a_range_that_is_not_a_material(
    table: str, param: str, bounds: tuple[float, float] | list[float]
) -> None:
    # Launch lines hand ranges back as lists; both spellings are checked.
    cfg = _rs_lift_cfg()
    getattr(cfg, table)[MATERIAL_TERMS[1]][param] = bounds
    expected = f"{table}['{MATERIAL_TERMS[1]}']['{param}']={tuple(bounds)!r}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        validate_program_cfg(cfg)


@pytest.mark.parametrize("table", ["physics_adr_initial_ranges", "physics_adr_ranges"])
def test_validation_refuses_a_collection_range_that_is_not_a_material(table: str) -> None:
    # The clutter's objects are a collection, whose material term keeps its own func.
    cfg = resolve_presets(DextrahRizonSharpaClutterLiftProgramEnvCfg())
    assert cfg.physics_dr()[MATERIAL_TERMS[1]].func == COLLECTION_MATERIAL
    getattr(cfg, table)[MATERIAL_TERMS[1]]["restitution_range"] = (0.0, 1.1)
    expected = f"{table}['{MATERIAL_TERMS[1]}']['restitution_range']=(0.0, 1.1)"
    with pytest.raises(ValueError, match=re.escape(expected)):
        validate_program_cfg(cfg)


def test_record_carries_ranges_and_repeated_assembly_preserves_them() -> None:
    cfg = _degenerate_cfg()
    validate_program_cfg(cfg)
    record = cfg.to_dict()
    for name, (initial, final) in RANGES.items():
        assert record["physics_adr_initial_ranges"][name] == _entry(initial)
        assert record["physics_adr_ranges"][name] == _entry(final)
    freeze(cfg)
    assemble_runtime_cfg(cfg)
    first = {name: term.to_dict() for name, term in vars(cfg.events).items()}
    assemble_runtime_cfg(cfg)
    assert {name: term.to_dict() for name, term in vars(cfg.events).items()} == first
    assert cfg.physics_adr_initial_ranges == record["physics_adr_initial_ranges"]
    assert cfg.physics_adr_ranges == record["physics_adr_ranges"]
    for name in MATERIAL_TERMS:
        assert cfg.adr_cfg_dict[name] == record["physics_adr_ranges"][name]


# Literal material/event signatures stay independent of the cfg under test.
STANDARD_EVENTS = {
    "robot_physics_material": CURRENT_RANGE_MATERIAL,
    "robot_joint_stiffness_and_damping": mdp.randomize_actuator_gains,
    "robot_joint_friction": mdp.randomize_joint_parameters,
    "robot_joint_armature": mdp.randomize_joint_parameters,
    "object_physics_material": CURRENT_RANGE_MATERIAL,
    "object_scale_mass": mdp.randomize_rigid_body_mass,
}


@pytest.mark.parametrize("task_id", list_tasks())
def test_registered_materials_and_term_list(task_id: str) -> None:
    cfg = resolve_presets(gym.spec(task_id).kwargs["env_cfg_entry_point"](), selected=("physx",))
    validate_program_cfg(cfg)
    freeze(cfg)
    assemble_runtime_cfg(cfg)

    # Each material tuple is (asset, bodies, static range, dynamic range, restitution, buckets).
    materials = {
        "robot_physics_material": ("robot", ".*", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0), 250),
        "object_physics_material": ("object", ".*", (1.0, 1.0), (1.0, 1.0), (1.0, 1.0), 250),
    }
    expected_events = STANDARD_EVENTS.copy()
    if isinstance(cfg, DextrahDroidLiftProgramEnvCfg):
        # The Droid lift declares no armature range, so it builds no armature term.
        del expected_events["robot_joint_armature"]
    if isinstance(cfg, DextrahRizonSharpaClutterLiftProgramEnvCfg):
        # The clutter's objects are one collection, whose materials its own event writes.
        expected_events["object_physics_material"] = COLLECTION_MATERIAL
    for name in MATERIAL_TERMS:
        assert cfg.adr_cfg_dict[name] == cfg.physics_adr_ranges[name]
    actual_events = {
        name: term
        for name, term in vars(cfg.events).items()
        if not name.startswith("_") and term is not None
    }
    assert list(actual_events) == list(expected_events)
    assert {name: term.func for name, term in actual_events.items()} == expected_events
    for name, (
        asset,
        bodies,
        static_friction,
        dynamic_friction,
        restitution,
        buckets,
    ) in materials.items():
        term = actual_events[name]
        assert term.mode == "reset"
        assert term.min_step_count_between_reset == 0
        assert term.to_dict()["params"] == {
            "asset_cfg": SceneEntityCfg(asset, body_names=bodies).to_dict(),
            "static_friction_range": static_friction,
            "dynamic_friction_range": dynamic_friction,
            "restitution_range": restitution,
            "num_buckets": buckets,
        }
