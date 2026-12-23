"""The Kit-free deploy surface must import WITHOUT Isaac Lab.

Robot machines run the program robot host and its scaffold with no
isaaclab/omni/Kit installed — every module on that path must route
through dextrah.compat.isaaclab_cfg. The property has silently regressed
TWICE (branch rebases/resets reverting compat imports to direct isaaclab
ones; found both times only at cell bring-up)
because a dev machine with Isaac Lab installed never exercises it: direct
imports work here and die on the robot.

Mechanism: a subprocess installs a meta-path blocker that raises
ImportError for isaaclab/isaacsim/omni/carb, then walks the exact
deploy path: register program tasks, instantiate the distill cfg, build
the program scaffold, and enter the program robot CLI. Registration
and the Viser scene import also block pxr; the utility package and tactile
image conversion additionally block torch, warp and fabrics_sim. Scaffold
construction needs pxr to parse the robot's USD through fabrics-sim. The
single-process images currently install Warp but do not explicitly install
Newton or a USD runtime; these import checks do not qualify those image builds.
"""

import dataclasses
import json
import subprocess
import sys

import pytest

from dextrah.compat import _isaaclab_stubs
from dextrah.compat.isaaclab_cfg import HAS_ISAACLAB
from dextrah.compat.isaaclab_presets import HAS_NATIVE_PRESET_RESOLVER
from tests.program.newton_capacity import CAPACITY_OVERRIDE

LIFT_STUDENT = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
RS_STUDENT = "Dextrah-RizonSharpa-Lift-Distill-Program"

needs_native_preset_resolver = pytest.mark.skipif(
    not HAS_NATIVE_PRESET_RESOLVER,
    reason="the native export comparison and stub inventory need Isaac Lab's preset resolver",
)

_KIT_BLOCKER = r'''
import sys

# pxr (usd-core) is not Kit: a USD-backed profile parses its model at scaffold.
_KIT_ROOTS = ("isaaclab", "isaacsim", "omni", "carb")


class KitBlockedImport(ImportError):
    """Raised by the blocker alone, so a caller can tell a blocked Kit import from any
    other ImportError (a renamed helper, a missing package) and let those fail loudly."""


class _KitBlocker:
    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root in _KIT_ROOTS:
            raise KitBlockedImport(
                f"BLOCKED (Kit-free deploy surface test): {name} — this "
                f"module must not be imported on the deploy path; route "
                f"through dextrah.compat.isaaclab_cfg")
        return None

sys.meta_path.insert(0, _KitBlocker())
'''

_BLOCKER = (
    _KIT_BLOCKER
    + r"""
# The exact robot-side sequence (program_scaffold, Kit-free):
import gymnasium as gym
import dextrah.envs

task = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
dextrah.envs.register_task(task)
# Deployment binds its run's recorded pins first; with no run, fabrics-sim's pins of the robot.
from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
cfg = gym.spec(task).kwargs["env_cfg_entry_point"]()
cfg.scene.num_envs = 1

from dextrah.deployment.program import launch as program_launch
from dextrah.deployment.program.scaffold import program_scaffold
import dextrah.deployment.camera_feeds
import dextrah.deployment.program.feeds
env = program_scaffold(task, "cpu", [])
assert env.num_envs == 1 and env.profile is not None

# main imports the robot's dependencies before parsing; help exits before it opens devices.
try:
    program_launch.main(["--help"])
except SystemExit as exc:
    assert exc.code == 0, exc.code
else:
    raise AssertionError("Program robot help did not exit")

# and the scaffold cfg must be RESOLVED on this path too: the Kit-free
# resolve_presets fallback replaces the renderer preset with a leaf that
# answers renderer_type (the task's construction-time gate reads it)
from dextrah.compat.isaaclab_cfg import PresetCfg
assert not isinstance(env.cfg.renderer_cfg, PresetCfg), type(env.cfg.renderer_cfg)
assert env.cfg.renderer_cfg.renderer_type == "isaac_rtx"

# Deployment passes the native resolver's bookkeeping keywords; the Kit-free
# resolver takes the same call and resolves the active tree in place.
from dextrah.compat.isaaclab_presets import HAS_NATIVE_PRESET_RESOLVER, resolve_active_presets
assert not HAS_NATIVE_PRESET_RESOLVER
cfgs = {"env": cfg}
assert resolve_active_presets(
    cfgs, (), {}, strict_explicit=False,
    consumed_explicit=set(), on_selected=None,
) is cfgs
assert cfgs["env"] is cfg
assert not isinstance(cfg.renderer_cfg, PresetCfg), type(cfg.renderer_cfg)
# a SERVED run's recorded configuration replays Kit-free as well: the
# robot host has no native active-tree resolver, so the saved tokens go
# through the fallback (selected presets, then the scalar overrides)
served = program_scaffold(
    task, "cpu", ["env.cameras.left.img_width=80", "env.start_at_max_adr=True"])
assert served.cfg.cameras["left"].img_width == 80, served.cfg.cameras["left"].img_width
assert served.cfg.start_at_max_adr is True
assert served.cfg.renderer_cfg.renderer_type == "isaac_rtx"
for module in (
    "dextrah.deployment.program.sim_worker",
    "dextrah.deployment.play_robot",
    "dextrah.deployment.policy_driver",
    "dextrah.deployment.program.host",
):
    assert module in sys.modules, f"Program robot import was not checked: {module}"
print("KIT-FREE-SURFACE-OK")
"""
)


def test_deploy_surface_imports_without_isaaclab():
    result = subprocess.run(
        [sys.executable, "-c", _BLOCKER], capture_output=True, text=True, timeout=300
    )
    assert "KIT-FREE-SURFACE-OK" in result.stdout, (
        "Kit-free deploy surface broken — something on the "
        "register_task/program_scaffold/program robot path imports Isaac Lab directly "
        "instead of dextrah.compat.isaaclab_cfg:\n"
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-1500:]}"
    )


def test_program_deploy_path_imports_without_cortex() -> None:
    # The cortex package is not a dependency: the program hosts and the sim plant import
    # without it.
    script = """
import sys
sys.modules["cortex"] = None
import dextrah.deployment.launch
import dextrah.deployment.program.launch
import dextrah.deployment.program.sim_worker
import dextrah.deployment.program.host
import dextrah.deployment.play_robot
print("CORTEX-FREE-OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0 and "CORTEX-FREE-OK" in result.stdout, (
        f"exit {result.returncode}\nstderr: {result.stderr[-1500:]}"
    )


@pytest.mark.parametrize("surface", ["utilities", "observer", "registrations"])
def test_deploy_import_boundaries(surface: str) -> None:
    """Registration and observer imports need neither Kit nor a USD parser."""
    scripts = {
        "utilities": """
_KIT_ROOTS += ("pxr", "torch", "warp", "fabrics_sim")
from dextrah.deployment.tactile_image import tactile_maps_to_rgb
""",
        "observer": """
_KIT_ROOTS += ("pxr",)
import dextrah.deployment.viser_scene
""",
        "registrations": """
_KIT_ROOTS += ("pxr",)
import gymnasium as gym
from dextrah.envs import list_tasks
from dextrah.envs.program_env_cfg import ProgramEnvCfg

tasks = list_tasks()
assert tasks
for task in tasks:
    spec = gym.spec(task)
    assert spec.entry_point == "dextrah.envs.dex_program_env:DexProgramEnv", task
    assert issubclass(spec.kwargs["env_cfg_entry_point"], ProgramEnvCfg), task
    assert spec.disable_env_checker, task
""",
    }
    result = subprocess.run(
        [sys.executable, "-c", _KIT_BLOCKER + scripts[surface]],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_NEWTON_SCAFFOLD = (
    _KIT_BLOCKER
    + r"""
# A Newton run reconstructs on the robot: validation picks the graph-safe manager
# by import path, never by importing it.
from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.envs import register_task

task = "Dextrah-RizonSharpa-Lift-Program"
register_task(task)
bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
for renderer in (None, "ovrtx", "newton_renderer"):
    overrides = ["physics=newton_mjwarp", CAPACITY_OVERRIDE] + ([f"renderer={renderer}"] if renderer else [])
    env = program_scaffold(task, "cpu", overrides)
    physics = env.cfg.sim.physics
    capture = "dextrah.newton.capture:NewtonGraphSafeMJWarpManager"
    assert physics.class_type == capture, physics.class_type
    assert physics.solver_cfg.class_type == "isaaclab_newton.physics.mjwarp_solver:MJWarpSolver"
assert "dextrah.newton.capture" not in sys.modules
print("KIT-FREE-NEWTON-SCAFFOLD-OK")
"""
)


def test_newton_capture_renderers_scaffold_without_isaaclab():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _NEWTON_SCAFFOLD.replace("CAPACITY_OVERRIDE", repr(CAPACITY_OVERRIDE)),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "KIT-FREE-NEWTON-SCAFFOLD-OK" in result.stdout, (
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-1500:]}"
    )


def test_native_physics_configs_do_not_require_the_retired_package_alias() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["isaaclab_physx"] = None
from dextrah.compat import isaaclab_cfg
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
assert isaaclab_cfg.HAS_ISAACLAB
assert isaaclab_cfg.PhysxCfg is PhysxCfg
assert isaaclab_cfg.IsaacRtxRendererCfg is IsaacRtxRendererCfg
""",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_partial_isaaclab_install_does_not_silently_stub_physics():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
from dextrah.compat import isaaclab_cfg
assert isaaclab_cfg.HAS_ISAACLAB
for name in list(sys.modules):
    if name == "isaaclab_isaacsim" or name.startswith("isaaclab_isaacsim."):
        del sys.modules[name]
sys.modules["isaaclab_isaacsim"] = None
try:
    importlib.reload(isaaclab_cfg)
except ImportError as exc:
    assert "isaaclab_isaacsim" in str(exc), str(exc)
else:
    raise AssertionError("Partial IsaacLab install silently substituted physics stubs")
""",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_partial_isaaclab_install_does_not_silently_stub_ovrtx():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib
import sys
from dextrah.compat import isaaclab_cfg
assert isaaclab_cfg.HAS_ISAACLAB
for name in list(sys.modules):
    if name == "isaaclab_ov" or name.startswith("isaaclab_ov."):
        del sys.modules[name]
sys.modules["isaaclab_ov"] = None
try:
    importlib.reload(isaaclab_cfg)
except ImportError as exc:
    assert "isaaclab_ov" in str(exc), str(exc)
else:
    raise AssertionError("Partial IsaacLab install silently substituted OVRTX stubs")
""",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ── the Kit-free cfg stubs carry their native counterparts' fields ─────────

_PLAIN = (type(None), bool, int, float, str, tuple, list, dict, slice)

# dex-scale's patches/isaaclab-stage-reuse.patch adds this SimulationCfg field. dex also runs on
# a stock Isaac Lab without it, so the stub's field mirrors only an Isaac Lab that carries it.
_STAGE_REUSE_FIELD = "enable_stage_reuse"


def _field_values(cfg) -> dict[str, object]:
    """A cfg instance's fields and their values (the defaults, for a default instance)."""
    return {field.name: getattr(cfg, field.name) for field in dataclasses.fields(type(cfg))}


def _assert_mirrors(stub, native, path: str) -> None:
    """Same field names; same plain defaults; nested cfg defaults mirrored recursively; a
    required (MISSING) field required on both sides. A native default that is a type or a
    function has no Kit-free counterpart and is not compared."""
    stub_fields, native_fields = _field_values(stub), _field_values(native)
    if isinstance(stub, _isaaclab_stubs.SimulationCfg) and _STAGE_REUSE_FIELD not in native_fields:
        del stub_fields[_STAGE_REUSE_FIELD]
    assert set(stub_fields) == set(native_fields), (
        f"{path}: stub fields {sorted(set(stub_fields) ^ set(native_fields))} differ"
    )
    for name, native_default in native_fields.items():
        stub_default = stub_fields[name]
        here = f"{path}.{name}"
        if type(native_default) is type(dataclasses.MISSING):
            assert type(stub_default) is type(dataclasses.MISSING), here
        elif dataclasses.is_dataclass(native_default):
            assert dataclasses.is_dataclass(stub_default), here
            _assert_mirrors(stub_default, native_default, here)
        elif isinstance(native_default, _PLAIN):
            assert stub_default == native_default, (here, stub_default, native_default)


@needs_native_preset_resolver
def test_stub_cfg_fields_match_isaac_lab():
    """Every Kit-free stub carries exactly its Isaac Lab counterpart's dataclass fields with
    the native defaults, so a recorded ``env.*`` override replays onto the same shape on a
    robot host; a field Isaac Lab adds or renames fails here instead of at a cell bring-up."""
    import isaaclab.cloner.cloner_cfg
    import isaaclab.envs.common
    import isaaclab.sim.spawners.materials.physics_materials_cfg
    import isaaclab_newton.physics.newton_manager_cfg
    from isaaclab_tasks.utils import PresetCfg
    from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

    from dextrah.compat import _isaaclab_stubs as stubs
    from dextrah.compat import isaaclab_cfg as native

    pairs = {
        "DirectRLEnvCfg": native.DirectRLEnvCfg,
        "SimulationCfg": native.SimulationCfg,
        "InteractiveSceneCfg": native.InteractiveSceneCfg,
        "ArticulationCfg": native.ArticulationCfg,
        "ImplicitActuatorCfg": native.ImplicitActuatorCfg,
        "EventTermCfg": native.EventTermCfg,
        "SceneEntityCfg": native.SceneEntityCfg,
        "RendererCfg": native.RendererCfg,
        "ArticulationRootPropertiesCfg": native.ArticulationRootPropertiesCfg,
        "CollisionPropertiesCfg": native.CollisionPropertiesCfg,
        "JointDrivePropertiesCfg": native.JointDrivePropertiesCfg,
        "RigidBodyPropertiesCfg": native.RigidBodyPropertiesCfg,
        "RigidBodyMaterialCfg": native.RigidBodyMaterialCfg,
        "PhysxCfg": native.PhysxCfg,
        "IsaacRtxRendererCfg": native.IsaacRtxRendererCfg,
        "IsaacRtxRendererGlobalSettingsCfg": native.IsaacRtxRendererGlobalSettingsCfg,
        "OVRTXRendererCfg": native.OVRTXRendererCfg,
        "NewtonWarpRendererCfg": native.NewtonWarpRendererCfg,
        "NewtonCfg": native.NewtonCfg,
        "MJWarpSolverCfg": native.MJWarpSolverCfg,
        "NewtonCollisionPipelineCfg": native.NewtonCollisionPipelineCfg,
        "PresetCfg": PresetCfg,
        "MultiBackendRendererCfg": MultiBackendRendererCfg,
        # nested defaults of the above, with no compat name of their own
        "ViewerCfg": isaaclab.envs.common.ViewerCfg,
        "CloneCfg": isaaclab.cloner.cloner_cfg.CloneCfg,
        "RigidBodyMaterialBaseCfg": isaaclab.sim.spawners.materials.physics_materials_cfg.RigidBodyMaterialBaseCfg,
        "NewtonShapeCfg": isaaclab_newton.physics.newton_manager_cfg.NewtonShapeCfg,
        # the sim_utils spawner cfg the task cfg trees hold (the robot's spawn)
        "UsdFileCfg": native.sim_utils.UsdFileCfg,
    }
    mismatches = []
    for name, native_cls in pairs.items():
        stub_cls = getattr(stubs, name)
        assert stub_cls is not native_cls, name
        try:
            _assert_mirrors(_instance(stub_cls), _instance(native_cls), name)
        except AssertionError as exc:
            mismatches.append(str(exc))
    assert not mismatches, "\n".join(mismatches)
    _assert_mirrors(
        _instance(stubs.ArticulationCfg.InitialStateCfg),
        _instance(native.ArticulationCfg.InitialStateCfg),
        "ArticulationCfg.InitialStateCfg",
    )


def _stock_simulation_cfg(without: str) -> object:
    """A default ``SimulationCfg`` shaped like the stub's, lacking the field ``without``."""
    stub = _isaaclab_stubs.SimulationCfg()
    fields = [
        (
            f.name,
            f.type,
            dataclasses.field(default_factory=lambda value=getattr(stub, f.name): value),
        )
        for f in dataclasses.fields(stub)
        if f.name != without
    ]
    return dataclasses.make_dataclass("SimulationCfg", fields)()


def test_stub_simulation_cfg_mirrors_a_stock_isaac_lab():
    """An Isaac Lab without dex-scale's stage-reuse patch lacks exactly the stage-reuse field,
    and the stub still mirrors it; any other missing field still fails."""
    stub = _isaaclab_stubs.SimulationCfg()
    _assert_mirrors(stub, _stock_simulation_cfg(without=_STAGE_REUSE_FIELD), "SimulationCfg")
    with pytest.raises(AssertionError, match=r"\['render_interval'\] differ"):
        _assert_mirrors(stub, _stock_simulation_cfg(without="render_interval"), "SimulationCfg")


def _instance(cls):
    """A default instance: required fields are passed as MISSING, as the configclass allows."""
    required = {
        f.name: dataclasses.MISSING
        for f in dataclasses.fields(cls)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    return cls(**required)


def test_stub_event_term_takes_the_import_path_func_its_manager_resolves():
    """The program env sets material terms' ``func`` to an import path so the robot side never
    imports Isaac Lab; a node cfg holding the stub term must validate it, as it validates a
    callable."""
    from dex_tensors.engine import NodeCfg

    from dextrah.compat import _isaaclab_stubs as stubs
    from dextrah.envs.program_env_cfg import CURRENT_RANGE_MATERIAL

    @dataclasses.dataclass(kw_only=True)
    class ProbeCfg(NodeCfg):
        event_terms: dict[str, stubs.EventTermCfg]

    for func in (CURRENT_RANGE_MATERIAL, print):
        ProbeCfg(event_terms={"material": stubs.EventTermCfg(func=func, mode="reset")})
    with pytest.raises(TypeError, match=r"ProbeCfg\.event_terms\.EventTermCfg\.func: expected"):
        ProbeCfg(event_terms={"material": stubs.EventTermCfg(func=1, mode="reset")})


# ── the compat seam holds by check, not by convention ──────────────────────

_PUBLIC_NAMES = r"""
import importlib
import json

module = importlib.import_module(MODULE)
print("NAMES " + json.dumps(sorted(name for name in dir(module) if not name.startswith("_"))))
"""


def _public_names(module: str, kit_free: bool, native_flag: str) -> list[str]:
    """The public names a compat module binds, in a fresh subprocess: Kit-free behind the
    blocker, or native with the flag the module's native branch depends on asserted — after
    the listing, since importing the flag modules first would bind them as attributes of the
    compat package and skew its listing."""
    native_check = (
        f"from dextrah.compat.isaaclab_cfg import HAS_ISAACLAB\n"
        f"from dextrah.compat.isaaclab_presets import HAS_NATIVE_PRESET_RESOLVER\n"
        f"assert {native_flag}, {native_flag!r}\n"
    )
    script = (
        (_KIT_BLOCKER if kit_free else "")
        + _PUBLIC_NAMES.replace("MODULE", repr(module))
        + ("" if kit_free else native_check)
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, (
        f"{module} kit_free={kit_free}\nstdout: {result.stdout[-800:]}\nstderr: {result.stderr[-2500:]}"
    )
    # Native libraries may flush their startup banners after Python's JSON line.
    return json.loads(result.stdout.rsplit("NAMES ", 1)[1].splitlines()[0])


# the compat package and isaaclab_cfg take their native branch when Isaac Lab's cfg classes
# import (HAS_ISAACLAB); isaaclab_presets' resolver pair takes its native branch only with the
# hydra extras (HAS_NATIVE_PRESET_RESOLVER) — each comparison needs ITS native branch
needs_isaac_lab_cfg_classes = pytest.mark.skipif(
    not HAS_ISAACLAB, reason="comparing the native import branch needs Isaac Lab's cfg classes"
)


@pytest.mark.parametrize(
    "module,native_flag",
    [
        pytest.param("dextrah.compat", "HAS_ISAACLAB", marks=needs_isaac_lab_cfg_classes),
        pytest.param(
            "dextrah.compat.isaaclab_cfg", "HAS_ISAACLAB", marks=needs_isaac_lab_cfg_classes
        ),
        pytest.param(
            "dextrah.compat.isaaclab_presets",
            "HAS_NATIVE_PRESET_RESOLVER",
            marks=needs_native_preset_resolver,
        ),
    ],
)
def test_compat_modules_export_the_same_names_on_both_hosts(module, native_flag):
    """A compat module's docstring tells deploy code to import FROM IT on both hosts, so a name
    it binds on one import branch only is a trap: a deploy module importing it passes the
    Kit-free surface test and breaks on the other host. The public names must be identical."""
    assert _public_names(module, True, native_flag) == _public_names(module, False, native_flag)


# the one-name mirror rests on a rule: no task cfg tree holds a sim_utils cfg other than the
# robot's UsdFileCfg (node code constructs the rest at Isaac build time). Build every task
# that constructs Kit-free and walk its cfg tree for the field-less StubCfg the stub module
# mints for everything it does not mirror.
_STUB_WALK = r"""
import json
from collections.abc import Mapping

import gymnasium as gym

import dextrah.envs
from dextrah.compat._isaaclab_stubs import StubCfg

_LEAF = (str, bytes, int, float, bool, type(None), type)


def _items(obj):
    if isinstance(obj, Mapping):
        return list(obj.items())
    if isinstance(obj, (list, tuple)):
        return list(enumerate(obj))
    return [(name, value) for name, value in vars(obj).items() if not name.startswith("_")]


def _stub_paths(cfg):
    found, visited, stack = [], set(), [("", cfg)]
    while stack:
        path, obj = stack.pop()
        if isinstance(obj, _LEAF) or id(obj) in visited:
            continue
        visited.add(id(obj))
        if isinstance(obj, StubCfg):
            found.append(f"{path} ({type(obj).__name__})")
            continue
        if not (isinstance(obj, (Mapping, list, tuple)) or hasattr(obj, "__dict__")):
            continue
        for key, value in _items(obj):
            stack.append((f"{path}.{key}" if path else str(key), value))
    return sorted(found)


report = {"constructed": {}, "blocked": {}}
for task in (TASKS if TASKS is not None else dextrah.envs.list_tasks()):
    try:
        dextrah.envs.register_task(task)
        cfg = gym.spec(task).kwargs["env_cfg_entry_point"]()
    except KitBlockedImport as exc:
        # the blocker's own refusal: this task's cfg module needs Isaac Lab. Any other
        # ImportError is a real failure of the cfg module and propagates.
        report["blocked"][task] = str(exc).splitlines()[0]
        continue
    report["constructed"][task] = _stub_paths(cfg)
print("STUB-WALK " + json.dumps(report))
"""


def _stub_walk(tasks: list[str] | None = None, prologue: str = "") -> subprocess.CompletedProcess:
    """One Kit-free walk subprocess over ``tasks`` (every registered task when None); the
    prologue runs after the blocker is installed and before anything of dextrah is imported."""
    script = _KIT_BLOCKER + prologue + _STUB_WALK.replace("TASKS", repr(tasks))
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=900
    )


def test_no_kit_free_task_cfg_tree_holds_a_minted_stub():
    """Every task cfg that constructs without Isaac Lab holds no minted ``StubCfg``: a
    ``sim_utils`` cfg entering a cfg tree would construct fine Kit-free and refuse a recorded
    ``env.<path>`` override only on the robot, so it fails here instead. The two deploy
    students must be among the constructed tasks, or the walk proved nothing."""
    result = _stub_walk()
    assert result.returncode == 0, (
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-2500:]}"
    )
    report = json.loads(result.stdout.rsplit("STUB-WALK ", 1)[1].splitlines()[0])
    assert {LIFT_STUDENT, RS_STUDENT} <= set(report["constructed"]), report["blocked"]
    held = {task: paths for task, paths in report["constructed"].items() if paths}
    assert held == {}, (
        f"minted StubCfg instances in Kit-free cfg trees ({len(report['constructed'])} tasks "
        f"constructed, {len(report['blocked'])} not constructible Kit-free): {held}"
    )


def test_stub_walk_reports_a_cfg_tree_that_holds_a_minted_stub():
    """The walk sees what it is for: with the ``UsdFileCfg`` mirror removed, the robot's spawn
    is a minted stub again and the walk names it by path and class."""
    unmirror = (
        "from dextrah.compat import _isaaclab_stubs, isaaclab_cfg\n"
        "isaaclab_cfg.sim_utils = _isaaclab_stubs.StubModule("
        "'isaaclab.sim', attrs_are_cfgs=True, mirrored={})\n"
    )
    result = _stub_walk([LIFT_STUDENT], unmirror)
    assert result.returncode == 0, result.stderr[-2500:]
    report = json.loads(result.stdout.rsplit("STUB-WALK ", 1)[1].splitlines()[0])
    assert report["constructed"] == {LIFT_STUDENT: ["robot_cfg.spawn (UsdFileCfg)"]}


def test_stub_walk_fails_on_an_import_error_that_is_not_the_blockers():
    """Only the blocker's own refusal marks a task as not Kit-free-constructible; a renamed
    helper or a missing package in a cfg module is a real failure and the walk propagates
    it instead of recording the task as blocked."""
    broken = (
        "import dextrah.envs\n"
        "def _broken(task):\n"
        "    raise ImportError('cannot import name renamed_helper from dextrah.example')\n"
        "dextrah.envs.register_task = _broken\n"
    )
    result = _stub_walk([LIFT_STUDENT], broken)
    assert result.returncode != 0
    assert "cannot import name renamed_helper" in result.stderr
    assert "STUB-WALK" not in result.stdout
