"""The task-case registry behind the generic Kit-free suite.

A case is data: the registered gym id, how to construct its env cfg, the robot cell it was
built for, its role layouts, the names of its deployed processes and the Kit-free values that
stand in for the simulator's declared outputs. Discovery imports every module under ``cases/``
and takes its ``CASE``, then holds the set of ids against the registered program tasks
(``list_tasks``, the hosts' own list): a module declaring
any other number of cases, two modules declaring one id, a registered program task without a
module, or a module for an id the registry does not hold, is an error, never a skip.
``fake_env_for`` is the Kit-free env every case builds on. Insertion specs carry
portable asset-tree references. A mesh source's USD bounds are a fixed stand-in
(``mesh_usd_bounds``).
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from dextrah.compat.isaaclab_cfg import resolve_presets
from dextrah.envs import list_tasks
from dextrah.envs.program_env_cfg import program_physics_backend
from dextrah.nodes.scene import mesh_object
from dextrah.program.obs_layout import RoleObs
from dextrah.robots.base import RobotProfile
from dextrah.robots.cell import RobotCellCfg

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

NUM_ENVS = 4
CASES_DIR = Path(__file__).with_name("cases")
CASES_PACKAGE = "tests.program.cases"
# A CPU mesh library's USD bounds (the `mesh_usd_bounds` stand-in), metres.
MESH_USD_HALF_EXTENTS = (0.03, 0.03, 0.03)


@dataclass(frozen=True)
class TaskCase:
    """One registered program task the generic suite runs over.

    ``cut_values(num_envs)`` returns one tensor per simulator-side output the graph reads,
    keyed ``node.attr``; the suite pins them and asserts the dict covers exactly the declared
    simulator inputs. ``deploy_ids`` names the robot processes of the task's deployment plan in
    plan order; empty for a task that declares ``NO_DEPLOY``.
    """

    id: str
    cfg_factory: Callable[[], ProgramEnvCfg]
    cell: RobotCellCfg
    layouts: RoleObs
    deploy_ids: tuple[str, ...]
    cut_values: Callable[[int], dict[str, torch.Tensor]]


def fake_env_for(cfg: ProgramEnvCfg, num_envs: int = NUM_ENVS) -> SimpleNamespace:
    """The Kit-free env a registered program cfg builds on: ``num_envs`` envs on the CPU with
    each preset the cfg still holds resolved to its default, as a host without a selection
    resolves it (a leaf a test selected first stays); the cfg is sized in place. The episode
    horizon is the cfg's, derived the way Isaac Lab's ``DirectRLEnv.max_episode_length``
    derives it; the physics backend is the one ``DexProgramEnv`` reads from the cfg, and
    ``program_task`` starts None as ``DexProgramEnv.__init__`` sets it before the build."""
    cfg.scene.num_envs = num_envs
    cfg.sim.device = "cpu"
    resolve_presets(cfg)
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_urdf()
    return SimpleNamespace(
        cfg=cfg,
        profile=profile,
        num_envs=num_envs,
        device="cpu",
        physics_backend=program_physics_backend(cfg),
        program_task=None,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        max_episode_length=math.ceil(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation)),
    )


def registered_program_task_ids() -> tuple[str, ...]:
    """Every program task the hosts list (``list_tasks``, which registers each of them), in
    gym-id order — the one list a task must be in to launch, never a second hand list."""
    return tuple(list_tasks())


def discover_cases() -> tuple[TaskCase, ...]:
    """Every ``CASE`` under ``cases/``, in file order — one per registered program task.
    A registered program task with no case module, or a module for an id the registry
    does not hold as a program task, is an error, never a skip."""
    cases: dict[str, TaskCase] = {}
    for path in sorted(CASES_DIR.glob("*.py")):
        if path.name == "__init__.py":
            continue
        module = importlib.import_module(f"{CASES_PACKAGE}.{path.stem}")
        declared = [name for name, value in vars(module).items() if isinstance(value, TaskCase)]
        if declared != ["CASE"]:
            raise TypeError(
                f"{path.name}: a case module declares exactly one TaskCase, named CASE; "
                f"found {declared or 'none'}"
            )
        case = module.CASE
        if case.id in cases:
            raise ValueError(f"{path.name}: case id {case.id!r} is already declared")
        cases[case.id] = case
    if not cases:
        raise ValueError(f"no task cases under {CASES_DIR}")
    registered = set(registered_program_task_ids())
    uncovered = sorted(registered - cases.keys())
    if uncovered:
        raise ValueError(
            f"registered program task(s) without a case module under {CASES_DIR}: {uncovered}"
        )
    unregistered = sorted(cases.keys() - registered)
    if unregistered:
        raise ValueError(
            f"case module(s) for id(s) list_tasks does not hold as program tasks: {unregistered}"
        )
    return tuple(cases.values())


CASES = discover_cases()


@pytest.fixture(params=CASES, ids=[case.id for case in CASES])
def task_case(request: pytest.FixtureRequest) -> TaskCase:
    return request.param


@pytest.fixture(scope="module", params=CASES, ids=[case.id for case in CASES])
def module_case(request: pytest.FixtureRequest) -> Iterator[tuple[TaskCase, pytest.MonkeyPatch]]:
    """A case and a patch that live while a module runs that case's tests (pytest groups them):
    a module builds what its read-only checks of the case share under the patch, with the CPU
    stand-ins every test gets, and the patch's seams are undone when the case ends. A test that
    pins, drives or mutates a program builds its own from ``task_case``."""
    with pytest.MonkeyPatch.context() as patch:
        _mesh_usd_bounds(patch)
        yield request.param, patch


@pytest.fixture(autouse=True)
def mesh_usd_bounds(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A CPU test's mesh library has no stage to measure: the USD bounds a mesh source's
    first reset reads are ``MESH_USD_HALF_EXTENTS`` (``fakes.fake_mesh_library``); a ``gpu``
    test reads the USDs."""
    if request.node.get_closest_marker("gpu") is None:
        _mesh_usd_bounds(monkeypatch)


def _mesh_usd_bounds(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(mesh_object, "_usd_half_extents_m", lambda path: MESH_USD_HALF_EXTENTS)
