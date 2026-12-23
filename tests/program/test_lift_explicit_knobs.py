"""Explicit lift timing and spawn choices reach every registered lift program.

The registry walk checks the wrench cadence and derived Fabric timing on each
lift cfg, and rejects an unclassified family so new tasks cannot evade coverage.
Mesh spawn centers are required without a spawn frame and refused alongside one.
"""

import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import pytest

import dextrah.envs as dextrah_envs
from dextrah.envs.droid.lift.program_env_cfg import (
    DextrahDroidLiftDistillProgramEnvCfg,
    DextrahDroidLiftProgramEnvCfg,
)
from dextrah.envs.kuka_allegro.cspace_reposing.program_env_cfg import (
    DextrahKukaAllegroCspaceReposingProgramEnvCfg,
)
from dextrah.envs.kuka_allegro.insertion.fmb.program_env_cfg import (
    DextrahKukaAllegroCspaceFMBProgramEnvCfg,
)
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftDistillStateProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaClutterLiftProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.cspace_reposing.program_env_cfg import (
    DextrahRizonSharpaCspaceReposingProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.insertion.insertion_base import (
    RizonSharpaInsertionProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import (
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
)
from dextrah.nodes.scene.mesh_object import MeshObjectSourceNodeCfg
from dextrah.program.mesh_colliders import AuthoredMeshHull
from tests.program.conftest import fake_env_for, registered_program_task_ids
from tests.program.test_mesh_spawn_frame import LIFT_CENTRE, PEG_PHYSICS, frame
from tests.program.test_program_env_cfg import MinimalProgramCfg

if TYPE_CHECKING:
    from dextrah.envs.program_env_cfg import ProgramEnvCfg

TRIGGER_EVERY = 60  # control steps between perturbation draws
FABRIC_DECIMATION = 2  # Fabric steps at a 1/60 s policy period
FABRIC_TIME_DILATION = 2.0  # GLOBAL_FABRIC_TIME_DILATION, src/dextrah/fabric/timing.py
# The lift cfgs: a registered program task is a lift when its env cfg entry point IS one of
# these classes — declared here, never inferred from a base class. The pins built on the walk
# read lift-only cfg fields and assert the lift family's literals, so another program family
# is left to its own pins — by listing its cfg root below; a cfg on neither list fails the
# walk by name, never a skip, so a new subclass of a lift cfg forces a decision here.
LIFT_CFGS = (
    DextrahKukaAllegroLiftProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftDistillStateProgramEnvCfg,
    DextrahKukaAllegroLiftDistillDepthProgramEnvCfg,
    DextrahRizonSharpaLiftProgramEnvCfg,
    DextrahRizonSharpaLiftDistillProgramEnvCfg,
    DextrahRizonSharpaLiftDistillLeftWristProgramEnvCfg,
    DextrahDroidLiftProgramEnvCfg,
    DextrahDroidLiftDistillProgramEnvCfg,
)
# The KA FMB insertion teachers, pinned in test_task_insertion.py; the RS insertion base holds
# the RS FMB teachers (test_task_insertion.py) and the post-training insertion teachers
# (test_rs_insertion_specs.py).
# The reposing roots hold each robot's reposing variants, pinned in test_task_reposing.py.
# The clutter root holds the clutter lift and its foveated task, whose scene is a clutter of
# catalog objects with no single-object spawn knobs, pinned in test_task_clutter_lift.py.
NON_LIFT_CFG_ROOTS = (
    DextrahKukaAllegroCspaceFMBProgramEnvCfg,
    RizonSharpaInsertionProgramEnvCfg,
    DextrahKukaAllegroCspaceReposingProgramEnvCfg,
    DextrahRizonSharpaCspaceReposingProgramEnvCfg,
    DextrahRizonSharpaClutterLiftProgramEnvCfg,
)


def _entry_point(task_id: str) -> type:
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]


def registered_lift_ids() -> tuple[str, ...]:
    """The registered program tasks whose cfg is a declared lift (``LIFT_CFGS``), so a lift is
    pinned the day it is registered. A task whose cfg is neither a listed lift nor on a
    ``NON_LIFT_CFG_ROOTS`` root fails the walk naming its id and cfg, so a new family or a new
    lift subclass forces a decision here instead of dropping out (or in); a cfg on both lists
    fails as well, and an empty walk is an error, never a skip."""
    lifts, unlisted, both = [], [], []
    for task_id in registered_program_task_ids():
        cfg_cls = _entry_point(task_id)
        is_lift = cfg_cls in LIFT_CFGS
        is_non_lift = issubclass(cfg_cls, NON_LIFT_CFG_ROOTS)
        if is_lift and is_non_lift:
            both.append(f"{task_id} ({cfg_cls.__name__})")
        elif is_lift:
            lifts.append(task_id)
        elif not is_non_lift:
            unlisted.append(f"{task_id} ({cfg_cls.__name__})")
    if both:
        raise ValueError(
            f"registered program tasks declared both lift and non-lift: {', '.join(both)}"
        )
    if unlisted:
        raise ValueError(
            "registered program tasks neither a declared lift nor on a non-lift cfg root; add "
            f"the cfg to LIFT_CFGS or its root to NON_LIFT_CFG_ROOTS: {', '.join(unlisted)}"
        )
    if not lifts:
        raise ValueError("the program registry holds no lift")
    return tuple(lifts)


REGISTERED_LIFT_IDS = registered_lift_ids()


def lift_cfg(task_id: str) -> "ProgramEnvCfg":
    """A fresh env cfg of the registered lift ``task_id`` (``fake_env_for`` sizes it in place)."""
    return _entry_point(task_id)()


def _walk_with_a_throwaway(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cfg_source: str, cfg_name: str
) -> None:
    """Register a throwaway program task whose cfg ``cfg_name`` is defined by ``cfg_source``
    with its own ``gym_setup``, listed in ``PROGRAM_TASK_MODULES`` and nowhere else — the
    minimum that makes it launchable — and assert the walk reaches it and refuses it by id and
    cfg name."""
    task_id = "Dextrah-Throwaway-Program"
    module_name = "throwaway_program_gym_setup"
    (tmp_path / f"{module_name}.py").write_text(
        textwrap.dedent(cfg_source)
        + textwrap.dedent(f'''

        from dextrah.envs.registration import SUPPLIED_BY_RUN, TaskEntry, register_program_tasks

        TASKS = (TaskEntry("{task_id}", {cfg_name}, SUPPLIED_BY_RUN),)

        register_program_tasks(TASKS)
        ''')
    )
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(
        dextrah_envs, "PROGRAM_TASK_MODULES", (*dextrah_envs.PROGRAM_TASK_MODULES, module_name)
    )
    try:
        with pytest.raises(
            ValueError, match=f"neither a declared lift.*{task_id} \\({cfg_name}\\)"
        ):
            registered_lift_ids()
    finally:
        gym.registry.pop(task_id, None)
        sys.modules.pop(module_name, None)


def test_a_program_family_registered_alone_fails_the_walk_by_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A new program family is refused by name (its cfg is on neither list), never silently
    absent from the pins."""
    # The throwaway's import of ``MinimalProgramCfg`` must find the module this file already
    # imported, before the registry is patched: ``test_program_env_cfg`` walks the registry when
    # first imported, and a first import from inside the throwaway's gym_setup would re-enter
    # that walk with the throwaway half-registered.
    assert sys.modules["tests.program.test_program_env_cfg"].MinimalProgramCfg is MinimalProgramCfg
    _walk_with_a_throwaway(
        monkeypatch,
        tmp_path,
        "from tests.program.test_program_env_cfg import MinimalProgramCfg\n",
        "MinimalProgramCfg",
    )


def test_lift_membership_is_declared_not_inherited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A new subclass of a lift cfg is no lift until ``LIFT_CFGS`` says so: inheritance alone
    neither pins it as a lift nor lets it drop out of the walk — it is refused by name until it
    is listed."""
    _walk_with_a_throwaway(
        monkeypatch,
        tmp_path,
        """
        from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg


        class ThrowawayLiftSubclassCfg(DextrahKukaAllegroLiftProgramEnvCfg):
            pass
        """,
        "ThrowawayLiftSubclassCfg",
    )


def test_lift_membership_refuses_a_cfg_declared_both_ways(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cfg listed as a lift that also stands on a non-lift root is a contradiction, refused by
    name rather than resolved by list order."""
    fmb_cfg = _entry_point("Dextrah-KukaAllegro-Cspace-FMB-Program")
    monkeypatch.setattr(sys.modules[__name__], "LIFT_CFGS", (*LIFT_CFGS, fmb_cfg))
    with pytest.raises(
        ValueError,
        match=rf"declared both .*Dextrah-KukaAllegro-Cspace-FMB-Program \({fmb_cfg.__name__}\)",
    ):
        registered_lift_ids()


def test_lift_membership_is_exactly_the_declared_lift_cfgs() -> None:
    """The walk's lifts are the registered tasks on a listed lift cfg, every listed cfg is
    registered (no stale entry)."""
    walked = {_entry_point(task_id) for task_id in REGISTERED_LIFT_IDS}
    assert walked == set(LIFT_CFGS)


@pytest.mark.parametrize("task_id", REGISTERED_LIFT_IDS)
def test_every_registered_lift_spells_the_cadence_and_the_decimation(task_id: str) -> None:
    env = fake_env_for(lift_cfg(task_id))
    nodes = env.cfg.build_program(env).graph.nodes
    assert nodes["wrench"].cfg.trigger_every == TRIGGER_EVERY
    assert nodes["fabric"].cfg.decimation == FABRIC_DECIMATION
    assert nodes["fabric"].cfg.dt == 1 / 60.0
    assert nodes["fabric_targets"].cfg.time_dilation == FABRIC_TIME_DILATION


@pytest.mark.parametrize("task_id", REGISTERED_LIFT_IDS)
def test_a_nonzero_observation_annealing_fails_at_construction(task_id: str) -> None:
    """The lift builder refuses the coefficient itself, without ``validate_program_cfg``: no
    lift table carries a column it would scale."""
    env = fake_env_for(lift_cfg(task_id))
    env.cfg.adr_custom_cfg_dict["observation_annealing"]["coefficient"] = (0.0, 1.0)
    with pytest.raises(ValueError, match=r"observation_annealing\.coefficient is \(0\.0, 1\.0\)"):
        env.cfg.build_program(env)


@pytest.mark.parametrize("knob", sorted(LIFT_CENTRE))
def test_mesh_lift_spawn_without_a_centre_knob_fails_at_construction(knob: str) -> None:
    with pytest.raises(ValueError, match=f"MeshObjectSourceNodeCfg: required cfg field.*{knob}"):
        MeshObjectSourceNodeCfg(
            usd_subprim_path="",
            spawn_objects_per_env=False,
            newton_collider=AuthoredMeshHull(),
            **(LIFT_CENTRE | {knob: None}),
        )


@pytest.mark.parametrize("knob", sorted(LIFT_CENTRE))
def test_mesh_frame_refuses_a_centre_knob_by_name(knob: str) -> None:
    with pytest.raises(ValueError, match=f"MeshObjectSourceNodeCfg: {knob} set with a spawn_frame"):
        MeshObjectSourceNodeCfg(
            usd_subprim_path="",
            spawn_objects_per_env=False,
            spawn_frame=frame(),
            **PEG_PHYSICS,
            newton_collider=AuthoredMeshHull(),
            **{knob: LIFT_CENTRE[knob]},
        )
