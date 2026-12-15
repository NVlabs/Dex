"""The RS FMB students enable sphere-light randomization in the task cfg, and every importer
reads its robot's one physics-DR constant (``<robot>/common.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import gymnasium as gym
import pytest
from dex_tensors.engine import Program

import dextrah.envs.rizon_sharpa.insertion.fmb.gym_setup  # noqa: F401  (gym registration)
from dextrah.envs.kuka_allegro.common import KA_PHYSICS_DR
from dextrah.envs.kuka_allegro.cspace_reposing.program_env_cfg import (
    DextrahKukaAllegroCspaceReposingProgramEnvCfg,
)
from dextrah.envs.kuka_allegro.insertion.fmb.program_env_cfg import (
    DextrahKukaAllegroCspaceFMBProgramEnvCfg,
)
from dextrah.envs.kuka_allegro.lift.program_env_cfg import DextrahKukaAllegroLiftProgramEnvCfg
from dextrah.envs.rizon_sharpa.common import RS_PHYSICS_DR
from dextrah.envs.rizon_sharpa.cspace_reposing.program_env_cfg import (
    DextrahRizonSharpaCspaceReposingProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.insertion.fmb.program_env_cfg import (
    DextrahRizonSharpaCspaceFMBProgramEnvCfg,
)
from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg
from tests.program.conftest import fake_env_for

N = 4
FMB_VISION_ID = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Vision-Program"
FMB_VISUOTACTILE_ID = "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program"


def _cfg(task_id: str):
    return gym.spec(task_id).kwargs["env_cfg_entry_point"]()


def _build(task_id: str) -> tuple[SimpleNamespace, Program]:
    cfg = _cfg(task_id)
    env = fake_env_for(cfg, N)
    return env, cfg.build_program(env)


@pytest.mark.parametrize("task_id", (FMB_VISION_ID, FMB_VISUOTACTILE_ID))
def test_the_fmb_students_turn_the_sphere_light_on(task_id: str) -> None:
    """The FMB students enable sphere-light randomization in the task cfg."""
    env, program = _build(task_id)
    assert env.cfg.visual_dr.randomize_sphere_light is True
    assert program.graph.nodes["visual_randomization"].cfg.randomize_sphere_light is True


# ── the robot-level physics-DR constants ──────────────────────────────────────


@pytest.mark.parametrize(
    ("cfg_class", "constant"),
    [
        (DextrahKukaAllegroLiftProgramEnvCfg, KA_PHYSICS_DR),
        (DextrahKukaAllegroCspaceFMBProgramEnvCfg, KA_PHYSICS_DR),
        (DextrahKukaAllegroCspaceReposingProgramEnvCfg, KA_PHYSICS_DR),
        (DextrahRizonSharpaLiftProgramEnvCfg, RS_PHYSICS_DR),
        (DextrahRizonSharpaCspaceFMBProgramEnvCfg, RS_PHYSICS_DR),
        (DextrahRizonSharpaCspaceReposingProgramEnvCfg, RS_PHYSICS_DR),
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else None,
)
def test_each_importer_reads_the_public_constant(cfg_class: type, constant: dict) -> None:
    """One object per cell, read by name: no cfg holds a copy."""
    assert cfg_class().physics_dr() is constant
