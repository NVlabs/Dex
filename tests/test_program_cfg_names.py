"""Every program cfg names its program builder in ONE place: a ``PROGRAM`` class attribute that
the single ``build_program`` (``ProgramEnvCfg``'s) resolves through the registry at build time,
handing the builder the cfg's ``program_inputs()``. A cfg that declares no program is refused
before anything is built."""

import pytest

from dextrah.envs import list_tasks, register_task
from dextrah.envs.graph_host import env_cfg_class
from dextrah.envs.kuka_allegro.lift.program_env_cfg import (
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftProgramEnvCfg,
)
from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.program.registry import get_program_builder

BUILDABLE = (
    DextrahKukaAllegroLiftProgramEnvCfg,
    DextrahKukaAllegroLiftPoseProgramEnvCfg,
    DextrahKukaAllegroLiftDistillProgramEnvCfg,
)
# the protocol base: its subclasses name the program
BASES = (ProgramEnvCfg,)


@pytest.mark.parametrize("cfg_cls", BUILDABLE, ids=lambda c: c.__name__)
def test_every_program_cfg_names_a_registered_builder(cfg_cls):
    name = cfg_cls().PROGRAM  # a configclass field: read on the instance
    assert isinstance(name, str) and name
    assert callable(get_program_builder(name))


@pytest.mark.parametrize("cfg_cls", BUILDABLE, ids=lambda c: c.__name__)
def test_build_program_is_written_once(cfg_cls):
    assert "build_program" not in vars(cfg_cls)
    assert cfg_cls.build_program is ProgramEnvCfg.build_program


def test_every_program_task_builds_through_the_one_build_program():
    program_tasks = list_tasks()
    for task_id in program_tasks:
        register_task(task_id)
    assert program_tasks
    overriding = {
        task_id
        for task_id in program_tasks
        if env_cfg_class(task_id).build_program is not ProgramEnvCfg.build_program
    }
    assert not overriding, f"program cfgs overriding build_program: {sorted(overriding)}"


def test_the_lift_family_names_its_programs_declaratively():
    assert DextrahKukaAllegroLiftProgramEnvCfg().PROGRAM == "lift"
    assert DextrahKukaAllegroLiftDistillProgramEnvCfg().PROGRAM == "lift_distill"


@pytest.mark.parametrize("cfg_cls", BASES, ids=lambda c: c.__name__)
def test_a_cfg_that_declares_no_program_is_refused_before_building(cfg_cls):
    cfg = cfg_cls()
    assert cfg.PROGRAM == ""
    with pytest.raises(ValueError, match=f"{cfg_cls.__name__} declares no PROGRAM"):
        cfg.build_program(object())
