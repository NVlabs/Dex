"""``stage_source.progress_dependent`` reads a task's progress from its cfg alone; every
registered task's built program holds that the cfg tells the whole story: its only
progress states are the ADR stepper and the cfg's ``curriculum_tracks()``, and every
annealing node is driven by one of them."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from dex_tensors.engine import InertNode, Program

from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.nodes.reposing import GravityAnnealNode
from dextrah.nodes.scene.adr_stepper import ADRStepperNode
from dextrah.program.bases import CurriculumTrack
from dextrah.training.stage_source import progress_dependent
from tests.program.conftest import TaskCase, fake_env_for

# The node kinds Program.sync_multi_gpu drives: the only state that moves with training.
PROGRESS_STATES = (ADRStepperNode, CurriculumTrack)
BuiltProgram = tuple[TaskCase, ProgramEnvCfg, Program]


@pytest.fixture(scope="module")
def built(module_case: tuple[TaskCase, pytest.MonkeyPatch]) -> BuiltProgram:
    task_case, _ = module_case
    env = fake_env_for(task_case.cfg_factory())
    return task_case, env.cfg, env.cfg.build_program(env)


def _upstream(program: Program, name: str) -> Iterator[str]:
    """Every node ``name`` reads, transitively (Feedback edges included)."""
    seen: set[str] = set()
    pending = [name]
    while pending:
        for key in program.graph.reads(pending.pop()):
            node = key.split(".", 1)[0]
            if "." in key and node not in seen:
                seen.add(node)
                pending.append(node)
    yield from seen


def test_progress_states_are_the_stepper_and_the_declared_tracks(built: BuiltProgram) -> None:
    task_case, cfg, program = built
    nodes = program.graph.nodes
    # an inert node (a stand-in's shell) answers every attribute, and syncs nothing
    holders = {
        type(node)
        for node in nodes.values()
        if not isinstance(node, InertNode) and getattr(node, "sync_multi_gpu", None) is not None
    }
    assert all(issubclass(holder, PROGRESS_STATES) for holder in holders), task_case.id
    tracks = {name for name, node in nodes.items() if isinstance(node, CurriculumTrack)}
    assert tracks == set(cfg.curriculum_tracks()), task_case.id


def test_adr_advancement_is_listed_exactly_when_the_stepper_advances(built: BuiltProgram) -> None:
    task_case, cfg, program = built
    steppers = [node for node in program.graph.nodes.values() if isinstance(node, ADRStepperNode)]
    listed = any(entry.startswith("ADR advancement") for entry in progress_dependent(cfg))
    for stepper in steppers:
        assert listed == (stepper.cfg.enable_adr and stepper.cfg.enable_adr_advancement), (
            task_case.id
        )


def test_annealing_is_driven_by_a_progress_state(built: BuiltProgram) -> None:
    task_case, _, program = built
    nodes = program.graph.nodes
    for name, node in nodes.items():
        if isinstance(node, GravityAnnealNode):
            drivers = [n for n in _upstream(program, name) if isinstance(nodes[n], PROGRESS_STATES)]
            assert drivers, f"{task_case.id}: {name} reads no ADR stepper or curriculum track"
