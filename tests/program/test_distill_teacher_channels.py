"""Shared policy tensors keep the channel names DAgger uses to copy teacher statistics."""

from collections.abc import Mapping

import pytest

from tests.program.conftest import CASES, TaskCase, fake_env_for

DISTILL_CASES = tuple(case for case in CASES if "teacher" in case.layouts.roles)


def test_distillation_guard_covers_named_teacher_channels() -> None:
    assert DISTILL_CASES, "No registered distillation cases exercise the channel guard"
    for case in DISTILL_CASES:
        cfg = case.cfg_factory()
        env = fake_env_for(cfg)
        cfg.build_program(env)
        if env.program_task is None or env.program_task.teacher_obs_slices is None:
            return
    pytest.fail("All distillation cases use packed teacher slices; the channel guard never runs")


@pytest.mark.parametrize("case", DISTILL_CASES, ids=lambda case: case.id)
def test_shared_teacher_channels_keep_names_and_widths(case: TaskCase) -> None:
    cfg = case.cfg_factory()
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    if env.program_task is not None and env.program_task.teacher_obs_slices is not None:
        pytest.skip("Packed teacher statistics use explicitly declared teacher_obs_slices")

    observations = program.observation_refs()
    teacher = observations["teacher"]
    student = observations["policy"]
    assert isinstance(teacher, Mapping)
    assert isinstance(student, Mapping)
    teacher_parts = {part.name: part for part in case.layouts.roles["teacher"].parts}
    teacher_refs = {program.graph.ref_key(ref): name for name, ref in teacher.items()}
    aliases: list[str] = []
    shared = 0
    for part in case.layouts.roles["policy"].parts:
        key = program.graph.ref_key(student[part.name])
        if key in teacher_refs:
            shared += 1
            teacher_name = teacher_refs[key]
            if part.name != teacher_name:
                aliases.append(f"{part.name} reads {key}, named {teacher_name} by the teacher")
        if part.name in teacher_parts:
            teacher_part = teacher_parts[part.name]
            assert (part.width, part.kind) == (teacher_part.width, teacher_part.kind), part.name

    assert shared, "No shared policy tensor checked against the named teacher channels"
    assert not aliases, "DAgger cannot copy teacher statistics by name: " + "; ".join(aliases)
