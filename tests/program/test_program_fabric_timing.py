"""Program builders and deploy rebuilds share the GlobalFabric curve clock.

These are Kit-free construction and tensor tests, not physics-backend simulations.
The independent timing oracle is two curve seconds per physical second, integrated
in steps no longer than 1/60 s; changing the count must not change velocity units.
"""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dex_tensors.engine import Program

from dextrah.compat.isaaclab_cfg import NewtonCfg, PhysxCfg
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.program.schema import load_plan
from dextrah.fabric import build as fabric_build
from dextrah.nodes.fabric import (
    FabricNode,
    FabricNodeCfg,
    FabricTargetsNode,
    FabricTargetsNodeCfg,
)
from dextrah.nodes.tactile import SharpaTactileSourceNode
from dextrah.program.contract import PROCESS
from dextrah.program.deploy import deploy_build_for, export_deployment_plan
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.cpu_boundary import _CPUFabricAdapter, apply_cpu_boundary
from tests.program.newton_capacity import stated_mjwarp
from tests.program.test_generic_suite import _dry_cycle, _pin_cut_values

KA_LIFT = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
LIFT_CASE = next(case for case in CASES if case.id == KA_LIFT)
RATES = pytest.mark.parametrize("policy_hz,steps", [(60, 2), (30, 4), (15, 8)])
BACKENDS = pytest.mark.parametrize("physics", [PhysxCfg, stated_mjwarp], ids=["physx", "newton"])


def _build(
    case: TaskCase, policy_hz: int, physics: Callable[[], PhysxCfg | NewtonCfg]
) -> tuple[SimpleNamespace, Program]:
    cfg = case.cfg_factory()
    cfg.sim.physics = physics()
    # Vary policy decimation, retaining the task's 120 Hz physics step.
    cfg.decimation = 120 // policy_hz
    assert cfg.sim.dt == 1 / 120
    env = fake_env_for(cfg)
    return env, cfg.build_program(env)


def _newton_refusal(case: TaskCase) -> str | None:
    """The build refusal a task meets under Newton, or None when Newton builds it: the
    PhysX-only TacMap sensor."""
    _, program = _build(case, 60, PhysxCfg)
    for node in program.graph.nodes.values():
        if isinstance(node, SharpaTactileSourceNode):
            return f"{type(node).__name__}: no TactileSim for physics=newton"
    return None


def _fabric(program: Program) -> FabricNode:
    (node,) = (node for node in program.graph.nodes.values() if isinstance(node, FabricNode))
    return node


def _targets(program: Program) -> FabricTargetsNode:
    (node,) = (node for node in program.graph.nodes.values() if isinstance(node, FabricTargetsNode))
    return node


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
@BACKENDS
@RATES
def test_every_task_derives_fabric_clock(
    case: TaskCase, physics: Callable[[], PhysxCfg | NewtonCfg], policy_hz: int, steps: int
) -> None:
    refusal = _newton_refusal(case) if physics is stated_mjwarp else None
    if refusal is not None:
        with pytest.raises(ValueError, match=refusal):
            _build(case, policy_hz, physics)
        return
    _, program = _build(case, policy_hz, physics)
    cfg = _fabric(program).cfg
    assert cfg.dt == 1 / 60
    assert cfg.decimation == steps
    assert cfg.time_dilation == 2.0
    assert cfg.integration_period == 1 / policy_hz
    assert cfg.max_step_dt == 1 / 60
    assert _targets(program).cfg.time_dilation == 2.0


@pytest.mark.parametrize("field,value", [("decimation", 4), ("dt", 1 / 120)])
def test_count_or_dt_only_override_is_refused(field: str, value: float | int) -> None:
    _, program = _build(LIFT_CASE, 60, PhysxCfg)
    cfg = _fabric(program).cfg
    assert isinstance(cfg, FabricNodeCfg)
    with pytest.raises(ValueError, match="Inconsistent Fabric timing"):
        replace(cfg, **{field: value})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -2.0])
def test_targets_refuse_non_finite_or_non_positive_dilation(value: float) -> None:
    with pytest.raises(ValueError, match="time_dilation must be finite and positive"):
        FabricTargetsNodeCfg(time_dilation=value)


@RATES
def test_task_velocity_targets_scale_by_dilation(policy_hz: int, steps: int) -> None:
    env, program = _build(LIFT_CASE, policy_hz, PhysxCfg)
    graph = program.graph
    targets = _targets(program)
    q = (
        torch.arange(env.num_envs * env.profile.num_joints, dtype=torch.float32).reshape(
            env.num_envs, env.profile.num_joints
        )
        / 32
    )
    qd = q - 1.5
    factor = torch.linspace(0.25, 1.0, env.num_envs).reshape(-1, 1)
    graph.pin(graph.ref("fabric.fabric_q"), q)
    graph.pin(graph.ref("fabric.fabric_qd"), qd)
    graph.pin(graph.ref("adr.pd_targets_velocity_target_factor"), factor)
    assert _fabric(program).cfg.decimation == steps
    torch.testing.assert_close(targets.joint_pos_target, q, rtol=0, atol=0)
    torch.testing.assert_close(targets.joint_vel_target, qd * 2.0 * factor, rtol=0, atol=0)


@RATES
def test_task_adapter_receives_dilation_independent_of_count(
    monkeypatch: pytest.MonkeyPatch, policy_hz: int, steps: int
) -> None:
    env, program = _build(LIFT_CASE, policy_hz, PhysxCfg)
    node = _fabric(program)
    # Keep the real node-to-adapter construction; replace only the CUDA adapter.
    apply_cpu_boundary(program, monkeypatch, real=(FabricNode,))
    for key, value in LIFT_CASE.cut_values(env.num_envs).items():
        program.graph.pin(program.graph.ref(key), value)
    adapter = _CPUFabricAdapter(node)
    construct = Mock(return_value=adapter)
    monkeypatch.setattr(fabric_build, "GlobalFabricAdapter", construct)
    monkeypatch.setattr(fabric_build, "sequential_capture_stream", lambda device: None)
    _dry_cycle(env, program)
    assert construct.call_count == 1
    assert construct.call_args.kwargs["time_dilation"] == 2.0
    assert construct.call_args.kwargs["decimation"] == steps
    assert construct.call_args.kwargs["dt"] == 1 / 60
    assert torch.isfinite(_targets(program).joint_vel_target).all()


@RATES
def test_exported_plan_rebuilds_the_recorded_policy_clock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, policy_hz: int, steps: int
) -> None:
    env, program = _build(LIFT_CASE, policy_hz, PhysxCfg)
    _pin_cut_values(LIFT_CASE, env, program, monkeypatch)
    _dry_cycle(env, program)
    plan = export_deployment_plan(
        program.graph, program, program.deployment_plan, program.deployment_regions
    )
    path = tmp_path / "deployment_plan.json"
    path.write_text(json.dumps(plan))
    loaded = load_plan(path)
    robot = program_scaffold(KA_LIFT, "cpu", [f"env.decimation={120 // policy_hz}"])
    robot.cfg.deploy_build = deploy_build_for(loaded, PROCESS.FABRIC)
    rebuilt = robot.cfg.build_program(robot)
    cfg = _fabric(rebuilt).cfg
    assert cfg.decimation == steps
    assert cfg.dt == 1 / 60
    assert cfg.time_dilation == 2.0
    assert cfg.integration_period == 1 / policy_hz
    assert cfg.max_step_dt == 1 / 60
    assert _targets(rebuilt).cfg.time_dilation == 2.0
