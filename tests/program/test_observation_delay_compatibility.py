"""Training delay changes no robot port, and the sim plant publishes fresh sources."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dextrah.deployment.checkpoint_metadata import plan_declaration_digest
from dextrah.deployment.program.host import ProgramRobotHost
from dextrah.deployment.program.ports import input_specs
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.program.sim_worker import plant_ports
from dextrah.program.contract import (
    NODE,
    PORT,
    PROCESS,
    SOURCE,
    camera_node,
    camera_stream,
)
from tests.program.conftest import TaskCase
from tests.program.test_observation_delay_identity import SENSOR_CASES
from tests.program.test_program_deploy_schema import _export
from tests.program.test_program_robot_loop import (
    MockDriver,
    Trace,
    _feeds,
    _meta,
    _patch_cpu_seams,
    _write_plan,
)
from tests.program.test_program_sim_worker import artifacts, setup_plant

DEPLOY_SENSOR_CASES = tuple(case for case in SENSOR_CASES if case.deploy_ids)


@pytest.mark.parametrize("case", DEPLOY_SENSOR_CASES, ids=lambda case: case.id)
def test_delayed_training_keeps_robot_ports_and_fresh_plant_sources(
    case: TaskCase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = _export(case)
    cfg = case.cfg_factory()
    tokens = []
    for name, stream in cfg.cameras.items():
        stream.delay_steps = (2, 2)
        tokens.append(f"env.cameras.{name}.delay_steps=[2,2]")
    if hasattr(cfg, "tactile"):
        cfg.tactile.delay_steps = (2, 2)
        tokens.append("env.tactile.delay_steps=[2,2]")
    delayed = _export(replace(case, cfg_factory=lambda: cfg))
    assert delayed.plan["plan_digest"] == current.plan["plan_digest"]
    assert delayed.plan["camera_records"] == current.plan["camera_records"]
    assert delayed.plan["camera_pairs"] == current.plan["camera_pairs"]
    for process in case.deploy_ids:
        before = current.plan["processes"][process]
        after = delayed.plan["processes"][process]
        assert after.keys() == before.keys()
        for field in before:
            if field == "inputs":
                assert after[field].keys() == before[field].keys()
            else:
                assert after[field] == before[field], (process, field)
    ports = plant_ports(delayed.plan)
    assert ports == plant_ports(current.plan)
    for port, key in ports.cameras.items():
        assert key == f"{camera_node(camera_stream(port))}.{port}"
        assert delayed.plan["processes"][PROCESS.POLICY]["inputs"][port] != key
    if ports.tactile is not None:
        assert ports.tactile == f"{NODE.SHARPA_TACTILE}.{PORT.TACTILE_DEFORM_RAW}"
        assert (
            delayed.plan["processes"][PROCESS.POLICY]["inputs"][PORT.TACTILE_DEFORM_RAW]
            != ports.tactile
        )

    plan_path, sidecar = artifacts(delayed, tmp_path, 3)
    plant = setup_plant(delayed, plan_path, sidecar, tuple(tokens))
    env = copy.copy(delayed.env)
    env.cfg, env.profile = plant.cfg, plant.profile
    env.num_envs = 1
    env.episode_length_buf = torch.zeros(1, dtype=torch.long)
    program = env.cfg.build_program(env)
    assert (
        plan_declaration_digest(program.graph, program.deployment_plan)
        == delayed.plan["plan_digest"]
    )
    for key in (*ports.cameras.values(), *((ports.tactile,) if ports.tactile else ())):
        source = program.graph.ref(key).node
        assert source.requires_env

    trace = Trace()
    _patch_cpu_seams(monkeypatch, trace, [])
    feeds = _feeds(delayed.plan, trace)
    meta = _meta(delayed)
    host = ProgramRobotHost(
        _write_plan(delayed.plan, tmp_path),
        program_scaffold(case.id, "cpu", tokens),
        meta=meta,
        sidecar=str(sidecar),
        make_driver=lambda obs: MockDriver(
            input_specs(delayed.plan, PROCESS.POLICY)[PORT.POLICY_ACTIONS], trace
        ),
        feeds=tuple(feeds.values()),
        boot=SOURCE.POLICY,
    )
    host.set_mode("policy")
    host.tick()
    for targets in host.joint_targets():
        assert torch.isfinite(targets).all()
    assert host.driver.calls == 1
