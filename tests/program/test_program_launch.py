"""The program launch: resolved runs, process commands and refusals.

The run dirs here are real dex-rl train-logs layouts holding a CPU-exported plan.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
import zmq

from dextrah.deployment import camera_feeds, launch
from dextrah.deployment.artifacts import ResolvedArtifacts, program_run, resolve_from_local_dir
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
from dextrah.deployment.manifest import DEPLOYMENT_MANIFEST_VERSION, DeploymentManifest
from dextrah.deployment.program import feeds as program_feeds
from dextrah.deployment.program import launch as program_launch
from dextrah.deployment.program import sim_worker
from dextrah.deployment.program.ports import PortSpec
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.deployment.program.sim_worker import plant_ports
from dextrah.deployment.sim_shm import SimCameraSharedMemory
from dextrah.deployment.utils import GateStallMonitor, pack_zmq_frame
from dextrah.program.contract import NODE, PORT, PROCESS, camera_stream
from dextrah.program.obs_layout import observation_catalog
from dextrah.robots import ROBOT_CELLS, robot_cell
from tests.checkout_env import REPO_ROOT, checkout_env
from tests.conftest import (
    RunTreePins,
    checkpoint_asset_state,
    published_run_tree_pins,
    stand_in_run_tree_pins,
)
from tests.ports import OTHER_LOOPBACK, bindable, free_ports
from tests.program.conftest import fake_env_for
from tests.program.test_program_deploy_schema import DEPLOY_CASES, KA_LIFT, Head, _export
from tests.recipe_paths import recipe_path
from tests.test_launch_cmds import _args, _cfg, _with_viser

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from dextrah.program.obs_layout import ObservationCatalog
    from tests.program.conftest import TaskCase


SEED = 17
SHM = "program_ka_sim"
# the committed sim deploy yamls' bind_address
BIND = "127.0.0.1"
TOKENS = "env.episode_length_s=1.0\n"


@pytest.fixture(scope="module")
def ka_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == KA_LIFT)
    return _export(case)


@pytest.fixture(scope="module")
def tactile_head() -> Head:
    case = next(case for case in DEPLOY_CASES if "Visuotactile" in case.id)
    return _export(case)


def _write_run(
    root: Path,
    head: Head,
    *,
    seed: int | None = SEED,
    tree_pins: RunTreePins = stand_in_run_tree_pins,
) -> Path:
    """A dex-rl train-logs run dir of a program run (``scripts/rl/train.py``'s layout); a test
    whose launch builds a real sim plant passes ``published_run_tree_pins``."""
    run = root / "run"
    (run / "configs").mkdir(parents=True)
    (run / "nn").mkdir()
    exp = {"algorithm": "dagger", "task": head.case.id}
    if seed is not None:
        exp["seed"] = seed
    (run / "configs" / "dex_rl_exp.yaml").write_text(yaml.safe_dump(exp))
    pins = tree_pins(head.case.id, exp)
    torch.save({"model": {}, **checkpoint_asset_state(pins)}, run / "nn" / "latest_policy.pth")
    meta = CheckpointMetadata.from_program(head.program, task=head.case.id)
    meta.adr_level = 0
    meta.obs_contract = observation_catalog(
        head.env.cfg.observation_contract(head.program, head.env.profile)
    )
    meta.save(str(run / "nn" / "latest_policy_meta.pkl"))
    (run / "deployment_plan.json").write_text(json.dumps(head.plan))
    (run / "env_hydra_args.txt").write_text(TOKENS)
    _manifest(head.env.cfg.sim.dt, head.env.cfg.decimation).save(
        str(run / "deployment_manifest.yaml")
    )
    return run


def _manifest(physics_dt: float, env_decimation: int) -> DeploymentManifest:
    return DeploymentManifest(
        version=DEPLOYMENT_MANIFEST_VERSION,
        framework="dex_rl",
        policy_config="configs/dex_rl_exp.yaml",
        physics_dt=physics_dt,
        env_decimation=env_decimation,
    )


def _program_cfg(run: Path) -> dict:
    return {
        "wandb": {"entity": "nvidia", "project": "test-project", "run": run.name},
        "plant": "sim",
        "device": "cuda:0",
        "robot_shm": SHM,
        "bind_address": BIND,
        "cameras": {},
        "cache_root": str(run.parent),
    }


def test_refuse_program_template_without_a_run() -> None:
    cfg = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy/program_ka_sim.yaml"))
    cfg["wandb"]["entity"] = "team"
    with pytest.raises(ValueError, match="deploy config wandb block lacks 'run'"):
        launch.resolve_run(cfg)


class _Launched(NamedTuple):
    spawned: list[list[str]]  # Popen argv lists, in spawn order
    single: list[tuple[str, list[str]]]  # run_single_process (name, argv) calls
    stdout: str


def _launch(cfg: dict, *argv: str, spawned: list[list[str]] | None = None) -> _Launched:
    """Run the launcher's main on cfg with every child mocked; report what it would spawn."""
    config = Path(cfg["cache_root"]) / "deploy.yaml"
    config.write_text(yaml.safe_dump(cfg))
    spawned = [] if spawned is None else spawned
    single: list[tuple[str, list[str]]] = []

    def popen(cmd: list[str]) -> SimpleNamespace:
        spawned.append(cmd)
        return SimpleNamespace(returncode=0)

    stdout = io.StringIO()
    with (
        patch.object(sys, "argv", ["launch", "--config", str(config), *argv]),
        patch("dextrah.deployment.launch.subprocess.Popen", side_effect=popen),
        patch("dextrah.deployment.launch._supervise", return_value=0),
        patch(
            "dextrah.deployment.launch.run_single_process",
            side_effect=lambda name, cmd: single.append((name, cmd)),
        ),
        contextlib.redirect_stdout(stdout),
    ):
        launch.main()
    return _Launched(spawned, single, stdout.getvalue())


def _run_args(run: Path, task: str = KA_LIFT, shm: str = SHM) -> list[str]:
    return [
        "--task", task,
        "--checkpoint", str(run / "nn" / "latest_policy.pth"),
        "--policy_config", str(run / "configs" / "dex_rl_exp.yaml"),
        "--plan", str(run / "deployment_plan.json"),
        "--sidecar", str(run / "nn" / "latest_policy_meta.pkl"),
        "--env_hydra_args", str(run / "env_hydra_args.txt"),
        "--shm_name", shm,
        "--device", "cuda:0",
    ]  # fmt: skip


def _sim_cmd(
    run: Path,
    *tail: str,
    seed: int = SEED,
    lockstep: str = "off",
    task: str = KA_LIFT,
    shm: str = SHM,
) -> list[str]:
    return [
        sys.executable, "-m", "dextrah.deployment.program.sim_worker", *_run_args(run, task, shm),
        "--seed", str(seed), "--lockstep", lockstep, "--bind_address", BIND, *tail,
    ]  # fmt: skip


def _robot_cmd(
    run: Path, *tail: str, mock: bool = False, task: str = KA_LIFT, shm: str = SHM
) -> list[str]:
    policy = ["--mock"] if mock else []
    return [
        sys.executable, "-m", "dextrah.deployment.program.launch", *_run_args(run, task, shm),
        "--manifest", str(run / "deployment_manifest.yaml"), "--bind_address", BIND, *policy,
        *tail,
    ]  # fmt: skip


# ── c1: dispatch ──────────────────────────────────────────────────────────


def test_dispatch_program_run_spawns_the_sim_worker_then_the_robot_process(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run))
    assert launched.spawned == [_sim_cmd(run), _robot_cmd(run)]
    assert launched.single == []


@pytest.mark.parametrize("lockstep", ["off", "step"])
def test_dispatch_program_sim_lockstep_mode(ka_head: Head, tmp_path: Path, lockstep: str) -> None:
    run = _write_run(tmp_path, ka_head)
    sim, robot = _launch(_program_cfg(run), "--lockstep", lockstep).spawned
    assert sim == _sim_cmd(run, lockstep=lockstep)
    assert robot == _robot_cmd(run)


def test_launcher_help_names_both_sim_modes_and_default(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["launch", "--help"]), pytest.raises(SystemExit) as caught:
        launch.parse_args()
    assert caught.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "off: free-run (default)" in help_text
    assert "step: wait for each robot command" in help_text


def test_dispatch_program_run_prints_each_child_exit(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run))
    assert 'PROGRAM_LAUNCH_EXITS {"sim": 0, "robot": 0}' in launched.stdout.splitlines()


def test_dispatch_mock_runs_no_policy(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    sim, robot = _launch(_program_cfg(run), "--mock").spawned
    assert sim == _sim_cmd(run)
    assert robot == _robot_cmd(run, mock=True)


def test_dispatch_seed_overrides_the_recorded_seed(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    sim, robot = _launch(_program_cfg(run), "--seed", "5").spawned
    assert sim == _sim_cmd(run, seed=5)
    assert robot == _robot_cmd(run)


def test_dispatch_ticks_stop_the_robot_and_episodes_the_plant(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    sim, robot = _launch(
        _program_cfg(run), "--mock", "--num_ticks", "200", "--num_episodes", "2"
    ).spawned
    assert sim == _sim_cmd(run, "--num_episodes", "2")
    assert robot == _robot_cmd(run, "--num_ticks", "200", mock=True)


@pytest.mark.parametrize("process", ["sim", "robot"])
def test_dispatch_process_runs_exactly_that_child(
    ka_head: Head, tmp_path: Path, process: str
) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run), "--process", process)
    expected = _sim_cmd(run) if process == "sim" else _robot_cmd(run)
    assert launched.single == [(process, expected)]
    assert launched.spawned == []


def test_dispatch_process_sim_takes_the_episode_count(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run), "--process", "sim", "--num_episodes", "2")
    assert launched.single == [("sim", _sim_cmd(run, "--num_episodes", "2"))]


@pytest.mark.parametrize("process", ["robot", "viser"])
def test_refuse_episode_count_on_a_process_that_does_not_count_episodes(
    ka_head: Head, tmp_path: Path, process: str
) -> None:
    cfg = _with_clients(_program_cfg(tmp_path / "run"))
    refusal = _refusal(cfg, ka_head.plan, process=process, num_episodes=2)
    assert (
        f"\n  --num_episodes with --process {process}: the sim worker counts the episodes and "
        "stops on them; give it to --process sim. Only a full launch ends the other processes "
        f"with the plant: --process {process} runs until stopped"
    ) in refusal


def test_dispatch_tacmap_plan_hands_both_processes_the_yaml_port(
    tactile_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, tactile_head)
    cfg = _program_cfg(run)
    cfg["tactile"] = {"port": 5682}
    sim, robot = _launch(cfg).spawned
    for cmd in (sim, robot):
        assert cmd[cmd.index("--task") + 1] == tactile_head.case.id
        assert cmd[cmd.index("--tactile_port") + 1] == "5682"


def test_dispatch_robot_command_parses_with_the_robot_parser(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    _, robot = _launch(_program_cfg(run), "--num_ticks", "2").spawned
    args = program_launch.parse_args(robot[3:])
    assert vars(args) == {
        "task": KA_LIFT,
        "plan": str(run / "deployment_plan.json"),
        "sidecar": str(run / "nn" / "latest_policy_meta.pkl"),
        "env_hydra_args": str(run / "env_hydra_args.txt"),
        "manifest": str(run / "deployment_manifest.yaml"),
        "shm_name": SHM,
        "device": "cuda:0",
        "bind_address": BIND,
        "mock": False,
        "checkpoint": str(run / "nn" / "latest_policy.pth"),
        "policy_config": str(run / "configs" / "dex_rl_exp.yaml"),
        "tactile_port": None,
        "camera_port": None,
        "camera_ports": None,
        "viser_policy_port": None,
        "viser_collision_port": None,
        "viser_publish_hz": None,
        "loop_timing": None,
        "num_ticks": 2,
    }


def test_dispatch_loop_timing_reaches_only_the_robot_process(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    flags = ("--loop_timing", "60")
    sim, robot = _launch(_program_cfg(run), "--mock", *flags).spawned
    assert sim == _sim_cmd(run)
    assert robot == _robot_cmd(run, *flags, mock=True)
    args = program_launch.parse_args(robot[3:])
    assert args.loop_timing == 60


@pytest.mark.parametrize(
    ("flags", "refused"),
    [
        ({"loop_timing": 0}, "--loop_timing: must be at least 1 tick"),
        ({"loop_timing": 60, "process": "sim"}, "--loop_timing: a robot-process flag"),
    ],
    ids=["timing-zero", "timing-sim"],
)
def test_refuse_loop_timing_with_invalid_window_or_process(
    ka_head: Head, tmp_path: Path, flags: dict, refused: str
) -> None:
    assert f"\n  {refused}" in _refusal(_program_cfg(tmp_path / "run"), ka_head.plan, **flags)


@pytest.mark.parametrize(
    "retired", [["--policy_shadow"], ["--drop_nodes", "fabric"], ["--fabric_decimation", "2"]]
)
def test_refuse_retired_bring_up_flags_with_no_plan_meaning(
    tmp_path: Path, retired: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        patch.object(sys, "argv", ["launch", "--config", str(tmp_path / "deploy.yaml"), *retired]),
        pytest.raises(SystemExit) as caught,
    ):
        launch.parse_args()
    assert caught.value.code == 2
    assert f"unrecognized arguments: {retired[0]}" in capsys.readouterr().err


def test_robot_parser_refuses_nonpositive_loop_timing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        program_launch.parse_args([*_robot_argv(tmp_path), "--loop_timing", "0"])
    assert "--loop_timing: must be at least 1 tick" in capsys.readouterr().err


def test_print_plan_lists_both_commands_and_launches_nothing(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run), "--print-plan")
    assert launched.spawned == [] and launched.single == []
    lines = launched.stdout.splitlines()
    assert "[launch] sim cmd: " + " ".join(_sim_cmd(run)) in lines
    assert "[launch] robot cmd:  " + " ".join(_robot_cmd(run)) in lines


@pytest.mark.parametrize("process", ["sim", "robot"])
def test_print_plan_with_process_prints_that_command(
    ka_head: Head, tmp_path: Path, process: str
) -> None:
    run = _write_run(tmp_path, ka_head)
    launched = _launch(_program_cfg(run), "--process", process, "--print-plan")
    assert launched.spawned == [] and launched.single == []
    expected = _sim_cmd(run) if process == "sim" else _robot_cmd(run)
    assert f"[launch] {process} cmd: " + " ".join(expected) in launched.stdout.splitlines()


# ── c2: refusals ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("streams_tacmap", [False, True])
def test_refuse_null_tactile_block_before_launch(
    ka_head: Head, tactile_head: Head, tmp_path: Path, streams_tacmap: bool
) -> None:
    run = _write_run(tmp_path, tactile_head if streams_tacmap else ka_head)
    cfg = _program_cfg(run)
    cfg["tactile"] = None
    spawned: list[list[str]] = []
    with pytest.raises(ValueError, match="tactile.*mapping"):
        _launch(cfg, spawned=spawned)
    assert spawned == []


@pytest.mark.parametrize(
    ("artifact", "named"),
    [
        ("deployment_manifest.yaml", "deployment_manifest.yaml"),
        ("nn/latest_policy_meta.pkl", "latest_policy_meta.pkl"),
        ("env_hydra_args.txt", "env_hydra_args.txt"),
    ],
)
def test_refuse_program_run_missing_an_artifact(
    ka_head: Head, tmp_path: Path, artifact: str, named: str
) -> None:
    run = _write_run(tmp_path, ka_head)
    (run / artifact).unlink()
    with pytest.raises(ValueError, match=named) as caught:
        _launch(_program_cfg(run))
    assert "deployment_plan.json" in str(caught.value)


def _resolved_program(run: Path) -> ResolvedArtifacts:
    return ResolvedArtifacts(
        mode="dagger",
        checkpoint=str(run / "nn" / "latest_policy.pth"),
        checkpoint_metadata=str(run / "nn" / "latest_policy_meta.pkl"),
        deployment_plan=str(run / "deployment_plan.json"),
        deployment_manifest=str(run / "deployment_manifest.yaml"),
        env_hydra_args=[],
        env_hydra_args_path=str(run / "env_hydra_args.txt"),
        task=KA_LIFT,
        agent_cfg_path=str(run / "configs" / "dex_rl_exp.yaml"),
        save_dir=str(run),
    )


@pytest.mark.parametrize(
    "artifact", ["nn/latest_policy.pth", "configs/dex_rl_exp.yaml", "deployment_manifest.yaml"]
)
def test_refuse_program_run_whose_resolved_artifact_vanished(
    ka_head: Head, tmp_path: Path, artifact: str
) -> None:
    run = _write_run(tmp_path, ka_head)
    resolved = _resolved_program(run)
    (run / artifact).unlink()
    with pytest.raises(ValueError, match=Path(artifact).name):
        program_run(resolved)


def test_refuse_program_run_lists_every_missing_artifact(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    resolved = replace(
        _resolved_program(run),
        checkpoint_metadata=None,
        deployment_manifest=None,
        env_hydra_args_path=None,
    )
    with pytest.raises(ValueError) as caught:
        program_run(resolved)
    for named in ("latest_policy_meta.pkl", "deployment_manifest.yaml", "env_hydra_args.txt"):
        assert named in str(caught.value)


def test_program_run_with_every_artifact_passes(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    resolved = _resolved_program(run)
    assert program_run(resolved) is resolved


def test_refuse_run_without_a_plan(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    (run / "deployment_plan.json").unlink()
    with pytest.raises(ValueError, match="no deployment_plan.json") as caught:
        launch.resolve_run(_program_cfg(run))
    assert "deployment_plan.json" in str(caught.value)


def _refusal(cfg: dict, plan: dict, **flags: object) -> str:
    with pytest.raises(ValueError) as caught:
        program_launch.program_refusals(cfg, _args(**flags), plan)
    return str(caught.value)


def _retired_blocks() -> dict[str, object]:
    return {
        "adr_custom_cfg_dict": {"object_mass_scale": 1.0},
        "foveated_supersampling": 2,
        "node_config_overrides": {"fabric": {"decimation": 2}},
        "sim": {"headless": False},
        "topology": "single",
    }


@pytest.mark.parametrize("key", list(_retired_blocks()))
def test_refuse_yaml_block_a_program_run_does_not_honour(
    ka_head: Head, tmp_path: Path, key: str
) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg[key] = _retired_blocks()[key]
    assert f"\n  {key}: " in _refusal(cfg, ka_head.plan)


@pytest.mark.parametrize(
    "stated",
    [{}, {"bind_address": "???"}, {"bind_address": None}, {"bind_address": ""}],
    ids=["unset", "template", "blank", "empty"],
)
def test_refuse_a_run_whose_bind_address_is_not_stated(
    ka_head: Head, tmp_path: Path, stated: dict[str, str | None]
) -> None:
    """No socket binds an interface the yaml does not name: an unset, template, blank or
    empty ``bind_address`` is refused naming the key."""
    cfg = _program_cfg(tmp_path / "run")
    del cfg["bind_address"]
    cfg |= stated
    assert "\n  bind_address: required" in _refusal(cfg, ka_head.plan)


@pytest.mark.parametrize("address", ["lo", "enp5s0", "robot.local", "0.0.0.0", "*", "::1"])
def test_refuse_a_bind_address_other_than_one_interfaces_ipv4_address(
    ka_head: Head, tmp_path: Path, address: str
) -> None:
    """The launcher hands ``bind_address`` to the processes that dial the robot's sockets. ZeroMQ
    binds an interface name or ``*`` but a dial to it never connects; ``0.0.0.0`` binds every
    interface; the endpoints are ``tcp://host:port``, which an IPv6 literal does not fit."""
    cfg = _program_cfg(tmp_path / "run")
    cfg["bind_address"] = address
    assert f"\n  bind_address: {address!r} is not one interface's IPv4 address" in _refusal(
        cfg, ka_head.plan
    )


def test_refuse_tactile_block_on_a_plan_without_tacmap(ka_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["tactile"] = {"port": 5682}
    assert "\n  tactile: the plan streams no TacMap" in _refusal(cfg, ka_head.plan)


def test_refuse_tacmap_plan_without_a_tactile_block(tactile_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    assert "\n  tactile: the plan streams TacMap" in _refusal(cfg, tactile_head.plan)


def test_refuse_tactile_key_other_than_port(tactile_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["tactile"] = {"port": 5682, "hwm": 4}
    assert "\n  tactile.hwm: " in _refusal(cfg, tactile_head.plan)


def test_tacmap_plan_with_its_tactile_block_is_not_refused(
    tactile_head: Head, tmp_path: Path
) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["tactile"] = {"port": 5682}
    program_launch.program_refusals(cfg, _args(), tactile_head.plan)


def test_rs_sim_yaml_with_its_tactile_block_binds_its_tactile_port(
    tactile_head: Head, tmp_path: Path
) -> None:
    """The RS sim-plant yaml, its TacMap block uncommented, is accepted for a TacMap plan and
    binds its declared ports."""
    template = (REPO_ROOT / "configs/deploy/program_rs_sim.yaml").read_text()
    uncommented = template.replace("# tactile:\n#   port:", "tactile:\n  port:")
    assert uncommented != template
    documented = yaml.safe_load(uncommented)
    cfg = {
        **documented,
        **{
            key: _program_cfg(tmp_path / "run")[key]
            for key in ("wandb", "cache_root", "bind_address")
        },
    }
    program_launch.program_refusals(cfg, _args(), tactile_head.plan)
    tactile_port = cfg["tactile"]["port"]
    assert program_launch.launch_transport(cfg, tactile_head.plan, tactile_port) == (
        program_launch.Transport(tactile_port, documented["cameras"])
    )


def test_refuse_retired_tactile_transport(tactile_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["tactile"] = {"transport": "zmq", "port": 5682}
    assert "\n  tactile.transport: " in _refusal(cfg, tactile_head.plan)


@pytest.mark.parametrize("port", [True, 0, 65536, "5682"])
def test_refuse_invalid_program_tactile_port(
    tactile_head: Head, tmp_path: Path, port: int | str
) -> None:
    run = _write_run(tmp_path, tactile_head)
    cfg = _program_cfg(run)
    cfg["tactile"] = {"port": port}
    with pytest.raises(ValueError, match="tactile.port must be an integer TCP port"):
        _launch(cfg)


@pytest.mark.parametrize("field", ["finger_order", "anchor_link_names", "blur"])
def test_refuse_tactile_record_cell_mismatch(
    tactile_head: Head, monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    rig = robot_cell("rizon4s_sharpa").hands["primary"].tactile
    original = getattr(rig, field)
    changed = not original if field == "blur" else tuple(reversed(original))
    monkeypatch.setattr(rig, field, changed)
    with pytest.raises(ValueError, match=f"tactile.{field}") as caught:
        program_launch.check_cell(tactile_head.plan, "rizon4s_sharpa")
    assert "plan" in str(caught.value) and "cell" in str(caught.value)


@pytest.mark.parametrize("process", ["viser"])
def test_refuse_process_a_program_run_does_not_have(
    ka_head: Head, tmp_path: Path, process: str
) -> None:
    refusal = _refusal(_program_cfg(tmp_path / "run"), ka_head.plan, process=process)
    assert f"\n  --process {process}: " in refusal


def test_refuse_lists_every_item_in_one_message(ka_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["sim"] = _retired_blocks()["sim"]
    cfg["cameras"] = dict(KA_ZMQ)
    refusal = _refusal(cfg, ka_head.plan, process="viser")
    for item in ("sim: ", "cell: ", "--process viser: "):
        assert f"\n  {item}" in refusal


def test_program_cfg_with_default_flags_is_not_refused(ka_head: Head, tmp_path: Path) -> None:
    program_launch.program_refusals(_program_cfg(tmp_path / "run"), _args(), ka_head.plan)


def test_refuse_a_plan_without_a_policy_source(ka_head: Head, tmp_path: Path) -> None:
    """The robot process boots the policy: a plan whose Sourced ports name no policy source
    cannot boot that way and is refused."""
    plan = json.loads(json.dumps(ka_head.plan))
    for proc in plan["processes"].values():
        for entry in proc["inputs"].values():
            if isinstance(entry, dict):
                entry["sources"] = {
                    "manual" if name == "policy" else name: key
                    for name, key in entry["sources"].items()
                }
    cfg = _program_cfg(tmp_path / "run")
    assert "\n  plan: the robot process boots the policy" in _refusal(cfg, plan)


def _speed_plan(
    plan: dict,
    value: float,
    bounds: tuple[float, float] = (0.3, 1.0),
    *,
    port: str = PORT.ARM_SPEED_SCALE,
) -> dict:
    """A nominal speed bounded by its declared training range."""
    plan = json.loads(json.dumps(plan))
    fabric = plan["processes"][PROCESS.FABRIC]
    assert port in fabric["frozen"]
    fabric["frozen_nominals"][port] = [value]
    fabric["frozen_ranges"] = {port: list(bounds)}
    return plan


@pytest.mark.parametrize("port", [PORT.ARM_SPEED_SCALE, PORT.HAND_SPEED_SCALE])
@pytest.mark.parametrize("value", [0.3, 0.65, 1.0])
def test_plan_speed_admits_declared_range(
    ka_head: Head, tmp_path: Path, value: float, port: str
) -> None:
    """Inclusive declared bounds pass without consulting a checkpoint's random draws."""
    plan = _speed_plan(ka_head.plan, value, port=port)
    program_launch.program_refusals(_program_cfg(tmp_path / "run"), _args(), plan)


@pytest.mark.parametrize("port", [PORT.ARM_SPEED_SCALE, PORT.HAND_SPEED_SCALE])
@pytest.mark.parametrize("value", [0.25, 1.05, float("nan"), float("inf")])
def test_refuse_plan_speed_outside_the_trained_range(
    ka_head: Head, tmp_path: Path, value: float, port: str
) -> None:
    plan = _speed_plan(ka_head.plan, value, port=port)
    refusal = _refusal(_program_cfg(tmp_path / "run"), plan)
    run_at = float(np.float32(value))
    assert f"\n  {PROCESS.FABRIC}.{port}: the plan runs it at [{run_at}]" in refusal
    assert f"outside [{float(np.float32(0.3))}, 1.0]" in refusal


def test_plan_speed_a_fixed_trained_value_passes_in_the_port_dtype(
    ka_head: Head, tmp_path: Path
) -> None:
    """Nominal and bounds are compared as float32, the value the host executes."""
    plan = _speed_plan(ka_head.plan, 0.65, (0.65, 0.65))
    program_launch.program_refusals(_program_cfg(tmp_path / "run"), _args(), plan)


@pytest.mark.parametrize("missing", ["mapping", "port"])
def test_refuse_plan_speed_without_declared_training_range(
    ka_head: Head, tmp_path: Path, missing: str
) -> None:
    plan = _speed_plan(ka_head.plan, 0.65)
    fabric = plan["processes"][PROCESS.FABRIC]
    if missing == "mapping":
        del fabric["frozen_ranges"]
    elif missing == "port":
        del fabric["frozen_ranges"][PORT.ARM_SPEED_SCALE]
    refusal = _refusal(_program_cfg(tmp_path / "run"), plan)
    assert (
        f"{PROCESS.FABRIC}.{PORT.ARM_SPEED_SCALE}: the plan carries no declared training range"
        in refusal
    )
    assert "re-export the plan from the recorded run" in refusal


@pytest.mark.parametrize("bounds", [None, [], [1.0, 0.3], [0.3], [0.3, float("inf")], ["0.3", 1.0]])
def test_refuse_plan_speed_with_invalid_training_range(
    ka_head: Head, tmp_path: Path, bounds: list[float | str] | None
) -> None:
    plan = _speed_plan(ka_head.plan, 0.65)
    plan["processes"][PROCESS.FABRIC]["frozen_ranges"][PORT.ARM_SPEED_SCALE] = bounds
    refusal = _refusal(_program_cfg(tmp_path / "run"), plan)
    assert (
        f"{PROCESS.FABRIC}.{PORT.ARM_SPEED_SCALE}: frozen_ranges must carry finite ordered"
        in refusal
    )


def test_refuse_through_the_launcher_before_any_spawn(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    cfg = _program_cfg(run)
    cfg["cameras"] = dict(KA_ZMQ)
    spawned: list[list[str]] = []
    with pytest.raises(ValueError, match="cell: required") as caught:
        _launch(cfg, spawned=spawned)
    assert "\n  cell: required with ZMQ camera bindings" in str(caught.value)
    assert spawned == []


def test_refuse_run_without_a_recorded_seed_unless_seed_is_given(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head, seed=None)
    with pytest.raises(ValueError, match="pass --seed explicitly"):
        _launch(_program_cfg(run))
    sim, _ = _launch(_program_cfg(run), "--seed", str(SEED)).spawned
    assert sim == _sim_cmd(run)


def _robot_argv(run: Path) -> list[str]:
    return _robot_cmd(run)[3:]


@pytest.mark.parametrize(
    "flag",
    ["--task", "--plan", "--sidecar", "--env_hydra_args", "--manifest", "--shm_name", "--device"],
)
def test_refuse_robot_process_without_a_required_flag(tmp_path: Path, flag: str) -> None:
    argv = _robot_argv(tmp_path)
    at = argv.index(flag)
    with pytest.raises(SystemExit):
        program_launch.parse_args(argv[:at] + argv[at + 2 :])


@pytest.mark.parametrize("flag", ["--checkpoint", "--policy_config"])
@pytest.mark.parametrize("mock", [False, True])
def test_refuse_robot_process_with_incomplete_policy(
    tmp_path: Path, flag: str, mock: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _robot_argv(tmp_path)
    if mock:
        argv.append("--mock")
    at = argv.index(flag)
    with pytest.raises(SystemExit):
        program_launch.parse_args(argv[:at] + argv[at + 2 :])
    assert "--checkpoint and --policy_config must be given together" in capsys.readouterr().err


def test_refuse_robot_process_without_its_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _robot_argv(tmp_path)
    for flag in ("--checkpoint", "--policy_config"):
        at = argv.index(flag)
        del argv[at : at + 2]
    with pytest.raises(SystemExit):
        program_launch.parse_args(argv)
    assert (
        "without --mock both --checkpoint and --policy_config are required"
        in capsys.readouterr().err
    )


def test_mock_process_keeps_checkpoint_context_for_asset_binding(tmp_path: Path) -> None:
    args = program_launch.parse_args([*_robot_argv(tmp_path), "--mock"])
    assert args.mock
    assert args.checkpoint == str(tmp_path / "nn" / "latest_policy.pth")
    assert args.policy_config == str(tmp_path / "configs" / "dex_rl_exp.yaml")


def test_refuse_feed_tacmap_port_without_a_tacmap_stream(ka_head: Head) -> None:
    with pytest.raises(ValueError, match="iff the plan streams TacMap"):
        program_launch.bind_feeds(
            ka_head.plan, SHM, 5682, None, clock=wall_ns, bind_address="127.0.0.1"
        )


def test_refuse_feed_tacmap_stream_without_a_port(tactile_head: Head) -> None:
    with pytest.raises(ValueError, match="iff the plan streams TacMap"):
        program_launch.bind_feeds(
            tactile_head.plan,
            SHM,
            None,
            None,
            clock=wall_ns,
            bind_address="127.0.0.1",
        )


# ── c4: the cell against the plan ────────────────────────────────────────

# Camera ports on each cell's cameras: the RS fixed pair's
# right eye is the physical center camera (camera_intrinsics.RIZON_FMB_INTRINSICS_PHYSICAL_EYES).
CELL_CAMERAS = {
    "kuka_allegro": {"img_left_raw": "left", "img_right_raw": "right"},
    "droid_fr3": {"img_left_raw": "left", "img_right_raw": "right"},
    "rizon4s_sharpa": {
        "img_left_raw": "left",
        "img_right_raw": "center",
        "img_wrist_raw": "wrist",
    },
}
# A task whose stream renders a different cell camera than its cell's row binds that port
# here: the fixed-camera students' left stream is the center Basler, which the foveated
# policy samples its image out of.
TASK_CAMERAS = {
    "Dextrah-RizonSharpa-FoveatedClutterLift-Program": {"img_left_raw": "basler_center"},
    "Dextrah-RizonSharpa-FixedCameraClutterLift-Program": {"img_left_raw": "basler_center"},
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program": {"img_left_raw": "basler_center"},
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program": {"img_left_raw": "basler_center"},
}


def _cell_name(case: TaskCase) -> str:
    (name,) = (name for name in ROBOT_CELLS if robot_cell(name) is case.cell)
    return name


def _port_cameras(case: TaskCase) -> dict[str, str]:
    """The cell camera each camera port of ``case`` renders."""
    return CELL_CAMERAS[_cell_name(case)] | TASK_CAMERAS.get(case.id, {})


@pytest.fixture(scope="module")
def wrist_head() -> Head:
    case = next(case for case in DEPLOY_CASES if "LeftWrist" in case.id)
    return _export(case)


def test_cell_table_covers_every_deployed_layout() -> None:
    assert set(CELL_CAMERAS) == {_cell_name(case) for case in DEPLOY_CASES}
    assert set(TASK_CAMERAS) <= {case.id for case in DEPLOY_CASES}


@pytest.mark.parametrize("case", DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def test_cell_of_each_deployed_layout_matches_its_plan(case: TaskCase) -> None:
    head = _export(case)
    name = _cell_name(case)
    cameras = {port: _port_cameras(case)[port] for port in plant_ports(head.plan).cameras}
    assert program_launch.check_cell(head.plan, name) is case.cell
    found = program_launch.check_cameras(head.plan, name)
    assert {camera.port: camera.cell_camera for camera in found} == cameras


def test_refuse_a_cell_that_is_not_a_robot_cell(ka_head: Head) -> None:
    with pytest.raises(ValueError, match=r"robot 'kuka' has no cell; the robots index "):
        program_launch.check_cell(ka_head.plan, "kuka")


def test_refuse_a_cell_whose_joints_differ_from_the_plan(ka_head: Head) -> None:
    with pytest.raises(ValueError, match="cell 'rizon4s_sharpa' does not match the plan") as caught:
        program_launch.check_cell(ka_head.plan, "rizon4s_sharpa")
    profile = robot_cell("rizon4s_sharpa").profile_cfg
    joints = f"the cell's profile {profile.name!r} has {len(profile.joint_names)}"
    assert f"\n  joints: the plan commands 23; {joints}" in str(caught.value)


def test_refuse_a_tacmap_plan_on_a_cell_without_a_tactile_rig(tactile_head: Head) -> None:
    with pytest.raises(ValueError, match="cell 'kuka_allegro' does not match the plan") as caught:
        program_launch.check_cell(tactile_head.plan, "kuka_allegro")
    assert "\n  tactile: the plan streams TacMap; " in str(caught.value)
    assert str(caught.value).endswith("the cell's hand has no tactile rig")


def test_refuse_a_tacmap_finger_the_cell_does_not_anchor(
    tactile_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    tactile = robot_cell("rizon4s_sharpa").hands["primary"].tactile
    monkeypatch.setattr(tactile, "anchor_link_names", tuple(tactile.anchor_link_names)[:-1])
    with pytest.raises(ValueError, match=r"tactile.anchor_link_names: the plan records"):
        program_launch.check_cell(tactile_head.plan, "rizon4s_sharpa")


def test_refuse_a_driver_finger_order_the_cell_does_not_have(
    tactile_head: Head, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The robot's TacMap stream arrives in the cell's driver order: a plan recording another
    would match the wrong maps to the wrong fingers."""
    tactile = robot_cell("rizon4s_sharpa").hands["primary"].tactile
    monkeypatch.setattr(tactile, "driver_finger_order", tuple(tactile.finger_order))
    with pytest.raises(ValueError, match=r"tactile.driver_finger_order: the plan records"):
        program_launch.check_cell(tactile_head.plan, "rizon4s_sharpa")


def test_refuse_records_another_cell_does_not_have(ka_head: Head) -> None:
    """Each record names its cell camera; another cell's camera of that key, or none, refuses."""
    with pytest.raises(
        ValueError, match="cell 'rizon4s_sharpa' does not match recorded cameras:"
    ) as caught:
        program_launch.check_cameras(ka_head.plan, "rizon4s_sharpa")
    assert "\n  img_left_raw: recorded pose/link differs from cell camera 'left'" in str(
        caught.value
    )
    assert "\n  img_right_raw: recorded cell_camera 'right' is not in the cell" in str(caught.value)


def test_refuse_two_records_naming_one_cell_camera(ka_head: Head) -> None:
    plan = json.loads(json.dumps(ka_head.plan))
    plan["camera_records"]["img_right_raw"]["cell_camera"] = "left"
    with pytest.raises(
        ValueError, match="img_right_raw and img_left_raw identify the same cell camera 'left'"
    ):
        program_launch.check_cameras(plan, "kuka_allegro")


def _without_camera_records(plan: dict) -> dict:
    """An obsolete export without camera declarations."""
    return {k: v for k, v in plan.items() if k not in ("camera_pairs", "camera_records")}


def test_cameras_without_records_require_reexport(ka_head: Head) -> None:
    plan = _without_camera_records(ka_head.plan)
    with pytest.raises(ValueError, match="predates camera records; export the run again"):
        program_launch.check_cameras(plan, "kuka_allegro")


def test_refuse_a_wrist_camera_recorded_on_another_link(wrist_head: Head) -> None:
    # the run's record mounts its wrist camera on another link than the deploy cell's
    plan = json.loads(json.dumps(wrist_head.plan))
    plan["camera_records"]["img_wrist_raw"]["link"] = "palm_link"
    with pytest.raises(
        ValueError, match="img_wrist_raw: recorded pose/link differs from cell camera 'wrist'"
    ):
        program_launch.check_cameras(plan, "rizon4s_sharpa")


def test_refuse_a_record_naming_another_cell_camera(ka_head: Head) -> None:
    plan = json.loads(json.dumps(ka_head.plan))
    plan["camera_records"]["img_right_raw"]["cell_camera"] = "center"
    with pytest.raises(
        ValueError, match="img_right_raw: recorded pose/link differs from cell camera 'center'"
    ):
        program_launch.check_cameras(plan, "kuka_allegro")


# ── c4: the lifted refusals and their spawns ─────────────────────────────

PLAN = "deployment_plan.json"
# each cell's ZMQ cameras block for its stereo plans, by cell camera key (``CELL_CAMERAS``)
KA_ZMQ = {"left": 5580, "right": 5581}
DROID_LIFT = "Dextrah-Droid-Lift-Distill"
ZMQ = {"kuka_allegro": KA_ZMQ, "rizon4s_sharpa": {"left": 5580, "center": 5581}}
# the robot's ``--camera_port`` flags for each cell's stereo plans, by cell camera key
KA_CAMERA_PORTS = ("--camera_port", "left=5580", "--camera_port", "right=5581")
RS_CAMERA_PORTS = ("--camera_port", "left=5580", "--camera_port", "center=5581")
# The viser block in tests/test_launch_cmds.py and its robot-process arguments.
VISER_FLAGS = (
    "--viser_policy_port", "5590", "--viser_collision_port", "5593", "--viser_publish_hz", "10.0",
)  # fmt: skip


def _cell_cfg(run: Path, cell: str = "kuka_allegro", cameras: dict | None = None) -> dict:
    cfg = _program_cfg(run)
    cfg.update(cell=cell, cameras=cameras or dict(ZMQ[cell]))
    return cfg


def _with_clients(cfg: dict) -> dict:
    clients = _with_viser(_cfg())
    cfg.update(viser=clients["viser"])
    return cfg


def _client_cmd(process: str, cfg: dict, run: Path, task: str) -> list[str]:
    """Expected client wire arguments, including the recorded plan and camera scene."""
    plan = ("--plan", str(run / PLAN), "--cell", cfg["cell"])
    policy = (
        "--checkpoint",
        str(run / "nn" / "latest_policy.pth"),
        "--policy_config",
        str(run / "configs" / "dex_rl_exp.yaml"),
    )
    if process == "viser":
        return [
            sys.executable,
            "-m",
            "dextrah.deployment.play_viser",
            *policy,
            *plan,
            "--task",
            task,
            "--env_hydra_args",
            str(run / "env_hydra_args.txt"),
            "--robot_host",
            BIND,
            "--policy_port",
            "5590",
            "--collision_port",
            "5593",
            "--viser_host",
            "0.0.0.0",
            "--viser_port",
            "8080",
        ]
    raise ValueError(f"Unknown client: {process}")


def test_dispatch_cell_launch_spawns_the_sim_robot_and_viser(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    cfg = _with_clients(_cell_cfg(run))
    launched = _launch(cfg)
    robot = _robot_cmd(run, *KA_CAMERA_PORTS, *VISER_FLAGS)
    assert launched.spawned == [_sim_cmd(run), robot, _client_cmd("viser", cfg, run, KA_LIFT)]
    assert launched.single == []
    lines = launched.stdout.splitlines()
    assert 'PROGRAM_LAUNCH_EXITS {"sim": 0, "robot": 0, "viser": 0}' in lines


def test_dispatch_sim_views_reach_the_sim_worker_and_the_viser(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    cfg = _with_clients(_program_cfg(run))
    cfg["cell"] = "kuka_allegro"
    cfg["viser"]["truth_port"] = 5591
    sim, robot, viser = _launch(cfg, "--gui").spawned
    views = ("--gui", "--truth_port", "5591", "--truth_hz", "10.0")
    assert sim == [*_sim_cmd(run), *views]
    assert robot == _robot_cmd(run, *VISER_FLAGS)
    assert viser == [*_client_cmd("viser", cfg, run, KA_LIFT), "--truth_port", "5591"]


def test_dispatch_gui_opens_only_the_viewport(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    sim, robot = _launch(_program_cfg(run), "--gui").spawned
    assert sim == [*_sim_cmd(run), "--gui"]
    assert robot == _robot_cmd(run)


def test_refuse_gui_without_a_sim_worker(ka_head: Head, tmp_path: Path) -> None:
    cfg = _with_clients(_program_cfg(tmp_path / "run"))
    refused = "--gui: a sim-worker flag"
    assert f"\n  {refused}" in _refusal(cfg, ka_head.plan, gui=True, process="robot")


def test_refuse_truth_port_on_a_plan_whose_sim_computes_no_object_pose(
    ka_head: Head, tmp_path: Path
) -> None:
    plan = json.loads(json.dumps(ka_head.plan))
    sim = plan["processes"][PROCESS.SIM]
    sim["members"] = [member for member in sim["members"] if member != NODE.OBJECT_STATE]
    cfg = _with_clients(_program_cfg(tmp_path / "run"))
    cfg["viser"]["truth_port"] = 5591
    refused = "viser.truth_port: the plan's sim process computes no object pose"
    assert f"\n  {refused}" in _refusal(cfg, plan)
    assert refused not in _refusal(cfg | {"topology": "single"}, ka_head.plan)


@pytest.mark.parametrize("process", ["viser"])
def test_dispatch_process_runs_that_client_with_plan_and_cell(
    tactile_head: Head, tmp_path: Path, process: str
) -> None:
    run = _write_run(tmp_path, tactile_head)
    cfg = _with_clients(_cell_cfg(run, "rizon4s_sharpa"))
    cfg["tactile"] = {"port": 5682}
    launched = _launch(cfg, "--process", process)
    assert launched.single == [(process, _client_cmd(process, cfg, run, tactile_head.case.id))]
    assert launched.spawned == []


def test_print_plan_lists_every_child_of_a_cell_launch(tactile_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, tactile_head)
    cfg = _with_clients(_cell_cfg(run, "rizon4s_sharpa"))
    cfg["tactile"] = {"port": 5682}
    launched = _launch(cfg, "--print-plan")
    assert launched.spawned == [] and launched.single == []
    task = tactile_head.case.id
    sim = [*_sim_cmd(run)[:4], task, *_sim_cmd(run)[5:], "--tactile_port", "5682"]
    tail = ("--tactile_port", "5682", *RS_CAMERA_PORTS)
    robot = _robot_cmd(run, *tail, *VISER_FLAGS, task=task)
    commands = [line for line in launched.stdout.splitlines() if " cmd: " in line]
    assert commands == [
        "[launch] sim cmd: " + " ".join(sim),
        "[launch] robot cmd:  " + " ".join(robot),
        "[launch] viser cmd:  " + " ".join(_client_cmd("viser", cfg, run, task)),
    ]


LEFT_WRIST_ZMQ = {"left": 5580, "wrist": 5582}


def test_dispatch_left_wrist_zmq_cameras_give_the_robot_each_port(
    wrist_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, wrist_head)
    cfg = _program_cfg(run)
    cfg.update(cell="rizon4s_sharpa", cameras=dict(LEFT_WRIST_ZMQ))
    sim, robot = _launch(cfg).spawned
    assert sim == [*_sim_cmd(run)[:4], wrist_head.case.id, *_sim_cmd(run)[5:]]
    wrist_ports = ("--camera_port", "left=5580", "--camera_port", "wrist=5582")
    assert robot == _robot_cmd(run, *wrist_ports, task=wrist_head.case.id)


def test_refuse_viser_on_a_plan_without_the_stereo_pair(wrist_head: Head, tmp_path: Path) -> None:
    """The observer's scene draws both eyes at fixed poses (``RobotViserScene``); the wrist
    camera rides its link, so the launcher refuses before a child that would crash."""
    cfg = _with_clients(_cell_cfg(tmp_path / "run", "rizon4s_sharpa", dict(LEFT_WRIST_ZMQ)))
    (line,) = [line for line in _refusal(cfg, wrist_head.plan).splitlines() if "viser" in line]
    assert line == (
        "  viser: the Viser observer draws the stereo pair ['img_left_raw', 'img_right_raw'] at "
        "their fixed poses; the plan streams ['img_left_raw', 'img_wrist_raw'] — a mounted "
        "camera's view is a deployment follow-up"
    )
    del cfg["viser"]
    program_launch.program_refusals(cfg, _args(), wrist_head.plan)


def test_dispatch_sim_run_with_its_cell_spawns_the_same_commands(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    cfg = _program_cfg(run)
    cfg["cell"] = "kuka_allegro"
    assert _launch(cfg).spawned == [_sim_cmd(run), _robot_cmd(run)]


def test_template_cell_is_its_ka_lift_students(ka_head: Head) -> None:
    cfg = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy/program_ka_sim.yaml"))
    assert program_launch.check_cell(ka_head.plan, cfg["cell"]) is ka_head.case.cell


RS_STEREO_LIFT = "Dextrah-RizonSharpa-Lift-Distill-Program"


class DeployTemplate(NamedTuple):
    head: str  # the fixture exporting the stereo student it launches
    task: str
    robot_flags: tuple[str, ...]  # the robot command's flags after ``--manifest``


# Each deploy template beside program_ka_sim.yaml and the facts its launch states.
DEPLOY_TEMPLATES = {
    "program_rs_sim.yaml": DeployTemplate("rs_stereo_head", RS_STEREO_LIFT, ()),
}


@pytest.fixture(scope="module")
def rs_stereo_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == RS_STEREO_LIFT)
    return _export(case)


@pytest.mark.parametrize("name", ["program_ka_sim.yaml", *DEPLOY_TEMPLATES])
def test_deploy_template_refuses_until_its_entity_is_named(name: str) -> None:
    cfg = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy" / name))
    with pytest.raises(ValueError, match=r"deploy config wandb\.entity is '\?\?\?'"):
        launch.resolve_run(cfg)


@pytest.mark.parametrize("name", DEPLOY_TEMPLATES)
def test_deploy_template_refuses_until_its_run_is_named(name: str) -> None:
    cfg = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy" / name))
    cfg["wandb"]["entity"] = "team"
    with pytest.raises(ValueError, match=r"deploy config wandb\.run is '\?\?\?'"):
        launch.resolve_run(cfg)


@pytest.mark.parametrize("name", DEPLOY_TEMPLATES)
def test_deploy_template_launches_its_students_run(
    name: str, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Each template, its run and bind address named, passes every program refusal and the cell/camera checks
    and yields the commands its machine facts state."""
    fixture, task, robot_flags = DEPLOY_TEMPLATES[name]
    head = request.getfixturevalue(fixture)
    template = launch.load_deploy_config(str(REPO_ROOT / "configs/deploy" / name))
    run = _write_run(tmp_path, head)
    cfg = {
        **template,
        **{key: _program_cfg(run)[key] for key in ("wandb", "cache_root", "bind_address")},
    }
    launched = _launch(cfg, "--print-plan")
    assert launched.spawned == [] and launched.single == []
    shm = cfg["robot_shm"]
    commands = [
        # the sim worker creates the SHM the robot process attaches to, so it launches first
        "[launch] sim cmd: " + " ".join(_sim_cmd(run, task=task, shm=shm)),
        "[launch] robot cmd:  " + " ".join(_robot_cmd(run, *robot_flags, task=task, shm=shm)),
    ]
    if "viser" in cfg:
        commands.append("[launch] viser cmd:  " + " ".join(_client_cmd("viser", cfg, run, task)))
    assert [line for line in launched.stdout.splitlines() if " cmd: " in line] == commands


def test_cell_cameras_and_clients_are_not_refused(ka_head: Head, tmp_path: Path) -> None:
    cfg = _with_clients(_cell_cfg(tmp_path / "run"))
    program_launch.program_refusals(cfg, _args(), ka_head.plan)


def test_left_wrist_zmq_yaml_tactile_block_is_refused_by_the_program_not_a_key_error(
    wrist_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, wrist_head)
    cfg = _program_cfg(run)
    cfg.update(cell="rizon4s_sharpa", cameras=dict(LEFT_WRIST_ZMQ))
    cfg["tactile"] = {"port": 5683}
    with pytest.raises(ValueError, match="\n  tactile: the plan streams no TacMap"):
        _launch(cfg)


def test_refuse_a_camera_on_the_tactile_port_before_any_spawn(
    tactile_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, tactile_head)
    cfg = _program_cfg(run)
    cfg.update(cell="rizon4s_sharpa", cameras={**ZMQ["rizon4s_sharpa"], "center": 5682})
    cfg["tactile"] = {"port": 5682}
    spawned: list[list[str]] = []
    with pytest.raises(ValueError, match="cameras.center: port 5682 collides with tactile.port"):
        _launch(cfg, spawned=spawned)
    assert spawned == []


@pytest.mark.parametrize("need", ["ZMQ camera bindings", "viser"])
def test_refuse_zmq_cameras_or_a_client_without_a_cell(
    ka_head: Head, tmp_path: Path, need: str
) -> None:
    cfg = _program_cfg(tmp_path / "run")
    if need == "ZMQ camera bindings":
        cfg["cameras"] = dict(KA_ZMQ)
    else:
        cfg[need] = _with_viser(_cfg())[need]
    cfg.pop("cell", None)
    (line,) = [
        line for line in _refusal(cfg, ka_head.plan).splitlines() if line.startswith("  cell: ")
    ]
    assert line.startswith("  cell: required with ") and need in line
    assert line.endswith(f"one of {list(ROBOT_CELLS)}, never a default")


def test_refuse_a_cell_that_is_not_a_robot_cell_by_name(ka_head: Head, tmp_path: Path) -> None:
    cfg = _cell_cfg(tmp_path / "run", cell="kuka", cameras=dict(KA_ZMQ))
    assert "\n  cell: 'kuka' is not a robot cell; the cells are [" in _refusal(cfg, ka_head.plan)


@pytest.fixture(scope="module")
def droid_head() -> Head:
    (case,) = (case for case in DEPLOY_CASES if case.id == DROID_LIFT)
    return _export(case)


def test_accept_the_sim_plant_for_a_cell_that_needs_joint_units(
    droid_head: Head, tmp_path: Path
) -> None:
    # The sim plant already speaks the policy's units.
    cfg = dict(_program_cfg(tmp_path / "run"), cell="droid_fr3")
    program_launch.program_refusals(cfg, _args(), droid_head.plan)


def test_refuse_a_cell_the_plan_does_not_match_before_any_spawn(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    spawned: list[list[str]] = []
    with pytest.raises(
        ValueError, match="cell 'rizon4s_sharpa' does not match the plan:\n  joints"
    ):
        _launch(_cell_cfg(run, "rizon4s_sharpa"), spawned=spawned)
    assert spawned == []


def test_refuse_a_cell_camera_the_run_does_not_calibrate_before_any_spawn(
    ka_head: Head, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _write_run(tmp_path, ka_head)
    monkeypatch.delitem(robot_cell("kuka_allegro").cameras, "right")
    spawned: list[list[str]] = []
    # the run records the cell's left and right eyes; the cell no longer has the right one
    refusal = "img_right_raw: recorded cell_camera 'right' is not in the cell"
    with pytest.raises(ValueError, match=refusal):
        _launch(_cell_cfg(run), spawned=spawned)
    assert spawned == []


@pytest.mark.parametrize(
    ("cameras", "refused"),
    [
        (
            {**KA_ZMQ, "transport": "zmq"},
            "cameras.transport is not a camera of cell 'kuka_allegro'; cameras are ['center', 'left', 'right']",
        ),
        ({**KA_ZMQ, "input_resolution": [480, 640]}, "cameras.input_resolution is not a camera"),
        ({**KA_ZMQ, "center": 5582}, "cameras.center binds an unused cell camera"),
        ({"left": 5580}, "img_right_raw: missing binding for cell camera 'right'"),
        ({**KA_ZMQ, "left": "5580"}, "cameras.left: port must be an integer in 1..65535, got '5580'"),
        (
            {"left_port": 5580, "right_port": 5581},
            "cameras.left_port is retired; use cameras.left",
        ),
        ({**KA_ZMQ, "right": 5590}, "cameras.right: port 5590 collides with viser.policy_port"),
    ],
    ids=[
        "transport",
        "input-resolution",
        "unused-camera",
        "missing-camera",
        "port-type",
        "retired-key",
        "viser-port",
    ],
)  # fmt: skip
def test_refuse_a_cameras_block_that_is_not_the_plans_cameras(
    ka_head: Head, tmp_path: Path, cameras: dict, refused: str
) -> None:
    cfg = _with_clients(_cell_cfg(tmp_path / "run", cameras=cameras))
    with pytest.raises(ValueError, match="camera bindings refused:") as caught:
        program_launch.launch_transport(cfg, ka_head.plan, None)
    assert f"\n  {refused}" in str(caught.value)


@pytest.mark.parametrize("camera_port", [5591, 5592])
def test_viser_leaves_former_truth_ports_available_for_cameras(
    ka_head: Head, tmp_path: Path, camera_port: int
) -> None:
    cfg = _with_clients(_cell_cfg(tmp_path / "run", cameras={**KA_ZMQ, "right": camera_port}))
    transport = program_launch.launch_transport(cfg, ka_head.plan, None)
    assert transport.camera_ports["right"] == camera_port


@pytest.mark.parametrize(
    ("key", "port", "shared"),
    [
        ("truth_port", 5590, ["viser.policy_port", "viser.truth_port"]),
        ("policy_port", 5593, ["viser.policy_port", "viser.collision_port"]),
    ],
    ids=["truth-policy", "policy-collision"],
)
def test_refuse_two_services_on_one_port_before_spawning(
    ka_head: Head, tmp_path: Path, key: str, port: int, shared: list[str]
) -> None:
    cfg = _with_clients(_program_cfg(tmp_path / "run"))
    cfg["viser"][key] = port
    with pytest.raises(ValueError, match="each of these port groups names one TCP port") as caught:
        program_launch.launch_transport(cfg, ka_head.plan, None)
    assert str(shared) in str(caught.value)
    assert str(caught.value).startswith("[launch] ")


def test_refuse_a_plans_zmq_cameras_without_records(ka_head: Head, tmp_path: Path) -> None:
    run = _write_run(tmp_path, ka_head)
    (run / "deployment_plan.json").write_text(json.dumps(_without_camera_records(ka_head.plan)))
    cfg = _program_cfg(run)
    cfg.update(cell="kuka_allegro", cameras=dict(KA_ZMQ))
    spawned: list[list[str]] = []
    with pytest.raises(ValueError, match="predates camera records; export the run again"):
        _launch(cfg, spawned=spawned)
    assert spawned == []


def test_plan_binds_the_sim_plants_shm_cameras(ka_head: Head, tmp_path: Path) -> None:
    cfg = _program_cfg(tmp_path / "run")
    cfg["cell"] = "kuka_allegro"
    assert program_launch.launch_transport(cfg, ka_head.plan, None) == program_launch.Transport(
        None, {}
    )


def test_camera_free_plan_needs_no_camera_bindings(ka_head: Head, tmp_path: Path) -> None:
    """A camera-free plan needs no camera binding."""
    plan = json.loads(json.dumps(ka_head.plan))
    plan["camera_records"], plan["camera_pairs"] = {}, []
    policy = plan["processes"]["policy"]
    for field in ("inputs", "input_shapes", "input_dtypes"):
        policy[field] = {k: v for k, v in policy[field].items() if camera_stream(k) is None}
    cfg = _cell_cfg(tmp_path / "run", "kuka_allegro", {})
    cfg["cameras"] = {}
    assert program_launch.launch_transport(cfg, plan, None) == program_launch.Transport(None, {})


def test_transport_binds_each_cell_camera_key_in_plan_order(
    tactile_head: Head, tmp_path: Path
) -> None:
    """The robot gets each camera's TCP port under its cell camera key: on the Rizon-Sharpa
    cell the plan's right eye is the center camera."""
    cfg = _cell_cfg(tmp_path / "run", "rizon4s_sharpa", {"center": 5581, "left": 5580})
    cfg["tactile"] = {"port": 5682}
    assert program_launch.launch_transport(cfg, tactile_head.plan, 5682) == (
        program_launch.Transport(5682, {"left": 5580, "center": 5581})
    )
    assert list(program_launch.launch_transport(cfg, tactile_head.plan, 5682).camera_ports) == [
        "left",
        "center",
    ]


def test_robot_command_of_a_cell_launch_parses_with_the_robot_parser(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    (_, robot, _) = _launch(_with_clients(_cell_cfg(run))).spawned
    args = program_launch.parse_args(robot[3:])
    assert args.camera_ports == {"left": 5580, "right": 5581}
    viser = (args.viser_policy_port, args.viser_collision_port, args.viser_publish_hz)
    assert viser == (5590, 5593, 10.0)


@pytest.mark.parametrize(
    "extra",
    [
        ("--viser_policy_port", "5590", "--viser_publish_hz", "10"),
        ("--camera_port", "left=5580", "--camera_port", "left=5581"),
        ("--camera_port", "left"),
    ],
    ids=[
        "partial-viser", "camera-twice", "camera-without-port",
    ],
)  # fmt: skip
def test_refuse_robot_process_flags_that_do_not_go_together(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    argv = [*_robot_argv(tmp_path), *extra]
    with pytest.raises(SystemExit):
        program_launch.parse_args(argv)


def test_robot_process_takes_no_episode_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sim worker owns the episode stop: the robot has no second count to stop on."""
    argv = [*_robot_argv(tmp_path), "--num_episodes", "2"]
    with pytest.raises(SystemExit):
        program_launch.parse_args(argv)
    assert "unrecognized arguments: --num_episodes 2" in capsys.readouterr().err


def test_driver_order_wire_reaches_bound_tactile_feed_in_plan_order(tactile_head: Head) -> None:
    """An exported plan's TacMap stream as robot-control publishes it — the two-part wire, the
    maps in the record's driver_finger_order — drained from an out-of-order TCP burst and
    delivered in the plan's finger_order, each map matched by name."""
    from dextrah.deployment.sim_shm import TACTILE_MAP_DIM

    plan = tactile_head.plan
    record = plan["tactile_record"]
    fingers, driver = record["finger_order"], record["driver_finger_order"]
    assert driver != fingers
    step = record["resolution_step"]
    tcp, *camera_tcp = free_ports(1 + len(plan["camera_records"]))
    camera_ports = {
        camera["cell_camera"]: number
        for camera, number in zip(plan["camera_records"].values(), camera_tcp, strict=True)
    }
    epoch = time.time_ns()
    feeds = program_launch.bind_feeds(
        plan, SHM, tcp, camera_ports, clock=lambda: epoch, bind_address="127.0.0.1"
    )
    publisher = zmq.Context.instance().socket(zmq.PUSH)
    publisher.setsockopt(zmq.SNDTIMEO, 1000)
    publisher.connect(f"tcp://127.0.0.1:{tcp}")
    try:
        (tactile,) = [feed for feed in feeds if feed.ports == (PORT.TACTILE_DEFORM_RAW,)]
        grid = TACTILE_MAP_DIM // step
        maps = np.arange(len(fingers) * grid**2, dtype=np.uint8).reshape(len(fingers), grid, grid)
        wire = np.stack([maps[fingers.index(name)] for name in driver])
        # The newer sentinel shares the older frames' pipe, proving they arrived.
        for deltas in ((300,), (100, 200, 400)):
            for delta in deltas:
                publisher.send_multipart(
                    pack_zmq_frame(wire + delta // 100, (grid, grid), epoch + delta)
                )
            deadline = time.monotonic() + 5.0
            while (delivery := tactile.poll()) is None:
                assert time.monotonic() < deadline, "no tactile frame reached bind_feeds"
                time.sleep(0.01)
            frames, stamp = delivery
            assert stamp == epoch + deltas[-1]
            assert np.array_equal(
                frames[PORT.TACTILE_DEFORM_RAW][0].numpy(), maps + deltas[-1] // 100
            )
        assert tactile.poll() is None
        assert tactile.frames == 2 and tactile.last_stamp_ns == epoch + 400
    finally:
        publisher.close(linger=0)
        for feed in feeds:
            feed.close()


def test_feeds_bind_only_their_address(tactile_head: Head) -> None:
    """Every camera and the TacMap feed bind ``bind_address``, no other interface."""
    plan = tactile_head.plan
    tcp, *camera_tcp = free_ports(1 + len(plan["camera_records"]))
    camera_ports = {
        camera["cell_camera"]: number
        for camera, number in zip(plan["camera_records"].values(), camera_tcp, strict=True)
    }
    feeds = program_launch.bind_feeds(
        plan, SHM, tcp, camera_ports, clock=wall_ns, bind_address=OTHER_LOOPBACK
    )
    try:
        assert not any(bindable([port], OTHER_LOOPBACK) for port in (tcp, *camera_tcp))
        assert bindable([tcp, *camera_tcp], "127.0.0.1")
    finally:
        for feed in feeds:
            feed.close()


def test_feed_zmq_camera_ports_bind_one_feed_per_plan_camera(wrist_head: Head) -> None:
    left, wrist = free_ports(2)
    bound = program_launch.bind_feeds(
        wrist_head.plan,
        SHM,
        None,
        {"wrist": wrist, "left": left},
        clock=wall_ns,
        bind_address="127.0.0.1",
    )
    try:
        assert [(feed.ports, type(feed)) for feed in bound] == [
            (("img_left_raw",), camera_feeds.ZmqFeed),
            (("img_wrist_raw",), camera_feeds.ZmqFeed),
        ]
        assert [feed.label for feed in bound] == [
            f"camera 'img_left_raw' port {left}",
            f"camera 'img_wrist_raw' port {wrist}",
        ]
        assert all(feed.clock is wall_ns for feed in bound)
    finally:
        for feed in bound:
            feed.close()


def test_feed_stereo_pair_binds_one_paired_feed(ka_head: Head) -> None:
    """The plan's declared pair is one feed of both ports, in pair order, within the matcher's
    8.5 ms tolerance."""
    left, right = free_ports(2)
    bound = program_launch.bind_feeds(
        ka_head.plan,
        SHM,
        None,
        {"left": left, "right": right},
        clock=wall_ns,
        bind_address="127.0.0.1",
    )
    try:
        (pair,) = bound
        assert isinstance(pair, camera_feeds.PairedCameraFeed)
        assert pair.ports == ("img_left_raw", "img_right_raw")
        assert pair.tolerance_ns == 8_500_000
        assert [member.label for member in pair.members] == [
            f"camera 'img_left_raw' port {left}",
            f"camera 'img_right_raw' port {right}",
        ]
    finally:
        for feed in bound:
            feed.close()


@pytest.mark.parametrize(
    ("ports", "refusal"),
    [
        ({"left": 5580}, r"keys \['left'\] are not the plan's cell cameras \['left', 'right'\]"),
        (
            {"img_left_raw": 5580, "img_right_raw": 5581},
            r"keys \['img_left_raw', 'img_right_raw'\] are not the plan's cell cameras",
        ),
    ],
    ids=["missing-key", "plan-ports"],
)
def test_refuse_zmq_camera_keys_that_are_not_the_plans_cell_cameras(
    ka_head: Head, ports: dict, refusal: str
) -> None:
    with pytest.raises(ValueError, match=refusal):
        program_launch.bind_feeds(
            ka_head.plan, SHM, None, ports, clock=wall_ns, bind_address="127.0.0.1"
        )


@pytest.fixture(scope="module")
def gazed_head() -> Head:
    case = next(case for case in DEPLOY_CASES if "Foveated" in case.id)
    return _export(case)


GAZED_CAMERA = "basler_center"


def test_sim_plant_binds_the_lens_cameras_whole_frame_region(gazed_head: Head) -> None:
    """The sim plant's camera region carries the lens's whole frame, as a robot's ZMQ port
    does, and the instruction is the sim plant's to draw, on its stream region."""
    name = f"program_lens_{uuid.uuid4().hex}"
    bound = program_launch.bind_feeds(
        gazed_head.plan,
        name,
        None,
        None,
        clock=time.time_ns,
        bind_address=BIND,
    )
    try:
        assert [(feed.ports, type(feed)) for feed in bound] == [
            ((PORT.IMG_LEFT_RAW,), camera_feeds.ShmCameraFeed),
            ((PORT.INSTRUCTION_INDEX,), program_feeds.ShmStreamFeed),
        ]
        region_name = sim_worker.region_name(name, PORT.IMG_LEFT_RAW)
        camera = bound[0]
        assert isinstance(camera, camera_feeds.ShmCameraFeed)
        assert (camera.region, camera.hw) == (region_name, (1200, 1920))
        assert bound[1].label == f"stream region '{name}_{PORT.INSTRUCTION_INDEX}'"
    finally:
        for feed in bound:
            feed.close()


def test_foveated_run_states_its_deployed_pooling_apart_from_its_traced_cameras(
    gazed_head: Head,
) -> None:
    """Training's camera pools on ``pool_enabled`` and the policy's sampler on
    ``pool_enabled_deploy``, both at the run's ``pool_res_mult``: neither takes the other's."""
    stated = gazed_head.env.cfg.foveated_camera
    nodes = gazed_head.program.graph.nodes
    camera, sampler = nodes[NODE.FOVEATED_CAMERA].cfg, nodes[NODE.RETINA_SAMPLER].cfg
    assert (camera.pool_enabled, camera.pool_res_mult) == (
        stated.pool_enabled,
        stated.pool_res_mult,
    )
    assert (sampler.pool_enabled, sampler.pool_res_mult) == (
        stated.pool_enabled_deploy,
        stated.pool_res_mult,
    )
    # The run traces one ray per sample and deploys pooled.
    assert (camera.pool_enabled, sampler.pool_enabled, stated.pool_res_mult) == (False, True, 2)


def test_foveated_run_forwards_nondefault_pooling_to_each_camera(gazed_head: Head) -> None:
    cfg = gazed_head.case.cfg_factory()
    cfg.foveated_camera.pool_enabled = True
    cfg.foveated_camera.pool_enabled_deploy = False
    cfg.foveated_camera.pool_res_mult = 3
    program = cfg.build_program(fake_env_for(cfg))
    nodes = program.graph.nodes

    camera, sampler = nodes[NODE.FOVEATED_CAMERA].cfg, nodes[NODE.RETINA_SAMPLER].cfg
    assert (camera.pool_enabled, camera.pool_res_mult) == (True, 3)
    assert (sampler.pool_enabled, sampler.pool_res_mult) == (False, 3)


def test_rs_sim_yaml_launches_the_foveated_run(gazed_head: Head, tmp_path: Path) -> None:
    documented = yaml.safe_load((REPO_ROOT / "configs/deploy/program_rs_sim.yaml").read_text())
    cfg = {
        **documented,
        **{
            key: _program_cfg(tmp_path / "run")[key]
            for key in ("wandb", "cache_root", "bind_address")
        },
    }
    program_launch.program_refusals(cfg, _args(), gazed_head.plan)


def test_mock_driver_has_no_prediction_head() -> None:
    driver = program_launch.MockDriver(PortSpec((1, 11), torch.float32), "cpu")
    assert driver.has_pred_obj is False
    with pytest.raises(RuntimeError, match="no object-position prediction"):
        driver.pred_obj


# ── c2: the manifest's timing against the scaffold's ─────────────────────


@pytest.fixture(scope="module")
def ka_scaffold() -> SimpleNamespace:
    return program_scaffold(KA_LIFT, "cpu", TOKENS.split())


def test_timing_manifest_of_the_scaffold_passes(ka_scaffold: SimpleNamespace) -> None:
    cfg = ka_scaffold.cfg
    program_launch.check_timing(_manifest(cfg.sim.dt, cfg.decimation), cfg, "m.yaml")


@pytest.mark.parametrize("field", ["physics_dt", "env_decimation"])
def test_timing_refuse_manifest_that_disagrees_with_the_scaffold(
    ka_scaffold: SimpleNamespace, field: str
) -> None:
    cfg = ka_scaffold.cfg
    timing = {"physics_dt": cfg.sim.dt, "env_decimation": cfg.decimation}
    timing[field] *= 2
    with pytest.raises(ValueError, match="m.yaml records physics_dt") as caught:
        program_launch.check_timing(_manifest(**timing), cfg, "m.yaml")
    assert f"sim.dt={cfg.sim.dt!r}, decimation={cfg.decimation!r}" in str(caught.value)


def test_timing_robot_process_refuses_before_building_its_host(
    ka_head: Head, tmp_path: Path
) -> None:
    run = _write_run(tmp_path, ka_head)
    _manifest(ka_head.env.cfg.sim.dt, ka_head.env.cfg.decimation + 1).save(
        str(run / "deployment_manifest.yaml")
    )
    argv = _robot_argv(run)
    argv[argv.index("--device") + 1] = "cpu"
    with (
        patch("dextrah.deployment.program.host.ProgramRobotHost") as host,
        pytest.raises(ValueError, match="env_decimation="),
    ):
        program_launch.main(argv)
    host.assert_not_called()


# ── the robot process's feeds before the loop ─────────────────────────────


class _LateFeed:
    """A device feed of ``ports`` whose publisher starts late: silent for its first ``silent``
    polls. It counts its deliveries and keeps the newest stamp, as a concrete feed does."""

    def __init__(self, silent: int, *ports: str) -> None:
        self.ports = ports
        self.silent = silent
        self.polls = 0
        self.frames = 0
        self.last_stamp_ns: int | None = None

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        self.polls += 1
        if self.polls <= self.silent:
            return None
        self.frames += 1
        self.last_stamp_ns = self.polls
        return dict.fromkeys(self.ports, torch.zeros(1)), self.polls

    def close(self) -> None:
        pass


def test_robot_process_consumes_no_frame_before_the_loop(
    ka_head: Head, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The sim plant has its frames before its first state: nothing is consumed before the
    loop, whose startup wait has the post-reset budget. The exit report names each port."""
    run = _write_run(tmp_path, ka_head)
    argv = _robot_cmd(run, mock=True)[3:]
    argv[argv.index("--device") + 1] = "cpu"
    late = (_LateFeed(3, "img_left_raw"), _LateFeed(20, "img_right_raw"))
    polls_at_loop: dict[str, int] = {}

    def loop(host: object, client: object, **kwargs: object) -> None:
        polls_at_loop.update({feed.ports[0]: feed.polls for feed in late})
        assert kwargs["feed_stale_s"] == 0.2

    with (
        patch.object(program_launch, "bind_feeds", return_value=late),
        patch("dextrah.deployment.program.host.ProgramRobotHost"),
        patch("dextrah.deployment.play_robot._open_shm"),
        patch("dextrah.deployment.play_robot._wait_first_state"),
        patch("dextrah.deployment.program.robot_loop.run", side_effect=loop),
    ):
        program_launch.main(argv)
    (report,) = [
        json.loads(line.removeprefix(program_launch.FEEDS_MARKER + " "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(program_launch.FEEDS_MARKER + " ")
    ]
    assert polls_at_loop == {"img_left_raw": 0, "img_right_raw": 0}
    assert report == dict.fromkeys(
        ("img_left_raw", "img_right_raw"), {"frames": 0, "last_stamp_ns": None}
    )


def test_robot_process_boots_the_policy(ka_head: Head, tmp_path: Path) -> None:
    """The host boots the policy, which drives from the first tick."""
    run = _write_run(tmp_path, ka_head)
    argv = _robot_cmd(run, mock=True)[3:]
    argv[argv.index("--device") + 1] = "cpu"
    with (
        patch.object(program_launch, "bind_feeds", return_value=()),
        patch("dextrah.deployment.program.host.ProgramRobotHost") as host,
        patch("dextrah.deployment.play_robot._open_shm"),
        patch("dextrah.deployment.play_robot._wait_first_state"),
        patch("dextrah.deployment.program.robot_loop.run"),
    ):
        program_launch.main(argv)
    assert host.call_args.kwargs["boot"] == "policy"


def test_robot_process_started_directly_refuses_a_plan_without_camera_records(
    ka_head: Head, tmp_path: Path
) -> None:
    """A robot process started without the launcher still refuses the ZMQ cameras of a plan
    that records no calibration, before any camera socket, SHM region or host."""
    run = _write_run(tmp_path, ka_head)
    recorded = {
        k: v for k, v in ka_head.plan.items() if k not in ("camera_pairs", "camera_records")
    }
    (run / "deployment_plan.json").write_text(json.dumps(recorded))
    argv = _robot_cmd(run, *KA_CAMERA_PORTS)[3:]
    argv[argv.index("--device") + 1] = "cpu"
    with (
        patch.object(camera_feeds, "zmq_pair") as pair,
        patch.object(camera_feeds, "zmq_camera") as camera,
        patch("dextrah.deployment.program.host.ProgramRobotHost") as host,
        patch("dextrah.deployment.play_robot._open_shm", side_effect=AssertionError("ran")),
        pytest.raises(ValueError, match="predates camera records; export the run again"),
    ):
        program_launch.main(argv)
    pair.assert_not_called()
    camera.assert_not_called()
    host.assert_not_called()


@pytest.mark.parametrize(
    ("contract", "refusal"),
    [
        (None, "structural observation contract"),
        ({"version": 1, "records": {}}, "records"),
    ],
)
def test_robot_process_refuses_a_sidecar_without_a_structural_contract(
    ka_head: Head, tmp_path: Path, contract: ObservationCatalog | None, refusal: str
) -> None:
    """Missing or malformed structural metadata fails before any camera, SHM or host."""
    run = _write_run(tmp_path, ka_head)
    sidecar = run / "nn" / "latest_policy_meta.pkl"
    meta = CheckpointMetadata.load(str(sidecar))
    meta.obs_contract = contract
    meta.save(str(sidecar))
    argv = _robot_cmd(run, *KA_CAMERA_PORTS)[3:]
    argv[argv.index("--device") + 1] = "cpu"
    with (
        patch.object(camera_feeds, "zmq_pair") as pair,
        patch.object(camera_feeds, "zmq_camera") as camera,
        patch("dextrah.deployment.program.host.ProgramRobotHost") as host,
        patch("dextrah.deployment.play_robot._open_shm", side_effect=AssertionError("ran")),
        pytest.raises(ValueError, match=re.escape(refusal)),
    ):
        program_launch.main(argv)
    pair.assert_not_called()
    camera.assert_not_called()
    host.assert_not_called()


@pytest.mark.parametrize("binding", ["left:5580", "left=0", "left=65536", "left=70000"])
def test_camera_port_syntax_error_names_the_binding(
    binding: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        program_launch.parse_args(["--camera_port", binding])
    assert f"{binding!r} is not <camera input>=<TCP port in 1..65535>" in capsys.readouterr().err


def test_robot_process_reports_a_plant_stall_and_waits(
    ka_head: Head, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The robot's stall rule: a sim worker descheduled past ``FATAL_S`` on a loaded host is
    reported and waited for."""
    run = _write_run(tmp_path, ka_head)
    argv = _robot_cmd(run, mock=True)[3:]
    argv[argv.index("--device") + 1] = "cpu"
    loop_kwargs: dict[str, object] = {}
    with (
        patch.object(program_launch, "bind_feeds", return_value=()),
        patch("dextrah.deployment.program.host.ProgramRobotHost"),
        patch("dextrah.deployment.play_robot._open_shm"),
        patch("dextrah.deployment.play_robot._wait_first_state"),
        patch(
            "dextrah.deployment.program.robot_loop.run",
            side_effect=lambda host, client, **kwargs: loop_kwargs.update(kwargs),
        ),
    ):
        program_launch.main(argv)
    assert loop_kwargs["gate_stall_fatal"] is False

    monitor = GateStallMonitor(fatal=loop_kwargs["gate_stall_fatal"])
    with patch("dextrah.deployment.utils.time.monotonic") as monotonic:
        monotonic.return_value = 0.0
        monitor.start()
        monotonic.return_value = GateStallMonitor.FATAL_S + 1.0
        monitor.poll(7)
        assert "plant clock stalled: cpp_seq=7 for 6.0s (tick gate unsatisfied)" in (
            capsys.readouterr().out
        )


@pytest.fixture
def camera_region(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimCameraSharedMemory]:
    """A 4x6 camera region the sim worker's writer publishes; the feed cases run with the
    monotonic clock patched to 100 ns."""
    region = SimCameraSharedMemory(f"test_camera_{uuid.uuid4().hex[:12]}", 6, 4)
    monkeypatch.setattr(camera_feeds.time, "monotonic_ns", lambda: 100)
    yield region
    region.close()


def wall_ns() -> int:
    """The SHM feed cases' injected wall clock: 900 ns past the patched monotonic 100 ns, the
    offset that maps a region stamp of 300 ns to 1200 ns."""
    return 1000


def _fill(value: int) -> np.ndarray:
    return np.full((4, 6, 3), value, dtype=np.uint8)


def test_camera_feed_returns_newest_frame_and_wall_stamp(
    camera_region: SimCameraSharedMemory,
) -> None:
    feed = camera_feeds.ShmCameraFeed(
        "img_left_raw", camera_region.name, PortSpec((1, 4, 6, 3), torch.uint8), wall_ns
    )
    assert feed.reader is None
    assert feed.poll() is None
    assert feed.reader is not None
    camera_region.write_color_frame(_fill(1), 200)
    camera_region.write_color_frame(_fill(2), 300)
    delivery, stamp = feed.poll()
    assert stamp == 1200 and list(delivery) == ["img_left_raw"]
    frame = delivery["img_left_raw"]
    assert frame.shape == (1, 4, 6, 3) and frame.dtype == torch.uint8
    assert (feed.frames, feed.last_stamp_ns) == (1, 1200)
    assert torch.all(frame == 2)
    assert feed.poll() is None
    camera_region.write_color_frame(_fill(3), 299)
    assert feed.poll() is None
    assert torch.all(frame == 2), "the delivered frame owns its bytes"
    feed.close()


def test_camera_feed_refuses_a_region_of_another_size(monkeypatch: pytest.MonkeyPatch) -> None:
    region = SimCameraSharedMemory(f"test_camera_{uuid.uuid4().hex[:12]}", 6, 5)
    try:
        feed = camera_feeds.ShmCameraFeed(
            "img_left_raw", region.name, PortSpec((1, 4, 6, 3), torch.uint8), wall_ns
        )
        with pytest.raises(ValueError, match="color frame is 5x6 \\(HxW\\), expected 4x6"):
            feed.poll()
    finally:
        region.close()


@pytest.mark.parametrize(
    "spec",
    [
        PortSpec((4, 6, 3), torch.uint8),
        PortSpec((1, 4, 6, 1), torch.uint8),
        PortSpec((1, 0, 6, 3), torch.uint8),
        PortSpec((1, 4, 6, 3), torch.float32),
    ],
)
def test_camera_feed_refuses_unsupported_plan(spec: PortSpec) -> None:
    with pytest.raises(ValueError, match="test_camera.*plan declares"):
        camera_feeds.ShmCameraFeed("img_left_raw", "test_camera", spec, wall_ns)


def test_camera_feed_names_a_missing_region() -> None:
    feed = camera_feeds.ShmCameraFeed(
        "img_left_raw", "test_camera_absent", PortSpec((1, 4, 6, 3), torch.uint8), wall_ns
    )
    with pytest.raises(FileNotFoundError, match="shm_test_camera_absent"):
        feed.poll()


def _run_logged(command: list[str], log_path: Path, *, timeout: int = 600) -> str:
    """Run a real child tree; preserve its log and reap the tree on a timeout."""
    with log_path.open("w") as log:
        log.write("COMMAND " + repr(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=checkout_env(),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise AssertionError(f"timed out: {command}\n{log_path.read_text()[-12000:]}") from None
    output = log_path.read_text()
    assert code == 0, f"{command} exited {code}\n{output[-16000:]}"
    return output


# A sim deploy template and the keys a launch here goes without. The KA template launches
# every robot's head, so its KA cell goes: a sim launch without clients needs none.
KA_SIM = ("program_ka_sim.yaml", ("cell",))
# Without its cortex block the policy drives from the first tick.
RS_SIM = ("program_rs_sim.yaml", ("cortex",))


def _launch_run(
    run_dir: Path,
    directory: Path,
    *,
    template: tuple[str, tuple[str, ...]],
    mock: bool,
    episodes: int | None,
    lockstep: str | None = None,
) -> dict[str, dict[str, int | dict[str, int]]]:
    plan = json.loads((run_dir / "deployment_plan.json").read_text())
    name, without = template
    cfg = yaml.safe_load((REPO_ROOT / "configs/deploy" / name).read_text())
    for key in without:
        del cfg[key]
    cfg["wandb"] = {"entity": "nvidia", "project": "local-smoke", "run": run_dir.name}
    cfg["cache_root"] = str(run_dir.parent)
    cfg["robot_shm"] = f"program_launch_{uuid.uuid4().hex}"
    cfg["device"] = "cuda:0"
    if plant_ports(plan).tactile is not None:
        (port,) = free_ports(1)
        cfg["tactile"] = {"port": port}
    cfg_path = directory / "deploy.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    # the robot stops at its tick count, or the plant at its counted episodes
    stop = ["--num_ticks", "200"] if episodes is None else ["--num_episodes", str(episodes)]
    command = [
        sys.executable,
        "-m",
        "dextrah.deployment.launch",
        "--config",
        str(cfg_path),
        *stop,
        "--seed",
        str(SEED),
    ]
    if lockstep is not None:
        command.extend(["--lockstep", lockstep])
    if mock:
        command.append("--mock")
        # Keep launcher resolution, supervision and both children real; the sim entry
        # adds per-adoption assertions around the production plant.
        command[2:3] = ["tests.program_shm_smoke", "--launch-worker"]
    output = _run_logged(command, directory / "launch.log")
    # the robot process boots the policy
    assert "[robot] boots in 'policy'" in output, output[-8000:]
    counts = {}
    for line in output.splitlines():
        for marker in (
            "PROGRAM_ROBOT_COUNTS",
            "PROGRAM_SIM_COUNTS",
            "PROGRAM_LAUNCH_EXITS",
            "PROGRAM_SIM_PAIRING_CHECKS",
            "PROGRAM_SIM_FREE_RUN_CHECKS",
        ):
            if line.startswith(marker + " "):
                assert marker not in counts, output[-8000:]
                counts[marker] = json.loads(line.removeprefix(marker + " "))
    expected = {"PROGRAM_ROBOT_COUNTS", "PROGRAM_SIM_COUNTS", "PROGRAM_LAUNCH_EXITS"}
    if mock:
        expected.add(
            "PROGRAM_SIM_PAIRING_CHECKS" if lockstep == "step" else "PROGRAM_SIM_FREE_RUN_CHECKS"
        )
    assert set(counts) == expected, output[-8000:]
    assert counts["PROGRAM_LAUNCH_EXITS"] == {"sim": 0, "robot": 0}, output[-8000:]
    assert counts["PROGRAM_ROBOT_COUNTS"]["ticks"] > 0
    assert counts["PROGRAM_SIM_COUNTS"]["adopted"] > 0
    sim = counts["PROGRAM_SIM_COUNTS"]
    if lockstep == "step":
        assert sim["dropped"] == 0
        assert sim["stale"] <= 2
        if mock:
            assert counts["PROGRAM_SIM_PAIRING_CHECKS"] == {
                "paired": sim["adopted"],
                "stale_after_pairing": 0,
            }
    else:
        assert sim["waits"] == 0
        assert sum(sim["lags"].values()) == sim["adopted"]
        stale_adopted = sum(count for lag, count in sim["lags"].items() if int(lag) > 0)
        assert stale_adopted <= sim["stale"] <= stale_adopted + sim["dropped"]
        if mock:
            assert counts["PROGRAM_SIM_FREE_RUN_CHECKS"] == {
                "adopted": sim["adopted"],
                "lags": sim["lags"],
            }
    if episodes is None:
        assert counts["PROGRAM_ROBOT_COUNTS"]["ticks"] == 200
    else:
        # counted episodes begin at a done after the first command: one more reset at least
        assert sim["episodes"] == episodes
        assert 0 <= sim["successes"] <= episodes
        assert sim["resets"] >= episodes + 1
    evidence = {"run_dir": str(run_dir), "command": command, "counts": counts}
    (directory / "counts.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("PROGRAM_LAUNCH_EVIDENCE " + json.dumps(evidence), flush=True)
    return counts


@pytest.mark.parametrize("wrapper", ["launcher", "smoke"])
def test_command_wrapper_preserves_the_locked_read_echo(wrapper: str) -> None:
    from dextrah.deployment.sim_shm import ShmClient, SimRobotSharedMemory
    from tests.program_shm_smoke import ObservedClient, SmokeCounts

    name = f"program_echo_{uuid.uuid4().hex}"
    region = SimRobotSharedMemory(name, 2, robot_type=5, episodic=True)
    try:
        client = ShmClient(name, 2)
        try:
            observed = (
                program_launch._CountedPlant(client, program_launch.RobotCounts())
                if wrapper == "launcher"
                else ObservedClient(client, SmokeCounts("echo", "step"))
            )
            pos, vel = np.array([0.2, 0.4]), np.array([0.1, 0.3])
            region.write_all_episodic(pos, vel, pos, vel, 3, 1, 123)
            _, _, seq, reset, _, _ = observed.read_state_episodic()
            observed.write_cmd_position(pos, vel, rate_hz=60, cmd_reset_seq=reset, cmd_read_seq=seq)
            assert region.read_cmd_read_seq() == seq
            assert region.read_cmd_reset_seq() == reset
            actual_pos, actual_vel, has_vel = region.read_cmd_position()
            np.testing.assert_array_equal(actual_pos, pos)
            np.testing.assert_array_equal(actual_vel, vel)
            assert has_vel and region.read_py_cmd_seq() == 1
        finally:
            client.close()
    finally:
        region.close()


@pytest.mark.parametrize("fault", ["unpaired", "late_stale"])
def test_pairing_oracle_refuses_a_broken_boundary(fault: str) -> None:
    from dextrah.deployment.program.sim_worker import PlantCounts, ProgramSimPlant
    from dextrah.deployment.sim_shm import SimRobotSharedMemory
    from tests.program_shm_smoke import checked_pairing

    region = SimRobotSharedMemory(
        f"pairing_oracle_{uuid.uuid4().hex}", 2, robot_type=5, episodic=True
    )
    try:
        zeros = np.zeros(2)
        region.write_all_episodic(zeros, zeros, zeros, zeros, 0, 0, 0)
        plant = SimpleNamespace(counts=PlantCounts(adopted=int(fault == "late_stale")))

        def broken_boundary(plant: ProgramSimPlant) -> None:
            region.read_cmd_read_seq()  # Echo 0 cannot answer the current publish 1.
            if fault == "unpaired":
                plant.counts.adopted += 1
            else:
                plant.counts.stale += 1

        message = (
            "adopted command read at 0 at boundary 1"
            if fault == "unpaired"
            else "stale command after first pairing"
        )
        with patch.object(ProgramSimPlant, "_boundary", broken_boundary), checked_pairing():
            with pytest.raises(AssertionError, match=message):
                ProgramSimPlant._boundary(plant)
    finally:
        region.close()


@pytest.mark.gpu
@pytest.mark.parametrize("case", DEPLOY_CASES, ids=[case.id for case in DEPLOY_CASES])
def test_mock_launch_each_head(case: TaskCase, tmp_path: Path) -> None:
    head = _export(case)
    run_dir = _write_run(tmp_path, head, tree_pins=published_run_tree_pins)
    _launch_run(run_dir, tmp_path, template=KA_SIM, mock=True, episodes=2, lockstep="step")


@pytest.mark.gpu
def test_mock_launch_defaults_to_free_running_plant(ka_head: Head, tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, ka_head, tree_pins=published_run_tree_pins)
    _launch_run(run_dir, tmp_path, template=KA_SIM, mock=True, episodes=2)


def _train_smoke(root: Path, recipe: str, teacher: str | None = None) -> Path:
    root.mkdir()
    command = [
        sys.executable,
        "-m",
        "dextrah.training.launch",
        "--smoke",
        "--num_gpus",
        "1",
        "--recipe_yaml",
        str(recipe_path(recipe)),
        "--",
        f"--log_dir_root={root}",
        f"--seed={SEED}",
        "save_interval=1",
    ]
    if teacher is not None:
        command.append(f"--teacher_ckpt={teacher}")
    _run_logged(command, root / "train.log", timeout=900)
    (run_dir,) = [path for path in root.iterdir() if path.is_dir()]
    resolved = resolve_from_local_dir(str(run_dir))
    assert resolved is not None and resolved.checkpoint_metadata is not None
    return run_dir


@pytest.mark.gpu
def test_real_student_smoke_trains_and_launches(tmp_path: Path) -> None:
    teacher = _train_smoke(tmp_path / "teacher", "kuka_allegro_lift_teacher")
    teacher_artifacts = resolve_from_local_dir(str(teacher))
    assert teacher_artifacts is not None
    student = _train_smoke(
        tmp_path / "student",
        "kuka_allegro_lift_distill_stereo",
        teacher_artifacts.checkpoint,
    )
    _launch_run(student, tmp_path, template=KA_SIM, mock=False, episodes=None)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "recipe",
    [
        "rizon_sharpa_clutter_lift_foveated_ppo",
        "rizon_sharpa_clutter_lift_tactile_foveated_ppo",
        "rizon_sharpa_clutter_lift_tactile_fixed_camera_ppo",
    ],
    ids=["foveated", "foveated-and-touch", "fixed-camera-and-touch"],
)
def test_real_clutter_smoke_trains_and_launches(recipe: str, tmp_path: Path) -> None:
    """The foveated policy's own run deploys on the sim plant through the RS sim yaml: its
    checkpoint drives the plant from the instruction and the foveated image, which the robot
    process samples out of the plant's lens frame at the gaze the policy turns. A run of
    either task with touch deploys through the same yaml, and the plant streams the hand's
    TacMap maps too."""
    run = _train_smoke(tmp_path / "clutter", recipe)
    _launch_run(run, tmp_path, template=RS_SIM, mock=False, episodes=None)


# ── c8: the mock launch with its clients and ZMQ cameras ─────────────────────────────────

# one deployed case per stream layout: KA stereo, RS stereo, RS left+wrist, RS visuotactile
CLIENT_LAYOUTS = (
    KA_LIFT,
    "Dextrah-RizonSharpa-Lift-Distill-Program",
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program",
    "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program",
)
CLIENT_TICKS = 600
CAMERA_HZ = 60.0
# a fake capture group's stamps are its index modulo this, so a stamp names its group
STAMP_TAGS = 8


class _FakeCameras:
    """One capture group's publishers on the two-part camera wire, on a thread: per
    cycle at ``CAMERA_HZ`` one wall-ns stamp, ``tag`` modulo ``STAMP_TAGS``, sent to every
    member's TCP port (a pair's eyes share it, as the sim worker's cameras do) as a
    ``<iiq`` width/height/stamp header and the RGB bytes."""

    def __init__(self, members: Sequence[tuple[int, int, int]], tag: int) -> None:
        self.tag = tag
        self.sent: set[int] = set()
        self._streams = []
        for tcp_port, height, width in members:
            push = zmq.Context.instance().socket(zmq.PUSH)
            push.setsockopt(zmq.SNDHWM, 4)
            push.setsockopt(zmq.LINGER, 0)
            push.connect(f"tcp://127.0.0.1:{tcp_port}")
            payload = np.full((height, width, 3), 40 * tag, np.uint8).tobytes()
            self._streams.append((push, (width, height), payload))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._publish, daemon=True)
        self._thread.start()

    def _publish(self) -> None:
        while not self._stop.wait(1.0 / CAMERA_HZ):
            stamp = time.time_ns() // STAMP_TAGS * STAMP_TAGS + self.tag
            delivered = True
            for push, size, payload in self._streams:
                header = struct.pack("<iiq", *size, stamp)
                try:
                    push.send_multipart([header, payload], zmq.NOBLOCK)
                except zmq.Again:
                    delivered = False  # the robot is not bound yet, or behind: a drop
            if delivered:
                self.sent.add(stamp)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        for push, *_ in self._streams:
            push.close()


def _client_launch_cfg(run_dir: Path, head: Head) -> dict:
    """The mock launch's yaml with the cell, ZMQ cameras, a TacMap port and viser (a
    stereo plan only: ``VISER_CAMERAS``)."""
    ports = plant_ports(head.plan)
    cell = _cell_name(head.case)
    cfg = yaml.safe_load((REPO_ROOT / "configs/deploy/program_ka_sim.yaml").read_text())
    cfg["wandb"] = {"entity": "nvidia", "project": "local-smoke", "run": run_dir.name}
    cfg["cache_root"] = str(run_dir.parent)
    cfg["robot_shm"] = f"program_clients_{uuid.uuid4().hex}"
    cfg["device"] = "cuda:0"
    cfg["cell"] = cell
    numbers = iter(free_ports(len(ports.cameras) + 4))
    cfg["cameras"] = {_port_cameras(head.case)[port]: next(numbers) for port in ports.cameras}
    if ports.tactile is not None:
        cfg["tactile"] = {"port": next(numbers)}
    if set(ports.cameras) == set(program_launch.VISER_CAMERAS):
        cfg["viser"] = {
            "host": "127.0.0.1",
            "port": next(numbers),
            "policy_port": next(numbers),
            "collision_port": next(numbers),
            "publish_hz": 10.0,
        }
    return cfg


def _popen_logged(command: list[str], log_path: Path) -> subprocess.Popen:
    with log_path.open("w") as log:
        log.write("COMMAND " + repr(command) + "\n")
        log.flush()
        return subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=checkout_env(),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _stop(process: subprocess.Popen) -> None:
    """SIGINT the process tree, then SIGKILL it past a grace: no child outlives the test."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _markers(output: str, names: tuple[str, ...]) -> dict[str, object]:
    found: dict[str, object] = {}
    for line in output.splitlines():
        for name in names:
            if line.startswith(name + " "):
                assert name not in found, output[-8000:]
                found[name] = json.loads(line.removeprefix(name + " "))
    assert set(found) == set(names), output[-8000:]
    return found


@pytest.mark.gpu
@pytest.mark.parametrize("task", CLIENT_LAYOUTS)
def test_mock_launch_clients_and_zmq_cameras(
    task: str, tmp_path: Path, rs_posttrain_assets_dir: Path
) -> None:
    """The mock launch with the viser child (a stereo plan), the robot booted on the policy
    and every plan camera from a fake publisher on the two-part wire at its
    cell camera's yaml port: the children exit 0, an independent camera's feed holds a stamp
    its own camera sent, and both ports of a pair report the pair's one shared stamp."""
    (case,) = (case for case in DEPLOY_CASES if case.id == task)
    head = _export(case)
    run_dir = _write_run(tmp_path, head, tree_pins=published_run_tree_pins)
    cfg = _client_launch_cfg(run_dir, head)
    cfg_path = tmp_path / "deploy.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    ports = plant_ports(head.plan)
    config = [sys.executable, "-m", "dextrah.deployment.launch", "--config", str(cfg_path)]
    paired = {port for pair in ports.camera_pairs for port in pair}
    groups = [*ports.camera_pairs, *((port,) for port in ports.cameras if port not in paired)]
    launcher = _popen_logged(
        [
            *config,
            "--num_ticks",
            str(CLIENT_TICKS),
            "--seed",
            str(SEED),
            "--mock",
            "--lockstep",
            "step",
        ],
        tmp_path / "launch.log",
    )
    cameras: dict[tuple[str, ...], _FakeCameras] = {}
    try:
        # the publishers run independently of the launch; each connects to its yaml port
        records = head.plan["camera_records"]
        for tag, group in enumerate(groups):
            members = [
                (
                    cfg["cameras"][records[port]["cell_camera"]],
                    records[port]["height"],
                    records[port]["width"],
                )
                for port in group
            ]
            cameras[group] = _FakeCameras(members, tag)
        code = launcher.wait(timeout=900)
    finally:
        _stop(launcher)
        for camera in cameras.values():
            camera.close()
    output = (tmp_path / "launch.log").read_text()
    assert code == 0, output[-16000:]
    assert "[robot] boots in 'policy'" in output, output[-8000:]
    found = _markers(
        output,
        (
            "PROGRAM_LAUNCH_EXITS",
            "PROGRAM_ROBOT_COUNTS",
            "PROGRAM_ROBOT_FEEDS",
            "PROGRAM_SIM_COUNTS",
        ),
    )
    children = {"sim": 0, "robot": 0} | ({"viser": 0} if "viser" in cfg else {})
    assert found["PROGRAM_LAUNCH_EXITS"] == children, output[-8000:]
    assert found["PROGRAM_ROBOT_COUNTS"]["ticks"] == CLIENT_TICKS
    feeds_report = found["PROGRAM_ROBOT_FEEDS"]
    tacmap = () if ports.tactile is None else (PORT.TACTILE_DEFORM_RAW,)
    assert set(feeds_report) == {*ports.cameras, *tacmap}, feeds_report
    for group, camera in cameras.items():
        (stamp,) = {feeds_report[port]["last_stamp_ns"] for port in group}
        assert all(feeds_report[port]["frames"] > 0 for port in group), feeds_report
        assert stamp in camera.sent and stamp % STAMP_TAGS == camera.tag, (group, feeds_report)
    for port in tacmap:
        assert feeds_report[port]["frames"] > 0, feeds_report
    evidence = {"task": task, "counts": found}
    (tmp_path / "counts.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("PROGRAM_CLIENTS_EVIDENCE " + json.dumps(evidence), flush=True)
