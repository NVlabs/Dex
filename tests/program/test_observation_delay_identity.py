"""Drive registered sensor tasks against independently numbered simulator frames."""

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from dextrah.nodes.delay import DelaySelectNode, ObservationDelayNode
from dextrah.program.checks import check_reset_order
from dextrah.program.contract import (
    NODE,
    PROCESS,
    PROGRAM_NODES,
    camera_node,
    check_contract,
    delay_node,
    delay_ring_node,
)
from dextrah.program.deploy import NO_DEPLOY, export_deployment_plan, validate_deployment
from dextrah.robots.base import create_action_layout
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.fakes import sensor_blurred
from tests.program.test_generic_suite import _setup_case

# The clutter lifts with touch read their maps as the sensor gives them and refuse a delay
# (``test_task_clutter_lift``), so they hold no ring to number frames through.
UNDELAYED_IDS = {
    "Dextrah-RizonSharpa-TactileFoveatedClutterLift-Program",
    "Dextrah-RizonSharpa-TactileFixedCameraClutterLift-Program",
}
SENSOR_CASES = tuple(
    case
    for case in CASES
    if case.id not in UNDELAYED_IDS
    and any(
        part.name.startswith(("img_", "depth_")) or part.name == "sharpa_tactile_deform"
        for layout in case.layouts.roles.values()
        for part in layout.parts
    )
)


def _numbered_frame(template: torch.Tensor, step: int, stream: int) -> torch.Tensor:
    """Vary pixels, environments, streams and time so stale or cross-wired reads differ."""
    values = torch.arange(template.numel()).reshape(template.shape) + 37 * step + 19 * stream
    if template.dtype == torch.bool:
        return values.remainder(3) == 0
    if template.dtype == torch.uint8:
        return values.remainder(251).to(torch.uint8)
    return values.to(template.dtype) / 100.0


@pytest.mark.parametrize("case", SENSOR_CASES, ids=lambda case: case.id)
@pytest.mark.parametrize("delay", (0, 2))
def test_registered_sensor_frame_history(
    case: TaskCase, delay: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = case.cfg_factory()
    for stream in cfg.cameras.values():
        assert tuple(stream.delay_steps) == (0, 0)
        assert tuple(stream.delay_fraction) == (0.0, 0.0)
        assert tuple(stream.pair_skew_fraction) == (0.0, 0.0)
    # Only visuotactile cfg subclasses declare this optional sensor record.
    if hasattr(cfg, "tactile"):
        assert tuple(cfg.tactile.delay_steps) == (0, 0)
        assert tuple(cfg.tactile.delay_fraction) == (0.0, 0.0)
        assert tuple(cfg.tactile.finger_delay_fraction) == (0.0, 0.0)
        cfg.tactile.delay_steps = (delay, delay)
    cfg.cameras = {
        name: replace(stream, delay_steps=(delay, delay)) for name, stream in cfg.cameras.items()
    }
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    check_contract(program.graph)
    rings = {
        name: node
        for name, node in program.graph.nodes.items()
        if isinstance(node, ObservationDelayNode)
    }
    assert bool(rings) == bool(delay)
    selects = {
        name: node
        for name, node in program.graph.nodes.items()
        if isinstance(node, DelaySelectNode)
    }
    assert bool(selects) == bool(delay)
    program = _setup_case(case, env, program, monkeypatch)
    check_reset_order(program)
    program.reset()
    cut_values = case.cut_values(env.num_envs)
    frames = {
        key: value
        for key, value in cut_values.items()
        if key.split(".")[1].startswith(("img_", "depth_", "mask_"))
        or key == f"{NODE.SHARPA_TACTILE}.sharpa_tactile_deform_raw"
    }
    assert frames
    history: list[dict[str, torch.Tensor]] = []
    episode_start = [0] * env.num_envs
    actions = torch.zeros(env.num_envs, create_action_layout(env.profile).total_dim)
    for step in range(8):
        current = {
            key: _numbered_frame(value, step, index)
            for index, (key, value) in enumerate(frames.items())
        }
        history.append(current)
        if step == 0:
            for key, value in current.items():
                program.graph.pin(program.graph.ref(key), value)
        program.pre_physics_step(actions)
        for _ in range(cfg.decimation):
            program.apply_action()
        for key, value in current.items():
            program.graph.pin(program.graph.ref(key), value)
        program.get_dones()
        rewards, _ = program.get_rewards()
        reset_ids = (1, 3) if step == 3 else ()
        if reset_ids:
            program.reset(torch.tensor(reset_ids))
            for env_id in reset_ids:
                episode_start[env_id] = step
        observations, aux = program.get_observations()
        policy = observations["policy"]
        assert isinstance(policy, Mapping)
        for key in frames:
            source, attr = key.split(".")
            expected = torch.stack(
                [
                    history[
                        step if env_id in reset_ids else max(episode_start[env_id], step - delay)
                    ][key][env_id]
                    for env_id in range(env.num_envs)
                ]
            )
            if attr.startswith("img_"):
                name = attr.removeprefix("img_").removesuffix("_raw")
                stream = cfg.cameras[name]
                image = expected.permute(0, 3, 1, 2).float() / 255.0
                if stream.flip == "rotate180":
                    image = image[:, :, torch.arange(image.shape[2] - 1, -1, -1), :]
                    image = image[:, :, :, torch.arange(image.shape[3] - 1, -1, -1)]
                assert torch.equal(policy[f"img_{name}"], image), (case.id, step, attr)
            elif attr.startswith("depth_"):
                assert torch.equal(policy[attr], expected), (case.id, step, attr)
            elif attr.startswith("mask_"):
                assert torch.equal(aux[attr], expected), (case.id, step, attr)
            elif attr == "sharpa_tactile_deform_raw":
                # The preproc blurs the delayed frame: blur is per frame, so it commutes with the ring.
                blurred = sensor_blurred(expected, cfg.tactile.resolution_step)
                assert torch.equal(policy["sharpa_tactile_deform"], blurred.float() / 255.0)
            else:
                raise AssertionError(attr)
            if delay == 0:
                assert torch.equal(program.buffer(key), current[key])
            else:
                owners = [name for name, node in selects.items() if attr in node.cfg.channels]
                assert len(owners) == 1, (source, attr)
                assert torch.equal(program.buffer(f"{owners[0]}.{attr}"), expected)
        assert torch.isfinite(rewards).all()
        program.assert_cycle_complete()
    if program.deployment_plan is not NO_DEPLOY:
        regions = validate_deployment(program.graph, program.deployment_plan)
        exported = export_deployment_plan(program.graph, program, program.deployment_plan, regions)
        assert rings.keys() <= set(exported["processes"][PROCESS.SIM]["members"])
        for process in case.deploy_ids:
            assert rings.keys().isdisjoint(exported["processes"][process]["members"])


@pytest.mark.parametrize("source", (camera_node("left"), NODE.SHARPA_TACTILE))
def test_contract_accepts_declared_source_delay(source: str) -> None:
    nodes = dict.fromkeys(PROGRAM_NODES["insertion_distill_visuotactile"])
    nodes[delay_node(source)] = None
    nodes[delay_ring_node(source)] = None
    check_contract(SimpleNamespace(name="insertion_distill_visuotactile", nodes=nodes))


@pytest.mark.parametrize(
    "extra", ("unrelated", delay_node("unrelated"), delay_ring_node("unrelated"))
)
def test_contract_refuses_unrelated_extra(extra: str) -> None:
    nodes = dict.fromkeys(PROGRAM_NODES["insertion_distill_visuotactile"])
    nodes[extra] = None
    with pytest.raises(ValueError, match="unexpected"):
        check_contract(SimpleNamespace(name="insertion_distill_visuotactile", nodes=nodes))


@pytest.mark.parametrize(
    "beside", ("Tick", "articulation", camera_node("left"), NODE.SHARPA_TACTILE)
)
@pytest.mark.parametrize("half", (delay_node, delay_ring_node))
def test_contract_refuses_half_pair_and_non_sensor_delay(beside: str, half) -> None:
    nodes = dict.fromkeys(PROGRAM_NODES["insertion_distill_visuotactile"])
    nodes[half(beside)] = None
    with pytest.raises(ValueError, match="unexpected"):
        check_contract(SimpleNamespace(name="insertion_distill_visuotactile", nodes=nodes))


@pytest.mark.parametrize("beside", ("Tick", "articulation"))
def test_contract_refuses_full_pair_beside_non_sensor(beside: str) -> None:
    nodes = dict.fromkeys(PROGRAM_NODES["insertion_distill_visuotactile"])
    nodes[delay_node(beside)] = None
    nodes[delay_ring_node(beside)] = None
    with pytest.raises(ValueError, match="unexpected"):
        check_contract(SimpleNamespace(name="insertion_distill_visuotactile", nodes=nodes))


VISUOTACTILE = next(
    case
    for case in CASES
    if case.id == "Dextrah-RizonSharpa-Cspace-FMB-Distill-Visuotactile-Program"
)


@pytest.mark.parametrize(
    "record,streams,field,value",
    [
        ("cameras", ("left", "right"), "delay_steps", (1, 0)),
        ("cameras", ("left", "right"), "delay_fraction", (0.5, 0.0)),
        ("cameras", ("left", "right"), "delay_fraction", (-0.5, 0.0)),
        ("cameras", ("right",), "pair_skew_fraction", (0.5, 0.0)),
        ("tactile", (), "delay_steps", (1, 0)),
        ("tactile", (), "delay_fraction", (-0.5, 0.0)),
        ("tactile", (), "finger_delay_fraction", (0.5, 0.0)),
        ("cameras", ("left", "right"), "delay_steps", (False, False)),
        ("cameras", ("left", "right"), "delay_steps", (0, 0, 1)),
        ("cameras", ("left", "right"), "delay_fraction", (0.0, 0.0, 0.5)),
        ("cameras", ("right",), "pair_skew_fraction", (0.0, 0.0, 0.5)),
        ("tactile", (), "delay_steps", (False, False)),
        ("tactile", (), "delay_fraction", (0.0, 0.0, 0.5)),
        ("tactile", (), "finger_delay_fraction", (0.0,)),
        ("cameras", ("right",), "delay_steps", (False, False)),
        ("cameras", ("right",), "delay_steps", (0.0, 0.0)),
        ("cameras", ("right",), "delay_fraction", (False, False)),
    ],
)
def test_builder_refuses_invalid_range_whose_hi_is_zero(
    record: str, streams: tuple[str, ...], field: str, value: tuple[float, ...]
) -> None:
    """A range whose ``hi`` is zero builds no ring, but is still checked: its bounds, arity and
    element types (a pair's eyes state the shared delay alike, so the rig check passes). A
    partner's own range is checked too, where it equals its lead's by value only."""
    cfg = VISUOTACTILE.cfg_factory()
    if record == "cameras":
        cfg.cameras = {
            **cfg.cameras,
            **{name: replace(cfg.cameras[name], **{field: value}) for name in streams},
        }
        match = "delay_steps" if field == "delay_steps" else "fraction"
    else:
        setattr(cfg.tactile, field, value)
        match = "TactileCfg"
    with pytest.raises(ValueError, match=match):
        cfg.build_program(fake_env_for(cfg))
