"""SO(3) orientation noise: XYZW, env-frame composition and the additive default."""

import math

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.envs.program_env_cfg import ProgramEnvCfg
from dextrah.envs.rizon_sharpa.clutter_lift.program_env_cfg import (
    DextrahRizonSharpaClutterLiftProgramEnvCfg,
    DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg,
    DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg,
    DextrahRizonSharpaTactileFixedCameraClutterLiftProgramEnvCfg,
    DextrahRizonSharpaTactileFoveatedClutterLiftProgramEnvCfg,
)
from dextrah.geometry import transforms
from dextrah.program.bases import Info
from dextrah.program.contract import check_contract
from dextrah.tasks.nodes import randomization


def _sample(
    q: torch.Tensor,
    bias: torch.Tensor,
    width: torch.Tensor,
    *,
    mode: str = "so3",
    seed: int = 20261007,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    with build("noise"):
        signal = external("signal", shape=q.shape)
        bias_ref = external("bias", shape=bias.shape)
        width_ref = external("width", shape=width.shape)
        inputs = dict(signal=signal, bias=bias_ref, width=width_ref)
        if mode == "so3":
            axis = external("bias_axis", shape=(len(q), 3))
            inputs["bias_axis"] = axis
        if scale is not None:
            scale_ref = external("scale", shape=scale.shape)
            inputs["scale"] = scale_ref
        noise = randomization.NoiseNodeCfg(mode=mode).make(**inputs)
    signal.set(q)
    bias_ref.set(bias)
    width_ref.set(width)
    if mode == "so3":
        axis.set(torch.tensor([[1.0, 0.0, 0.0]]).expand(len(q), -1))
    if scale is not None:
        scale_ref.set(scale)
    torch.manual_seed(seed)
    return noise.out.clone()


def _unit_quaternions(n: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1234)
    q = torch.randn(n, 4, generator=generator)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True)


def test_so3_unit_norm_for_every_sample() -> None:
    q = _unit_quaternions(4096)
    noisy = _sample(q, torch.full((len(q), 1), 0.04), torch.full((len(q), 1), 0.1))
    torch.testing.assert_close(
        torch.linalg.vector_norm(noisy, dim=-1), torch.ones(len(q)), atol=3e-7, rtol=0
    )
    assert not torch.equal(noisy, q)


def test_so3_zero_amplitude_is_identity() -> None:
    q = _unit_quaternions(128)
    zero = torch.zeros(len(q), 1)
    assert torch.equal(_sample(q, zero, zero), q)


def test_so3_seed_reproduces_samples() -> None:
    q = _unit_quaternions(128)
    bias = torch.full((len(q), 1), 0.04)
    width = torch.full((len(q), 1), 0.1)
    first = _sample(q, bias, width, seed=19)
    assert torch.equal(first, _sample(q, bias, width, seed=19))
    assert not torch.equal(first, _sample(q, bias, width, seed=20))


@pytest.mark.parametrize(
    ("bias_angle", "jitter_angle", "expected"),
    [
        (math.pi / 2, 0.0, [0.5, -0.5, 0.5, 0.5]),
        (0.0, math.pi / 2, [0.5, 0.5, 0.5, 0.5]),
        (math.pi / 2, math.pi / 2, [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]),
    ],
)
def test_so3_named_axes_act_in_env_frame_in_bias_then_jitter_order(
    bias_angle: float,
    jitter_angle: float,
    expected: list[float],
) -> None:
    # Starting at Rz(90), Rx(90) on the left gives a negative y component;
    # a body-frame x rotation (right multiplication) gives positive y.
    q = torch.tensor([[0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]])
    got = transforms.so3_compose_xyzw(
        q,
        torch.tensor([[1.0, 0.0, 0.0]]),
        torch.tensor([bias_angle]),
        torch.tensor([[0.0, 1.0, 0.0]]),
        torch.tensor([jitter_angle]),
    )
    torch.testing.assert_close(got, torch.tensor([expected]), atol=1e-7, rtol=0)


def test_so3_scale_is_refused() -> None:
    with pytest.raises(ValueError, match="so3.*scale"):
        _sample(
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            scale=torch.ones(1, 1),
        )


def test_so3_missing_bias_axis_is_refused() -> None:
    with build("missing_axis"):
        signal = external("signal", shape=(1, 4))
        bias = external("bias", shape=(1, 1))
        width = external("width", shape=(1, 1))
        with pytest.raises(ValueError, match="so3.*bias_axis"):
            randomization.NoiseNodeCfg(mode="so3").make(signal=signal, bias=bias, width=width)


def test_so3_node_applies_episode_bias_in_env_frame() -> None:
    q = torch.tensor([[0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]])
    got = _sample(q, torch.tensor([[math.pi / 2]]), torch.zeros(1, 1))
    torch.testing.assert_close(got, torch.tensor([[0.5, -0.5, 0.5, 0.5]]), atol=1e-7, rtol=0)


@pytest.mark.parametrize("amplitude", [0.025, 0.1])
def test_so3_jitter_amplitude_is_radians(amplitude: float) -> None:
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(4096, 1)
    noisy = _sample(q, torch.zeros(len(q), 1), torch.full((len(q), 1), amplitude))
    angles = 2 * torch.atan2(torch.linalg.vector_norm(noisy[:, :3], dim=-1), noisy[:, 3])
    assert torch.all(angles <= amplitude + 1e-7)
    # Uniform signed angles give mean absolute angle a/2, not a normalized
    # four-component perturbation's orientation-dependent magnitude.
    assert abs(angles.mean().item() / amplitude - 0.5) < 0.02


def test_bias_axis_is_unit_seeded_and_held_until_its_env_resets() -> None:
    with build("held_axis", info=Info(128, "cpu")) as graph:
        axis = randomization.RandomAxisNodeCfg().make()
    torch.manual_seed(19)
    graph.reset()
    before = axis.axis.clone()
    torch.testing.assert_close(
        torch.linalg.vector_norm(before, dim=-1), torch.ones(128), atol=1.2e-7, rtol=0
    )
    assert torch.equal(axis.axis, before)
    rows = torch.tensor([2, 9, 17])
    graph.reset(rows)
    after = axis.axis.clone()
    kept = torch.ones(128, dtype=torch.bool)
    kept[rows] = False
    assert torch.equal(before[kept], after[kept])
    assert torch.all(torch.any(before[rows] != after[rows], dim=-1))
    torch.manual_seed(19)
    graph.reset()
    assert torch.equal(axis.axis, before)


def test_random_axes_cover_the_sphere() -> None:
    torch.manual_seed(1234)
    axes = randomization.uniform_unit_axes(16384, like=torch.zeros(1))
    torch.testing.assert_close(
        torch.linalg.vector_norm(axes, dim=-1), torch.ones(len(axes)), atol=1.2e-7, rtol=0
    )
    torch.testing.assert_close(axes.mean(dim=0), torch.zeros(3), atol=0.02, rtol=0)
    torch.testing.assert_close(
        axes.square().mean(dim=0), torch.full((3,), 1 / 3), atol=0.02, rtol=0
    )


@pytest.mark.parametrize("mode", [None, "SO3"])
def test_camera_free_env_invalid_noise_mode_is_refused(mode: str | None) -> None:
    from dextrah.compat.isaaclab_presets import resolve_presets
    from dextrah.envs.program_env_cfg import validate_program_cfg
    from tests.program.cases.rizon_sharpa_lift import CASE

    cfg = resolve_presets(CASE.cfg_factory())
    cfg.object_rot_noise_mode = mode
    with pytest.raises(ValueError, match="object_rot_noise_mode"):
        validate_program_cfg(cfg)


def test_existing_task_configs_keep_additive_default() -> None:
    from tests.program.conftest import CASES

    for case in CASES:
        assert case.cfg_factory().object_rot_noise_mode == "additive", case.id


def _assert_so3_is_refused(cfg_type: type[ProgramEnvCfg], stage: str) -> None:
    from dextrah.envs.program_env_cfg import assemble_runtime_cfg, validate_program_cfg

    cfg = cfg_type()
    cfg.object_rot_noise_mode = "so3"
    with pytest.raises(
        ValueError,
        match=rf"{cfg_type.__name__}\.object_rot_noise_mode='so3'.*must be 'additive'",
    ):
        if stage == "validate":
            validate_program_cfg(cfg)
        else:
            assemble_runtime_cfg(cfg)


@pytest.mark.parametrize(
    "cfg_type",
    [
        DextrahRizonSharpaClutterLiftProgramEnvCfg,
        DextrahRizonSharpaFoveatedClutterLiftProgramEnvCfg,
        DextrahRizonSharpaFixedCameraClutterLiftProgramEnvCfg,
        DextrahRizonSharpaTactileFoveatedClutterLiftProgramEnvCfg,
        DextrahRizonSharpaTactileFixedCameraClutterLiftProgramEnvCfg,
    ],
)
@pytest.mark.parametrize("stage", ["validate", "assemble"])
def test_clutter_lifts_refuse_the_unsupported_so3_selector(
    cfg_type: type[ProgramEnvCfg], stage: str
) -> None:
    """The clutter state channel perturbs every object's orientation additively and has no
    rotation-composed mode, so the selector would only rename the graph."""
    _assert_so3_is_refused(cfg_type, stage)


@pytest.mark.parametrize(
    "name",
    [
        "clutter_lift",
        "foveated_clutter_lift",
        "fixed_camera_clutter_lift",
        "tactile_foveated_clutter_lift",
        "tactile_fixed_camera_clutter_lift",
    ],
)
def test_the_contract_names_no_so3_clutter_graph(name: str) -> None:
    from dextrah.program.contract import PROGRAM_NODES

    assert name in PROGRAM_NODES
    assert f"{name}_so3" not in PROGRAM_NODES


@pytest.mark.parametrize("mode", ["additive", "so3"])
def test_rs_teacher_build_wires_orientation_mode_only(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.program.cases.rizon_sharpa_lift import CASE
    from tests.program.conftest import fake_env_for
    from tests.program.test_generic_suite import _setup_case

    cfg = CASE.cfg_factory()
    cfg.object_rot_noise_mode = mode
    env = fake_env_for(cfg)
    program = cfg.build_program(env)
    graph = program.graph
    assert graph.name == ("lift_so3" if mode == "so3" else "lift")
    check_contract(graph)
    noise_nodes = {
        name: node.cfg.mode
        for name, node in graph.nodes.items()
        if isinstance(node, randomization.NoiseNode)
    }
    assert noise_nodes == {
        "noise_q": "additive",
        "noise_qd": "additive",
        "noise_op": "additive",
        "noise_orot": mode,
    }
    axes = [
        name for name, node in graph.nodes.items() if isinstance(node, randomization.RandomAxisNode)
    ]
    assert axes == (["noise_orot_axis"] if mode == "so3" else [])
    program = _setup_case(CASE, env, program, monkeypatch)
    program.check_idempotent_refreshes()
    graph.pin(graph.ref("noise_params.object_rot_noise_bias"), torch.full((env.num_envs, 1), 0.04))
    graph.pin(graph.ref("noise_params.object_rot_noise_width"), torch.full((env.num_envs, 1), 0.1))
    observations, _ = program.get_observations()
    observed = observations["policy"]["object_state_noisy"][:, 3:7]
    assert torch.equal(observed, graph.buffer("noise_orot.out"))
    if mode == "so3":
        torch.testing.assert_close(
            torch.linalg.vector_norm(observed, dim=-1), torch.ones(env.num_envs), atol=3e-7, rtol=0
        )


# The so3 window's orientation amplitudes: the RS lift task's own ADR ranges scaled so the
# so3 error matches the additive error's mean and p95 at max ADR
# (mean 0.1028 / p95 0.2249 rad additive, 0.1030 / 0.2260 so3).
SO3_AMPLITUDE_FACTORS = {"object_rot_bias": 6.5, "object_rot_noise": 2.6}


def test_so3_window_overrides_scale_noise_without_mutating_the_task_defaults() -> None:
    from dex_rl.utils.dex_rl_cfg import apply_overrides

    from dextrah.envs.rizon_sharpa.lift.program_env_cfg import DextrahRizonSharpaLiftProgramEnvCfg
    from dextrah.training.launch import render_hydra_args

    table = dict(DextrahRizonSharpaLiftProgramEnvCfg().adr_custom_cfg_dict["object_state_noise"])
    overrides = {
        "env.object_rot_noise_mode": "so3",
        **{
            f"env.adr_custom_cfg_dict.object_state_noise.{key}": [
                factor * end for end in table[key]
            ]
            for key, factor in SO3_AMPLITUDE_FACTORS.items()
        },
    }
    cfg = DextrahRizonSharpaLiftProgramEnvCfg()
    apply_overrides(cfg, render_hydra_args(overrides), "env")
    assert cfg.object_rot_noise_mode == "so3"
    noise = cfg.adr_custom_cfg_dict["object_state_noise"]
    for key, factor in SO3_AMPLITUDE_FACTORS.items():
        assert list(noise[key]) == pytest.approx([factor * end for end in table[key]]), key
    assert DextrahRizonSharpaLiftProgramEnvCfg().adr_custom_cfg_dict["object_state_noise"] == table
