"""Kit-free checks of the dextrah host's program-cfg construction boundary."""

import ast
from dataclasses import FrozenInstanceError
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import pytest
import torch
from dex_rl.algos.registry import algorithm_requires_teacher
from dex_rl.utils.distributed import DistributedContext

from dextrah.assets.trees import TASK_TREES_KWARG
from dextrah.compat.isaaclab_presets import resolve_presets
from dextrah.deployment.checkpoint_metadata import CheckpointMetadata, sidecar_path
from dextrah.envs import finalize_env_cfg, register_task
from dextrah.envs import program_env_cfg as protocol
from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT, KA_LIFT_TEACHER
from dextrah.program.obs_layout import ObsLayout, ObsPart, RoleObs, observation_catalog
from dextrah.training import dex_rl_simulation, teacher_adr
from dextrah.training.asset_inputs import (
    TEACHER,
    consume_inputs,
    consumed_refs,
    rank_zero_agreement,
)
from dextrah.training.asset_pins import AssetPinState
from dextrah.training.stage_source import env_cfg_finalizer
from tests.conftest import stand_in_recipe_roots
from tests.program.test_program_env_cfg import MinimalProgramCfg
from tests.test_stage_source import StageProgramCfg

ROOT = Path(__file__).resolve().parents[2]
PROGRAM_TEACHER_TASKS = (
    "Dextrah-KukaAllegro-Cspace-Lift-Program",
    "Dextrah-KukaAllegro-Pose-Lift-Program",
)
PROGRAM_DISTILL_TASK = "Dextrah-KukaAllegro-Pose-Lift-Distill-Program"
PROGRAM_AGENT_CFG = ROOT / "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_ppo_cfg.yaml"
# The observation-layout probe gives every channel this width (no simulation sizes them).
PROBE_CHANNEL_WIDTH = 13


def _run_capture_and_make(namespace: dict[str, Any]) -> dict[str, Any]:
    """Execute the real host callback and gym.make call without starting Kit."""
    path = ROOT / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    start = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "consumed"
    )
    end = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "gym.make"
    )
    wrapper = ast.parse("def construct():\n    pass\n").body[0]
    wrapper.body = main.body[start : end + 1] + ast.parse("return finalized_env_cfg").body
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["construct"]()


@pytest.mark.parametrize("teacher_level", [None, 7])
def test_host_validates_and_records_before_gym_make(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, teacher_level: int | None
) -> None:
    cfg = StageProgramCfg()
    cfg.episode_length_s = 20.0
    events: list[str] = []
    validate = protocol.validate_program_cfg
    resolve = protocol.resolve_adr_start

    def validate_spy(actual: protocol.ProgramEnvCfg) -> None:
        assert actual is cfg
        events.append("validate")
        validate(actual)

    def resolve_spy(actual: protocol.ProgramEnvCfg, ckpt_start: int | None) -> int:
        if ckpt_start is not None:
            events.append("teacher_pin")
        return resolve(actual, ckpt_start)

    def make(task: str, *, cfg: protocol.ProgramEnvCfg) -> None:
        events.append("gym.make")
        assert task == "Test-Program"
        # the task's stated patience: the timing override moves nothing else
        assert cfg.min_steps_for_dr_change == 3000
        with pytest.raises(FrozenInstanceError):
            cfg.episode_length_s = 30.0

    monkeypatch.setattr(protocol, "validate_program_cfg", validate_spy)
    monkeypatch.setattr(protocol, "resolve_adr_start", resolve_spy)
    monkeypatch.setattr(teacher_adr, "teacher_adr_increments", lambda _: teacher_level)
    teacher = tmp_path / "teacher.pth"
    torch.save({"update": 1}, teacher)
    record = RoleObs(policy=ObsLayout("minimal", (ObsPart("x", 1),))).contract(
        {"policy": {"x": torch.zeros(2, 1)}}, action_dim=1, basis={}
    )
    CheckpointMetadata(obs_contract=observation_catalog(record)).save(sidecar_path(str(teacher)))
    namespace = {
        "consume_inputs": consume_inputs,
        "consumed_refs": consumed_refs,
        "rank_zero_agreement": rank_zero_agreement,
        "algorithm_requires_teacher": algorithm_requires_teacher,
        "TEACHER": TEACHER,
        "AssetPinState": AssetPinState,
        "run_assets": SimpleNamespace(pins={}, resume=None),
        "input_snapshot_dir": tmp_path / "inputs",
        "env_cfg_finalizer": env_cfg_finalizer,
        "resolve_checkpoint": lambda ref, dist_ctx: ref,
        "_env_hydra_args": [],
        "args_cli": SimpleNamespace(resume=None),
        "pbt_enabled": False,
        "env_cfg": cfg,
        "evaluation_uses_viewport": False,
        "dist_ctx": DistributedContext(device="cpu"),
        "exp": SimpleNamespace(
            task="Test-Program",
            algorithm="dagger",
            teacher_ckpt=None if teacher_level is None else str(teacher),
            init_policy_ckpt=None,
            init_components=None,
        ),
        "gym": SimpleNamespace(make=make),
    }
    record = _run_capture_and_make(namespace)
    expected = ["validate", "gym.make"]
    if teacher_level is not None:
        expected.insert(0, "teacher_pin")
        assert record["starting_adr_increments"] == teacher_level
        assert record["enable_adr_advancement"] is False
    assert events == expected
    assert record["min_steps_for_dr_change"] == 3000


def test_record_refuses_invalid_program_cfg() -> None:
    cfg = MinimalProgramCfg()
    cfg.sim_dt *= 2
    with pytest.raises(ValueError, match="sim_dt"):
        dex_rl_simulation.record_program_env_cfg(cfg)


def test_finalize_accepts_program_cfg() -> None:
    finalize_env_cfg(MinimalProgramCfg())


@pytest.mark.parametrize("cfg", [SimpleNamespace(), SimpleNamespace(build_program=lambda: None)])
def test_finalize_rejects_non_program_cfg(cfg: SimpleNamespace) -> None:
    with pytest.raises(TypeError, match="ProgramEnvCfg"):
        finalize_env_cfg(cfg)


@pytest.mark.parametrize(
    "env_block", [{"robot_cfg": {"prim_path": "/OtherRobot"}}, {"episode_length_s": 20.0}]
)
def test_program_agent_env_block_is_rejected(
    monkeypatch: pytest.MonkeyPatch, env_block: dict[str, Any]
) -> None:
    from dex_rl.utils import env as env_utils

    cfg = MinimalProgramCfg()
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    exp = SimpleNamespace(
        task="Test-Program", device="cpu", num_envs=4, seed=1, task_overrides=None, env=env_block
    )
    with pytest.raises(ValueError, match="ProgramEnvCfg") as error:
        dex_rl_simulation.resolve_env_cfg(exp, [])
    assert next(iter(env_block)) in str(error.value)


@pytest.mark.parametrize("config_path", [None, str(PROGRAM_AGENT_CFG)])
@pytest.mark.parametrize(
    ("overrides", "recorded", "expected"),
    [
        (["env.episode_length_s=20.0"], None, 20.0),
        ([], {"env": {"episode_length_s": 20.0}}, 20.0),
        (["env.episode_length_s=30.0"], {"env": {"episode_length_s": 20.0}}, 30.0),
    ],
)
def test_program_cli_env_overrides_survive_native_loading(
    monkeypatch: pytest.MonkeyPatch,
    config_path: str | None,
    overrides: list[str],
    recorded: dict | None,
    expected: float,
) -> None:
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils import env as env_utils
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    register_task(PROGRAM_TEACHER_TASKS[0])
    cfg = MinimalProgramCfg()
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    args = SimpleNamespace(task=PROGRAM_TEACHER_TASKS[0], algorithm="ppo", config_path=config_path)
    agent_cfg = load_dex_rl_cfg(
        task_id=args.task,
        config_path=args.config_path,
        extra_args=overrides,
    )
    exp = TrainingRunConfig.from_dex_rl_cfg(
        agent_cfg,
        task_id="Test-Program",
        algorithm="ppo",
        device="cpu",
        num_envs=4,
    )
    authored_keys = dex_rl_simulation.authored_env_keys(dex_rl_simulation.authored_agent_cfg(args))
    assert authored_keys == []
    exp.adopt_recorded(recorded)
    assert exp.env == {"episode_length_s": expected}
    assert dex_rl_simulation.resolve_env_cfg(exp, overrides, authored_env_keys=authored_keys) is cfg
    assert cfg.episode_length_s == expected


@pytest.mark.parametrize("overrides", [[], ["env.episode_length_s=20.0"]])
def test_authored_agent_env_block_is_rejected_even_when_cli_overwrites_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, overrides: list[str]
) -> None:
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils import env as env_utils
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

    agent_path = tmp_path / "agent.yaml"
    agent_path.write_text(PROGRAM_AGENT_CFG.read_text() + "\nenv: {episode_length_s: 10.0}\n")
    cfg = MinimalProgramCfg()
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    exp = TrainingRunConfig.from_dex_rl_cfg(
        load_dex_rl_cfg(config_path=str(agent_path), extra_args=overrides),
        task_id="Test-Program",
        algorithm="ppo",
        device="cpu",
        num_envs=4,
    )
    args = SimpleNamespace(task="Test-Program", algorithm="ppo", config_path=str(agent_path))
    authored_keys = dex_rl_simulation.authored_env_keys(dex_rl_simulation.authored_agent_cfg(args))
    assert authored_keys == ["episode_length_s"]
    with pytest.raises(ValueError, match="episode_length_s.*ProgramEnvCfg"):
        dex_rl_simulation.resolve_env_cfg(exp, overrides, authored_env_keys=authored_keys)


def _prepare_program_training(
    monkeypatch: pytest.MonkeyPatch, cli: list[str], tokens: list[str]
) -> protocol.ProgramEnvCfg:
    """The host's pre-launch preparation of a program task, the runtime stubbed out."""
    from dex_rl.utils import env as env_utils
    from dex_rl.utils.launch import build_train_parser

    cfg = MinimalProgramCfg()
    monkeypatch.setattr(env_utils, "parse_isaac_env_cfg", lambda *args, **kwargs: cfg)
    args = build_train_parser().parse_args(
        ["--task", PROGRAM_TEACHER_TASKS[0], "--algorithm", "ppo", "--num_envs", "4", *cli]
    )
    args.device = "cpu"
    args.enable_cameras = False
    runtime = SimpleNamespace(prepare=lambda *args: None, launch=lambda *args: None)
    _, actual, _, _, _ = dex_rl_simulation.prepare_training_environment(
        args,
        tokens,
        tokens,
        runtime,
        rank_offset=0,
        asset_roots=stand_in_recipe_roots(args.task, dex_rl_simulation.authored_agent_cfg(args)),
    )
    return actual


@pytest.mark.parametrize(
    ("tokens", "expected"), [([], 10.0), (["env.episode_length_s=20.0"], 20.0)]
)
def test_training_preparation_takes_the_authored_keys_from_the_agent_yaml(
    monkeypatch: pytest.MonkeyPatch, tokens: list[str], expected: float
) -> None:
    """An ``env.*`` launch token is not an ``env:`` block the agent yaml authored."""
    assert _prepare_program_training(monkeypatch, [], tokens).episode_length_s == expected


def test_training_preparation_rejects_the_agent_yaml_env_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    agent_path = tmp_path / "agent.yaml"
    agent_path.write_text(PROGRAM_AGENT_CFG.read_text() + "\nenv: {episode_length_s: 10.0}\n")
    with pytest.raises(ValueError, match="episode_length_s.*ProgramEnvCfg"):
        _prepare_program_training(monkeypatch, ["--config_path", str(agent_path)], [])


def _program_env_with_observation_layout(task: str) -> Any:
    """Use the task's real nesting and keys, with synthetic leaf widths (no simulation).

    The spaces are declared the way ``DexProgramEnv`` declares them after its dry cycle:
    the role Dict goes into ``cfg.observation_space`` and the env's own configurator
    publishes ``single_observation_space`` / ``observation_space`` / ``state_space`` —
    the attributes dex-rl reads, in the order it prefers them."""
    from dex_tensors.engine import TensorRef

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.robots.base import RobotProfile, create_action_layout

    class SpaceProbe(DexProgramEnv):
        """``DexProgramEnv`` without a simulator: ``DirectRLEnv.__init__`` never runs, so
        the attributes it would derive from the scene and the sim are spelled here."""

        num_envs = 4
        device = "cpu"
        max_episode_length = 600

        def __init__(self, cfg: Any, profile: RobotProfile) -> None:
            self._is_closed = True
            self.cfg = cfg
            self.profile = profile
            self.physics_backend = protocol.program_physics_backend(cfg)
            self.program_task = None
            self.sim = SimpleNamespace(device=self.device)
            self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    cfg = gym.spec(task).kwargs["env_cfg_entry_point"]()
    cfg.scene.num_envs = 4
    cfg.sim.device = "cpu"
    cfg.objects.use_mesh = False
    # This schema probe constructs no scene or renderer.
    cfg.renderer_cfg = None
    cfg = resolve_presets(cfg)
    profile = RobotProfile(cfg.profile_cfg)
    profile.load_urdf()
    cfg.action_space = create_action_layout(profile).total_dim
    env = SpaceProbe(cfg, profile)
    env.program = cfg.build_program(env)

    def space(payload: TensorRef | dict[str, TensorRef]) -> gym.Space:
        if isinstance(payload, dict):
            return gym.spaces.Dict([(key, space(value)) for key, value in payload.items()])
        assert isinstance(payload, TensorRef)
        return gym.spaces.Box(-float("inf"), float("inf"), shape=(PROBE_CHANNEL_WIDTH,))

    cfg.observation_space = gym.spaces.Dict(
        [(role, space(payload)) for role, payload in env.program.observation_refs().items()]
    )
    env._configure_gym_env_spaces()
    return env


@pytest.mark.parametrize("task", PROGRAM_TEACHER_TASKS)
def test_program_teacher_ppo_config_matches_task_observation_layout(task: str) -> None:
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.env import EnvInfo

    register_task(task)
    entry_point = gym.spec(task).kwargs["dex_rl_entry_point_cfg"]
    module, filename = entry_point.split(":")
    assert Path(import_module(module).__file__).with_name(filename).is_file()
    cfg = load_dex_rl_cfg(task, algorithm="ppo")
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id=task, algorithm="ppo", num_envs=48, device="cpu"
    )
    assert exp.obs_groups == {
        "obs": list(KA_LIFT_TEACHER.roles["policy"].names),
        "states": list(KA_LIFT_TEACHER.roles["critic"].names),
    }
    env = _program_env_with_observation_layout(task)
    info = EnvInfo.from_env(env, exp.obs_groups)
    exp.set_env_info(info).resolve_env_info()
    # The probe gives every channel width 13: 8 policy channels, 8 critic channels.
    assert exp.policy["graph"]["encoder"]["input_dim"] == 8 * 13
    assert exp.critic["graph"]["encoder"]["input_dim"] == 8 * 13
    assert exp.buffer["capacity_slots"] == exp.buffer["batch_slots"] == 48


def test_program_student_dagger_config_matches_task_observation_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The student yaml names KA_LIFT_STUDENT's channels, and every role reaches
    dex-rl from the task's role-nested space: the critic channels size
    ``critic_obs_shape``, the student trains no critic (pure BC), and the DAgger
    teacher is sized from its channels, never built empty. The teacher's saved run
    config is the resolved Pose lift teacher, which dex-rl reads beside the teacher
    checkpoint; each teacher role binds to the saved spec of its own name."""
    from dex_rl.algos.dagger import build_teacher_cfg
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils import checkpoint
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.env import EnvInfo

    teacher_task = "Dextrah-KukaAllegro-Pose-Lift-Program"
    register_task(teacher_task)
    teacher = TrainingRunConfig.from_dex_rl_cfg(
        load_dex_rl_cfg(teacher_task, algorithm="ppo"),
        task_id=teacher_task,
        algorithm="ppo",
        num_envs=48,
        device="cpu",
    )
    teacher_env = _program_env_with_observation_layout(teacher_task)
    teacher.set_env_info(EnvInfo.from_env(teacher_env, teacher.obs_groups)).resolve_env_info()
    saved = {"/teacher/nn/teacher.pth": {"policy": teacher.policy}}
    monkeypatch.setattr(checkpoint, "load_run_config", saved.__getitem__)

    register_task(PROGRAM_DISTILL_TASK)
    roles = KA_LIFT_STUDENT.roles
    cfg = load_dex_rl_cfg(PROGRAM_DISTILL_TASK, algorithm="dagger")
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id=PROGRAM_DISTILL_TASK,
        algorithm="dagger",
        num_envs=48,
        device="cpu",
        teacher_ckpt="/teacher/nn/teacher.pth",
    )
    assert exp.obs_groups == {
        "obs": list(roles["policy"].names),
        "states": list(roles["critic"].names),
        "teacher": list(roles["teacher"].names),
    }
    env = _program_env_with_observation_layout(PROGRAM_DISTILL_TASK)
    info = EnvInfo.from_env(env, exp.obs_groups)
    exp.set_env_info(info).resolve_env_info()
    # The probe gives every channel width 13: 8 policy channels, of which the two images
    # enter through the 64-wide stereo embedding the yaml spells; 8 critic channels;
    # 8 teacher channels.
    assert exp.algo_cfg["obs_shape"] == (8 * 13,)
    assert exp.algo_cfg["critic_obs_shape"] == (8 * 13,)
    assert exp.policy["graph"]["lstm_encoder"]["input_dim"] == 6 * 13 + 64
    assert exp.critic is None
    teacher_cfg, teacher_keys = build_teacher_cfg(exp)
    assert teacher_keys == list(roles["teacher"].names)
    assert teacher_cfg["obs_specs"] == {
        name: {"shape": [13], "dtype": "float32"} for name in teacher_keys
    }


def _role_keyed_observation(
    env: SimpleNamespace,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """One distinct tensor per channel name, published under every role that names it,
    as the program publishes a channel's one TensorRef in each role that reads it."""
    channels: dict[str, torch.Tensor] = {}
    raw: dict[str, dict[str, torch.Tensor]] = {}
    for role, payload in env.program.observation_refs().items():
        raw[role] = {}
        for name in payload:
            if name not in channels:
                channels[name] = torch.full(
                    (env.num_envs, PROBE_CHANNEL_WIDTH), float(len(channels) + 1)
                )
            raw[role][name] = channels[name]
    return raw, channels


@pytest.mark.parametrize(
    ("task", "algorithm"),
    [(task, "ppo") for task in PROGRAM_TEACHER_TASKS] + [(PROGRAM_DISTILL_TASK, "dagger")],
)
def test_program_roles_reach_dex_rl_at_runtime(task: str, algorithm: str) -> None:
    """dex-rl's env wrapper reads the task's role-keyed observation by channel name: the
    critic tensor is the states channels in the yaml's order, and every policy and
    teacher channel comes back as the tensor the env published."""
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.env import TrainingEnv

    register_task(task)
    cfg = load_dex_rl_cfg(task, algorithm=algorithm)
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id=task, algorithm=algorithm, num_envs=48, device="cpu"
    )
    env = _program_env_with_observation_layout(task)
    raw, channels = _role_keyed_observation(env)
    env.reset = lambda: (raw, {})
    wrapper = TrainingEnv(env, obs_groups=exp.obs_groups)
    obs, _ = wrapper.reset()
    expected_critic = torch.cat([channels[name] for name in exp.obs_groups["states"]], dim=-1)
    assert torch.equal(wrapper.critic_obs, expected_critic)
    for name in exp.obs_groups["obs"] + exp.obs_groups.get("teacher", []):
        assert torch.equal(obs[name], channels[name]), name


def test_nested_distill_task_registers_the_dagger_entry_point_only() -> None:
    """The student id carries its DAgger yaml and nothing for PPO; the
    state-distillation key lands with its yaml, not before."""
    from dex_rl.config import TrainingRunConfig

    register_task(PROGRAM_DISTILL_TASK)
    env = _program_env_with_observation_layout(PROGRAM_DISTILL_TASK)
    for role in ("policy", "critic", "teacher"):
        role_space = env.single_observation_space[role]
        assert isinstance(role_space, gym.spaces.Dict)
        assert role_space.spaces
    kwargs = gym.spec(PROGRAM_DISTILL_TASK).kwargs
    assert set(kwargs) == {
        "env_cfg_entry_point",
        "dex_rl_dagger_entry_point_cfg",
        TASK_TREES_KWARG,
    }
    module, filename = kwargs["dex_rl_dagger_entry_point_cfg"].split(":")
    assert (module, filename) == ("dextrah.envs.kuka_allegro.lift.agents", "dex_rl_dagger_cfg.yaml")
    assert Path(import_module(module).__file__).with_name(filename).is_file()
    # ppo reads dex_rl_entry_point_cfg only, which the student does not register.
    args = SimpleNamespace(task=PROGRAM_DISTILL_TASK, algorithm="ppo")
    with pytest.raises(SystemExit, match="No dex-rl entry point registered"):
        TrainingRunConfig.from_args(args, [])


@pytest.mark.parametrize("groups", [{"obs": ["policy"], "states": ["critic"]}, None])
def test_program_observation_groups_come_from_agent(groups: dict[str, list[str]] | None) -> None:
    cfg = MinimalProgramCfg()
    env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))
    exp = SimpleNamespace(obs_groups=groups, task="Test-Program")
    assert dex_rl_simulation.training_obs_groups(env, exp) is groups
