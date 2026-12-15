"""Check the launcher's buffer wiring without booting Isaac Sim."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import torch
from dex_rl.algos.dagger import DAgger  # noqa: F401
from dex_rl.algos.off_policy import OffPolicy

# Importing PPO/DAgger/OffPolicy registers the algorithms get_algorithm_class looks up.
from dex_rl.algos.ppo import PPO  # noqa: F401
from dex_rl.algos.registry import assemble_buffer, get_algorithm_class
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.models.factory import build_policy
from dex_rl.utils.dex_rl_cfg import apply_dex_rl_overrides
from dex_rl.utils.env import EnvInfo, TrainingEnv, final_keys_from_declarations
from neural_blocks.utils.yaml_load import load_yaml
from omegaconf import OmegaConf

from tests.test_dex_rl_configs_load import DEX_RL_CONFIGS, REPO_ROOT


@pytest.mark.parametrize("algorithm", ["ppo", "dagger"])
@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("decision_horizon", [2, 8])
def test_train_script_builds_the_configured_buffer(
    algorithm: str, configured: bool, decision_horizon: int
) -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    # Execute the actual imports and factory call, isolated from AppLauncher.
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module in {"dex_rl.buffers", "dex_rl.algos.registry"}
    ]
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "buffer" for target in node.targets)
    )
    exp = SimpleNamespace(
        algorithm=algorithm,
        rollout_horizon=8,
        num_envs=2,
        algo_cfg={},
        buffer={
            "capacity_slots": 4,
            "batch_slots": 2,
            "learner_read": "zero_copy",
            "window_mode": "default",
        }
        if configured
        else {},
    )
    namespace = {
        "exp": exp,
        "dist_ctx": SimpleNamespace(device="cpu"),
        "algo": SimpleNamespace(decision_horizon=decision_horizon),
    }
    module = ast.Module(body=[*imports, assignment], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    buffer = namespace["buffer"]
    assert isinstance(buffer, SlotBuffer)
    assert buffer.T == decision_horizon and buffer.N == 2
    assert buffer.n_slots == (4 if configured else 2)
    assert buffer.learner_read == "zero_copy"
    assert buffer.batch_slots == 2 and buffer.window_mode == "default"


@pytest.mark.parametrize("sapg", [False, True])
@pytest.mark.parametrize(
    "hook",
    [
        "clip_obs",
        "metric_env_mask",
        "passthrough_keys",
        "pack_policy_obs",
        "final_keys",
        "seq_length",
        "snapshot_stride",
        "discount",
    ],
)
def test_production_collector_uses_algorithm_hooks(sapg: bool, hook: str) -> None:
    path = REPO_ROOT / "scripts/rl/train.py"
    tree = ast.parse(path.read_text())
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "LocalCollector"
    )
    training_env = create_autospec(TrainingEnv)
    collector = create_autospec(LocalCollector)
    mask = torch.tensor([True, False]) if sapg else None
    algo = SimpleNamespace(
        ladder=SimpleNamespace(local_block_ids=torch.tensor([1, 0]), num_global_blocks=2),
        obs_clip=5.0,
        collection_passthrough_keys=["extra_curiosity"],
        rollout_policy=SimpleNamespace(decision_snapshot_stride=1),
        policy=SimpleNamespace(conditioning_keys=("sapg_coefficient",) if sapg else ()),
        buffer=SimpleNamespace(timestep_keys=("obs", "final_obs", "reward")),
        reward_normalizer=None,
        decision_seq_length=4,
        gamma=0.99,
    )
    namespace = {
        "SAPG": SimpleNamespace if sapg else type(None),
        "TrainingEnv": training_env,
        "LocalCollector": collector,
        "final_keys_from_declarations": final_keys_from_declarations,
        "algo": algo,
        "env": object(),
        "obs_groups": {},
        "exp": SimpleNamespace(
            clip_observations=10.0 if sapg else 5.0,
            pack_policy_obs=sapg,
            clip_actions=1.0,
            rollout_horizon=16,
            num_envs=2,
            algo_cfg={"seq_length": 16},
        ),
    }
    eval(compile(ast.Expression(call), str(path), "eval"), namespace)
    if hook == "clip_obs":
        assert training_env.call_args.kwargs[hook] == namespace["exp"].clip_observations
    elif hook == "metric_env_mask":
        assert (
            torch.equal(collector.call_args.kwargs[hook], mask)
            if sapg
            else collector.call_args.kwargs[hook] is None
        )
    elif hook == "passthrough_keys":
        assert training_env.call_args.kwargs[hook] is algo.collection_passthrough_keys
    elif hook == "pack_policy_obs":
        assert training_env.call_args.kwargs[hook] is sapg
    elif hook == "final_keys":
        assert training_env.call_args.kwargs[hook] == ["obs"]
    elif hook == "seq_length":
        assert collector.call_args.kwargs[hook] == algo.decision_seq_length
    elif hook == "snapshot_stride":
        assert collector.call_args.kwargs[hook] == algo.rollout_policy.decision_snapshot_stride
    elif hook == "discount":
        assert collector.call_args.kwargs[hook] == algo.gamma
    else:
        raise AssertionError(hook)


def _resolved_run_config(cfg: dict, num_envs: int) -> TrainingRunConfig:
    # Config resolution needs environment metadata, but neither a simulator nor
    # model allocation. Give every declared observation a small synthetic shape.
    groups = cfg["obs_groups"]
    keys = set(cfg["policy"].get("obs_specs", {}))
    keys.update(key for group in groups.values() for key in group)
    info = EnvInfo(
        obs_dim=3 * len(groups["obs"]),
        action_dim=2,
        critic_obs_dim=3 * len(groups.get("states", [])),
        obs_groups=groups,
        obs_space_shapes={
            key: (1, 1, 3) if key.startswith(("img_", "depth_")) else (3,) for key in keys
        },
        episode_length_steps=1000,
    )
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="buffer-config-test",
        algorithm=cfg["algorithm"],
        num_envs=num_envs,
        device="cpu",
    )
    if "graph" in exp.policy:
        exp.set_env_info(info).resolve_env_info()
    else:
        # Policy schemas without observation specs are outside this buffer test. Resolve only
        # their declared buffer settings against the runtime environment count.
        runtime = OmegaConf.create({"num_envs": exp.num_envs, "buffer": exp.buffer})
        exp.buffer = OmegaConf.to_container(runtime.buffer, resolve=True)
    return exp


# An off-policy agent yaml carries a replay ring (a fixed capacity, no per-round batch), pinned by
# the off-policy test below; the per-round sizing is every other algorithm's.
ON_POLICY_CONFIGS = [
    p
    for p in DEX_RL_CONFIGS
    if not issubclass(get_algorithm_class(load_yaml(REPO_ROOT / p)["algorithm"]), OffPolicy)
]
OFF_POLICY_CONFIGS = sorted(set(DEX_RL_CONFIGS) - set(ON_POLICY_CONFIGS))


def test_the_off_policy_agent_yamls_are_discovered() -> None:
    names = {p.name for p in OFF_POLICY_CONFIGS}
    assert {
        "dex_rl_sac_cfg.yaml",
        "dex_rl_sac_rnd_cfg.yaml",
        "dex_rl_td3_cfg.yaml",
        "dex_rl_td3_rnd_cfg.yaml",
    } <= names


@pytest.mark.parametrize("relative_path", OFF_POLICY_CONFIGS, ids=str)
def test_off_policy_agent_yaml_builds_its_ring_and_algorithm(relative_path: Path) -> None:
    """The ring a SAC / TD3 yaml ships is sized for 4096 envs and states its intake; the yaml
    resolves, assembles its buffer and constructs the algorithm on CPU."""
    cfg = load_yaml(REPO_ROOT / relative_path)
    assert set(cfg["buffer"]) == {"capacity_slots", "learner_read", "window_mode"}
    assert cfg["buffer"]["capacity_slots"] % 4096 == 0
    assert cfg["algo_cfg"]["replay"]["min_complete_slots"] % 4096 == 0
    num_envs = 4
    exp = _resolved_run_config(cfg, num_envs)
    # Construction, not training: a production ring is ~3M transitions, and the recorded,
    # compiled step the yaml ships needs a CUDA device.
    exp.buffer["capacity_slots"] = 64 * num_envs
    exp.algo_cfg["replay"]["min_complete_slots"] = num_envs
    exp.algo_cfg["cuda_graph"] = False
    exp.algo_cfg["compile_mode"] = None
    buffer = assemble_buffer(exp.algorithm, exp=exp, device="cpu")
    try:
        assert buffer.T == exp.rollout_horizon and buffer.n_slots == 64 * num_envs
        assert buffer.window_mode == cfg["buffer"]["window_mode"]
        policy = build_policy(exp.policy, num_envs=num_envs, device="cpu")
        algo = OffPolicy(policy, buffer, exp.algo_cfg, q_critic_cfg=exp.q_critic)
        assert algo.policy_loss == cfg["algorithm"]
    finally:
        buffer.close()


@pytest.mark.parametrize("relative_path", ON_POLICY_CONFIGS, ids=str)
@pytest.mark.parametrize("num_envs", [2, 4])
def test_agent_yaml_exposes_runtime_buffer_settings(relative_path: Path, num_envs: int) -> None:
    cfg = load_yaml(REPO_ROOT / relative_path)
    assert cfg["buffer"] == {
        "capacity_slots": "${num_envs}",
        "batch_slots": "${num_envs}",
        "learner_read": "zero_copy",
        "window_mode": "default",
    }
    original_algo = copy.deepcopy(cfg["algo_cfg"])
    original_critic = copy.deepcopy(cfg.get("critic"))
    overridden = copy.deepcopy(cfg)
    # A multi-round capacity keeps the one-round batch: default_train_loop runs
    # one update per collected round, so a larger batch never fills locally.
    apply_dex_rl_overrides(
        overridden,
        [f"buffer.capacity_slots={4 * num_envs}", "buffer.window_mode=default"],
    )
    assert overridden["algo_cfg"] == original_algo
    assert overridden.get("critic") == original_critic

    for source, capacity in ((cfg, num_envs), (overridden, 4 * num_envs)):
        exp = _resolved_run_config(source, num_envs)
        assert exp.buffer["capacity_slots"] == capacity
        assert exp.buffer["batch_slots"] == num_envs
        buffer = assemble_buffer(exp.algorithm, exp=exp, device="cpu")
        try:
            assert buffer.T == exp.rollout_horizon
            assert buffer.N == num_envs and buffer.n_slots == capacity
            assert buffer.batch_slots == num_envs
            assert buffer.learner_read == "zero_copy" and buffer.window_mode == "default"
        finally:
            buffer.close()


def test_local_assembly_refuses_a_batch_of_several_rounds() -> None:
    num_envs = 2
    cfg = load_yaml(REPO_ROOT / DEX_RL_CONFIGS[0])
    apply_dex_rl_overrides(
        cfg, [f"buffer.capacity_slots={4 * num_envs}", f"buffer.batch_slots={2 * num_envs}"]
    )
    exp = _resolved_run_config(cfg, num_envs)
    with pytest.raises(
        ValueError,
        match=f"batch_slots={2 * num_envs} exceeds num_envs={num_envs}.*default_train_loop",
    ):
        assemble_buffer(exp.algorithm, exp=exp, device="cpu")
