"""CPU tests for the dex-rl deployment policy adapter."""

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
from dex_rl.collectors import LocalCollector
from dex_rl.config import TrainingRunConfig
from dex_rl.utils.distributed import DistributedContext
from dex_rl.utils.env import EnvInfo
from dex_rl.utils.logger import with_runtime_metadata
from dex_rl.utils.policy_player import PolicyOutput, PolicyPlayer
from dex_rl.utils.policy_runtime import PolicyRuntime

from dextrah.deployment.policy_driver import DexRLPolicyDriver
from dextrah.training.asset_inputs import ConsumedInputs
from dextrah.training.dex_rl_config_snapshot import build_wandb_config_sections


class _FakePolicyPlayer:
    action_dim = 4
    last_instance = None

    def __init__(self, checkpoint_path, policy_cfg, *, device, num_envs):
        self.init_args = (checkpoint_path, policy_cfg, device, num_envs)
        self.policy = Mock()
        self.policy.env_stated_values.return_value = {}
        self.policy.obs_specs = {
            "obs": SimpleNamespace(
                shape=tuple(policy_cfg.get("expected_obs_shape", (6,))),
                dtype=policy_cfg.get("expected_obs_dtype", "float32"),
            )
        }
        self.step = 0
        self.reset_calls = []
        self.capture_validation_calls = []
        self.include_prediction = policy_cfg.get("with_prediction", True)
        self.native_prediction = policy_cfg.get("native_prediction", False)
        self.runtime = SimpleNamespace(action_chunk_size=policy_cfg.get("action_chunk_size", 1))
        _FakePolicyPlayer.last_instance = self

    def predict(self, obs):
        self.step += 1
        batch_size = obs["obs"].shape[0]
        outputs = {}
        if self.include_prediction:
            outputs["pred_object_pos"] = torch.full((batch_size, 3), float(self.step + 10))
            if self.native_prediction:
                outputs["pred_object_pos"] = outputs["pred_object_pos"].unsqueeze(1) + torch.arange(
                    self.runtime.action_chunk_size
                ).view(1, -1, 1)
        action = torch.full(
            (batch_size, self.runtime.action_chunk_size, self.action_dim),
            float(self.step),
        )
        action += torch.arange(self.runtime.action_chunk_size).view(1, -1, 1)
        if self.runtime.action_chunk_size == 1:
            action = action.squeeze(1)
            if self.include_prediction and self.native_prediction:
                outputs["pred_object_pos"] = outputs["pred_object_pos"].squeeze(1)
        return PolicyOutput(
            action=action,
            outputs=outputs,
        )

    def reset(self, dones=None, *, preserve_state_addresses=False):
        self.reset_calls.append((dones, preserve_state_addresses))
        self.step = 0

    def validate_capture_state_storage(self, obs):
        self.capture_validation_calls.append(obs)


def _driver(
    action_dim: int = 4,
    *,
    with_prediction: bool = True,
    action_chunk_size: int = 1,
    native_prediction: bool = True,
) -> DexRLPolicyDriver:
    with patch("dex_rl.utils.policy_player.PolicyPlayer", _FakePolicyPlayer):
        return DexRLPolicyDriver(
            policy_obs_template={"obs": torch.zeros(1, 6)},
            action_dim=action_dim,
            policy_cfg={
                "algorithm": "ppo",
                "with_prediction": with_prediction,
                "action_chunk_size": action_chunk_size,
                "native_prediction": native_prediction,
            },
            checkpoint_path="checkpoint.pth",
            device="cpu",
            env_stated={},
        )


def test_dex_rl_driver_keeps_fixed_action_and_prediction_buffers():
    driver = _driver()
    obs = {"obs": torch.zeros(1, 6)}

    with patch("torch.cuda.is_current_stream_capturing", return_value=False):
        first_action = driver.forward(obs)
        action_pointer = first_action.data_ptr()
        prediction_pointer = driver.pred_obj.data_ptr()
        second_action = driver.forward(obs)

    assert second_action.data_ptr() == action_pointer
    assert driver.pred_obj.data_ptr() == prediction_pointer
    assert torch.equal(second_action, torch.full((1, 4), 2.0))
    assert torch.equal(driver.pred_obj, torch.full((1, 3), 12.0))


def test_single_action_driver_copies_prediction_only_once() -> None:
    driver = _driver(with_prediction=False)
    prediction = PolicyOutput(action=torch.ones(1, 4), outputs={})
    with patch.object(driver._player, "predict", return_value=prediction):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            action = driver.forward({"obs": torch.zeros(1, 6)})
    assert sum(event.name == "aten::copy_" for event in profile.events()) == 1
    assert action.data_ptr() == driver._action_chunk.data_ptr()
    torch.testing.assert_close(action, prediction.action)


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_native_auxiliary_predictions_select_the_current_future_slot(chunk_size: int) -> None:
    driver = _driver(action_chunk_size=chunk_size, native_prediction=True)
    pointer = driver.pred_obj.data_ptr()
    for offset in range(chunk_size):
        driver.forward({"obs": torch.zeros(1, 6)}, offset)
        assert driver.pred_obj.data_ptr() == pointer
        torch.testing.assert_close(driver.pred_obj, torch.full((1, 3), float(11 + offset)))
    assert _FakePolicyPlayer.last_instance.step == 1


def test_chunked_driver_rejects_a_single_auxiliary_prediction() -> None:
    with pytest.raises(ValueError, match="pred_object_pos shape"):
        _driver(action_chunk_size=4, native_prediction=False)


@pytest.mark.parametrize("action_chunk_size", [1, 2, 4, 8, 16])
def test_dex_rl_driver_infers_once_and_selects_each_chunk_action(
    action_chunk_size: int,
) -> None:
    driver = _driver(action_chunk_size=action_chunk_size)
    obs = {"obs": torch.zeros(1, 6)}

    with patch("torch.cuda.is_current_stream_capturing", return_value=False):
        actions = [
            driver.forward(obs, chunk_step).clone() for chunk_step in range(action_chunk_size)
        ]
        next_action = driver.forward(obs, 0).clone()

    assert driver.action_chunk_size == action_chunk_size
    assert _FakePolicyPlayer.last_instance.step == 2
    assert [float(action[0, 0]) for action in actions] == [
        float(chunk_step + 1) for chunk_step in range(action_chunk_size)
    ]
    assert torch.equal(next_action, torch.full((1, 4), 2.0))


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_capture_and_replay_routes_each_chunk_position(monkeypatch, chunk_size: int) -> None:
    """Exercise capture/replay scheduling on CPU; CUDA kernels are not emulated."""
    driver = _driver(action_chunk_size=chunk_size)
    obs = {"obs": torch.zeros(1, 6)}
    captured = []
    current_graph = None
    forward = driver.forward

    class Graph:
        operation = None

        def pool(self):
            return self

        def replay(self):
            self.operation()

    @contextmanager
    def capture(graph, pool=None):
        nonlocal current_graph
        if captured:
            assert pool is captured[0]
        captured.append(graph)
        current_graph = graph
        yield
        current_graph = None

    def record_forward(observations, chunk_step=0):
        if current_graph is not None:
            current_graph.operation = lambda: forward(observations, chunk_step)
        return forward(observations, chunk_step)

    monkeypatch.setattr(driver, "forward", record_forward)
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    driver.capture(obs)
    assert len(captured) == chunk_size
    driver.reset()
    for decision in (1, 2):
        for step in range(chunk_size):
            torch.testing.assert_close(
                driver.replay(step), torch.full((1, 4), float(decision + step))
            )
    driver.reset()
    torch.testing.assert_close(driver.replay(0), torch.ones(1, 4))
    with pytest.raises(RuntimeError, match="already captured"):
        driver.capture(obs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("with_prediction", [False, True])
def test_cuda_chunk_replay_matches_eager_and_holds_between_decisions(
    monkeypatch, chunk_size: int, with_prediction: bool
) -> None:
    class TensorPlayer(_FakePolicyPlayer):
        def __init__(self, checkpoint_path, policy_cfg, *, device, num_envs):
            super().__init__(checkpoint_path, policy_cfg, device=device, num_envs=num_envs)
            self.offsets = torch.arange(chunk_size, device=device).view(1, -1, 1)

        def predict(self, obs):
            outputs = {}
            if with_prediction:
                prediction = obs["obs"][:, :3].unsqueeze(1) + self.offsets + 10
                outputs["pred_object_pos"] = prediction[:, 0] if chunk_size == 1 else prediction
            action = obs["obs"][:, :4].unsqueeze(1) + self.offsets
            return PolicyOutput(action=action[:, 0] if chunk_size == 1 else action, outputs=outputs)

    monkeypatch.setattr("dex_rl.utils.policy_player.PolicyPlayer", TensorPlayer)
    obs = {"obs": torch.zeros(1, 6, device="cuda")}
    driver = DexRLPolicyDriver(
        policy_obs_template=obs,
        action_dim=4,
        policy_cfg={"action_chunk_size": chunk_size},
        checkpoint_path="unused",
        device="cuda",
        env_stated={},
    )
    driver.capture(obs)
    driver.reset()
    for base in (2.0, 7.0):
        obs["obs"].fill_(base)
        expected = [driver.forward(obs, step).clone() for step in range(chunk_size)]
        for step in range(chunk_size):
            if step:
                obs["obs"].fill_(100.0)
            torch.testing.assert_close(driver.replay(step), expected[step])
            if with_prediction:
                torch.testing.assert_close(
                    driver.pred_obj,
                    torch.full((1, 3), base + step + 10, device="cuda"),
                )
    driver.reset()
    obs["obs"].fill_(3.0)
    torch.testing.assert_close(driver.replay(0), torch.full((1, 4), 3.0, device="cuda"))


def test_dex_rl_driver_rejects_out_of_range_chunk_step() -> None:
    driver = _driver(action_chunk_size=3)

    with pytest.raises(ValueError, match="chunk_step"):
        driver.forward({"obs": torch.zeros(1, 6)}, 3)


def test_dex_rl_driver_preserves_state_addresses_after_capture():
    driver = _driver()
    player = _FakePolicyPlayer.last_instance

    with (
        patch.object(
            torch.Tensor,
            "is_cuda",
            new_callable=PropertyMock,
            return_value=True,
        ),
        patch("torch.cuda.is_current_stream_capturing", return_value=True),
    ):
        driver.forward({"obs": torch.zeros(1, 6)})
    driver.reset(torch.tensor([0]))

    dones, preserve_addresses = player.reset_calls[-1]
    assert torch.equal(dones, torch.tensor([True]))
    assert preserve_addresses is True


def test_dex_rl_capture_validates_recurrent_state_storage_first():
    driver = _driver()
    player = _FakePolicyPlayer.last_instance
    stream = Mock()
    cuda_graph = Mock()
    obs = {"obs": torch.zeros(1, 6)}

    with (
        patch("torch.cuda.Stream", return_value=stream),
        patch("torch.cuda.current_stream", return_value=Mock()),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch("torch.cuda.CUDAGraph", return_value=cuda_graph),
        patch("torch.cuda.graph", return_value=nullcontext()),
    ):
        driver.capture(obs)

    assert player.capture_validation_calls == [obs]


@pytest.mark.parametrize(
    ("template", "policy_cfg", "message"),
    [
        ({"obs": torch.zeros(1, 3, 2)}, {"expected_obs_shape": (6,)}, "shape"),
        (
            {"obs": torch.zeros(1, 6, dtype=torch.float64)},
            {"expected_obs_dtype": "float32"},
            "dtype",
        ),
        ({"other": torch.zeros(1, 6)}, {}, "observation keys"),
    ],
)
def test_dex_rl_driver_rejects_policy_observation_schema_mismatch(
    template: dict[str, torch.Tensor],
    policy_cfg: dict[str, object],
    message: str,
) -> None:
    with (
        patch("dex_rl.utils.policy_player.PolicyPlayer", _FakePolicyPlayer),
        pytest.raises(ValueError, match=message),
    ):
        DexRLPolicyDriver(
            policy_obs_template=template,
            action_dim=4,
            policy_cfg={"algorithm": "ppo", **policy_cfg},
            checkpoint_path="checkpoint.pth",
            device="cpu",
            env_stated={},
        )


@pytest.mark.parametrize("statements", [{}, {"palette": 19}])
def test_driver_refuses_missing_or_mismatched_plan_statement_before_inference(statements):
    class StatedPlayer(_FakePolicyPlayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.policy.env_stated_values.return_value = {"palette": (23, "the choice block holds")}

        def predict(self, obs):
            raise AssertionError("inference must not run with a mismatched choice identity")

    with (
        patch("dex_rl.utils.policy_player.PolicyPlayer", StatedPlayer),
        pytest.raises(ValueError, match="palette"),
    ):
        DexRLPolicyDriver(
            {"obs": torch.zeros(1, 6)}, 4, {}, "checkpoint.pth", "cpu", env_stated=statements
        )


def test_driver_refuses_a_plan_statement_the_checkpoint_has_no_identity_for():
    class SilentPlayer(_FakePolicyPlayer):
        def predict(self, obs):
            raise AssertionError("inference must not run with an unchecked choice identity")

    with (
        patch("dex_rl.utils.policy_player.PolicyPlayer", SilentPlayer),
        pytest.raises(ValueError, match=r"\['palette'\] have no policy identity"),
    ):
        DexRLPolicyDriver(
            {"obs": torch.zeros(1, 6)}, 4, {}, "checkpoint.pth", "cpu", env_stated={"palette": 23}
        )


def test_driver_accepts_the_plan_statement_matching_the_checkpoint():
    class StatedPlayer(_FakePolicyPlayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.policy.env_stated_values.return_value = {"palette": (23, "the choice block holds")}

    with patch("dex_rl.utils.policy_player.PolicyPlayer", StatedPlayer):
        driver = DexRLPolicyDriver(
            {"obs": torch.zeros(1, 6)}, 4, {}, "checkpoint.pth", "cpu", env_stated={"palette": 23}
        )
    assert driver.forward({"obs": torch.zeros(1, 6)}).tolist() == [[1.0] * 4]


def test_dex_rl_driver_rejects_action_shape_mismatch():
    with pytest.raises(ValueError, match="action shape"):
        _driver(action_dim=5)


def test_dex_rl_driver_reports_missing_prediction_head():
    driver = _driver(with_prediction=False)

    assert driver.has_pred_obj is False
    with pytest.raises(RuntimeError, match="no object-position"):
        _ = driver.pred_obj


@pytest.mark.parametrize("algorithm", ["ppo", "sapg"])
@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("minibatch_mode", ["null", "explicit", "omitted", "invalid_epochs"])
def test_real_cpu_lstm_checkpoint_runs_through_deployment_driver(
    tmp_path: Path, algorithm: str, chunk_size: int, minibatch_mode: str
) -> None:
    obs_dim = 6
    action_dim = 4
    num_envs = 2 if algorithm == "sapg" else 1
    policy_cfg = {
        "obs_specs": {"obs": {"shape": [obs_dim], "dtype": "float32"}},
        "graph": {
            "encoder": {
                "type": "LSTMEncoderBlock",
                "inputs": {"x": "obs", "dones": "_dones"},
                "predict_inputs": {"x": "obs"},
                "outputs": {"embedding": "emb"},
                "input_dim": obs_dim,
                "lstm_units": 8,
                "lstm_layers": 1,
                "mlp_units": [],
                "activation": "elu",
                "layer_norm": True,
                "before_mlp": True,
                "concat_input": False,
                "concat_output": False,
            },
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {
                    "loc": "loc",
                    "scale": "scale",
                    "log_prob": "log_prob",
                    "entropy": "entropy",
                },
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {
                    "loc": "loc",
                    "scale": "scale",
                    "action": "action",
                    "log_prob": "log_prob",
                    "entropy": "entropy",
                },
                "input_dim": 8,
                "action_dim": action_dim,
                "action_chunk_size": chunk_size,
                "log_std_init": 0.0,
                "mean_activation": "none",
                "sigma_mode": "free",
                "log_std_bounds": [float("-inf"), float("inf")],
                "sampling_mode": "icdf",
                "squash": "none",
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "emb"},
                "outputs": {"value": "value"},
                "input_dim": 8,
            },
        },
    }
    if algorithm == "sapg":
        policy_cfg["obs_specs"]["sapg_coefficient"] = {"shape": [1], "dtype": "int64"}
        graph = policy_cfg["graph"]
        graph["coefficient"] = {
            "type": "SapgCoefficientEmbeddingBlock",
            "num_blocks": 2,
            "embedding_dim": 2,
            "inputs": {"coefficient": "sapg_coefficient"},
            "outputs": {"embedding": "coefficient_emb"},
        }
        graph["concat"] = {
            "type": "ConcatBlock",
            "concat_dim": -1,
            "inputs": ["obs", "coefficient_emb"],
            "outputs": ["conditioned_obs"],
        }
        graph["encoder"]["input_dim"] = obs_dim + 2
        graph["encoder"]["inputs"]["x"] = "conditioned_obs"
        graph["encoder"]["predict_inputs"]["x"] = "conditioned_obs"
        graph["log_std"] = {
            "type": "SapgCoefficientLogStdBlock",
            "num_blocks": 2,
            "action_dim": action_dim * chunk_size,
            "log_std_init": 0.0,
            "inputs": {"coefficient": "sapg_coefficient"},
            "outputs": {"log_std": "conditioned_log_std"},
        }
        graph["action_head"]["sigma_mode"] = "external_diagonal"
        graph["action_head"]["inputs"]["log_std"] = "conditioned_log_std"
        graph["action_head"]["predict_inputs"]["log_std"] = "conditioned_log_std"
        policy_cfg["graph"] = {
            name: graph[name]
            for name in ("coefficient", "concat", "encoder", "log_std", "action_head", "value_head")
        }
    elif algorithm != "ppo":
        raise ValueError(algorithm)
    # Exercise the host's actual factory choice: SAPG evaluation must infer the
    # exploit coefficient when observations contain only environment channels.
    source = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(source.read_text())
    main = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    start = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "wandb_config_sections"
            for target in node.targets
        )
    )
    stop = next(
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "collector" for target in node.targets
        )
    )
    cfg = {
        "policy": policy_cfg,
        "num_envs": num_envs,
        "rollout_horizon": 8,
        "obs_groups": {"obs": ["obs"], "states": ["critic_obs"]},
        "buffer": {
            "capacity_slots": num_envs,
            "batch_slots": num_envs,
            "learner_read": "zero_copy",
            "window_mode": "default",
        },
        "algo_cfg": {
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "seq_length": 8,
            "num_updates": 1,
            "minibatch_size": 16,
            "entropy_coef": 0.0,
            "amp": False,
            "planner": {"type": "dex_rl.algos.sapg.primitives.SapgMinibatchPlanner"},
            "normalization": {
                "obs": {"enabled": True, "clip": 5.0, "ignore_keys": ["sapg_coefficient"]},
                "advantage": {"enabled": True, "scope": "rollout", "cross_rank": False},
            },
            "sapg": {
                "block_size": 1,
                "expected_world_size": 1,
                "embedding_dim": 2,
                "entropy_coefficient_scale": 0.002,
                "off_policy_ratio": 1.0,
                "xrank": False,
                "coefficient_ids": [50.0, 0.0],
            },
        },
        "critic": {
            "optimizer": {"type": "torch.optim.Adam", "lr": 1e-4},
            "amp": False,
            "minibatch_size": 16,
            "planner": {"type": "dex_rl.algos.sapg.primitives.SapgMinibatchPlanner"},
            "obs_specs": {"critic_obs": {"shape": [obs_dim], "dtype": "float32"}},
            "graph": {
                "value_head": {
                    "type": "LinearValueHeadBlock",
                    "inputs": {"emb": "critic_obs"},
                    "outputs": {"value": "value"},
                    "input_dim": obs_dim,
                },
            },
        },
    }
    if algorithm == "ppo":
        del cfg["algo_cfg"]["sapg"]
        del cfg["algo_cfg"]["planner"]
        del cfg["critic"]["planner"]
        cfg["algo_cfg"]["normalization"]["obs"]["ignore_keys"] = []
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="policy-sharing", algorithm=algorithm, num_envs=num_envs, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=obs_dim,
            critic_obs_dim=obs_dim,
            action_dim=action_dim,
            obs_groups=cfg["obs_groups"],
            obs_space_shapes={"obs": (obs_dim,), "critic_obs": (obs_dim,)},
            episode_length_steps=8,
        )
    ).resolve_env_info()
    for block in (exp.algo_cfg, exp.critic):
        block["num_epochs"] = 1
        if minibatch_mode in {"null", "invalid_epochs"}:
            block["minibatch_size"] = None
            if minibatch_mode == "invalid_epochs":
                block["num_epochs"] = 3
        elif minibatch_mode == "omitted":
            del block["minibatch_size"]
        elif minibatch_mode != "explicit":
            raise ValueError(minibatch_mode)
    dist_ctx = DistributedContext(device="cpu")
    expected_snapshot = build_wandb_config_sections(
        with_runtime_metadata(
            exp.to_dict(), world_size=dist_ctx.world_size, num_envs_per_process=exp.num_envs
        ),
        {"sentinel": "finalized"},
    )
    namespace = {
        "exp": exp,
        "dist_ctx": dist_ctx,
        "consumed": ConsumedInputs(files={}, lineage={}),
        "build_wandb_config_sections": build_wandb_config_sections,
        "with_runtime_metadata": with_runtime_metadata,
        "finalized_env_cfg": {"sentinel": "finalized"},
    }
    setup = compile(ast.Module(body=main.body[start:stop], type_ignores=[]), str(source), "exec")
    if minibatch_mode == "invalid_epochs":
        with pytest.raises(ValueError, match="algo_cfg.num_epochs=3.*valid num_epochs"):
            exec(setup, namespace)
        assert exp.algo_cfg["num_epochs"] == exp.critic["num_epochs"] == 3
        assert exp.algo_cfg["minibatch_size"] is exp.critic["minibatch_size"] is None
        namespace["algo"].close()
        return
    exec(setup, namespace)
    algo = namespace["algo"]
    policy = algo.policy
    assert algo.decision_horizon == algo.buffer.T == 8 // chunk_size
    assert algo.decision_seq_length == 8 // chunk_size
    assert algo.rollout_policy.policy is policy
    if minibatch_mode == "null":
        resolved_size = num_envs * (8 // chunk_size)
        assert algo.minibatch_size == algo.critic.minibatch_size == resolved_size
        for section in ("algo_cfg", "critic"):
            expected_snapshot["agent"][section]["minibatch_size"] = resolved_size
    assert namespace["wandb_config_sections"] == expected_snapshot
    assert exp.algo_cfg["num_epochs"] == exp.critic["num_epochs"] == 1
    prediction = policy.predict({"obs": torch.zeros(num_envs, obs_dim)})
    expected_shape = (
        (num_envs, action_dim) if chunk_size == 1 else (num_envs, chunk_size, action_dim)
    )
    assert prediction["action"].shape == expected_shape
    assert torch.isfinite(prediction["action"]).all()
    if algorithm == "sapg":
        algo = namespace["algo"]
        try:
            assert algo.policy is policy
            assert algo.rollout_policy.policy is policy
            assert algo.decision_horizon == algo.buffer.T == 8 // chunk_size
            env = _PolicySharingEnv(num_envs, obs_dim)
            collector = LocalCollector(
                env,
                policy=algo.rollout_policy,
                buffer=algo.buffer,
                rollout_horizon=8,
                num_envs=num_envs,
                seq_length=algo.decision_seq_length,
                discount=algo.gamma,
            )
            next(iter(collector))
            observations, _ = env.reset()
            runtime = PolicyRuntime(
                policy,
                num_envs=num_envs,
                device="cpu",
                clip_observations=exp.clip_observations,
                clip_actions=exp.clip_actions,
            )
            runtime.reset()
            action = runtime.step(observations)
            assert action.shape == (num_envs, action_dim)
            assert torch.isfinite(action).all()
            assert "sapg_coefficient" not in observations
        finally:
            algo.close()
    else:
        algo.close()
    checkpoint = tmp_path / "policy.pth"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    run_cfg = {
        "algorithm": algorithm,
        "policy": policy_cfg,
        "algo_cfg": exp.algo_cfg,
        "clip_actions": None,
        "pack_policy_obs": True,
        "obs_groups": {"obs": ["proprio", "extra"]},
    }
    raw = {"extra": torch.full((1, 2), -20.0), "proprio": torch.full((1, 4), 20.0)}
    driver = DexRLPolicyDriver(
        policy_obs_template=raw,
        action_dim=action_dim,
        policy_cfg=run_cfg,
        checkpoint_path=str(checkpoint),
        device="cpu",
        env_stated={},
    )
    action = driver.forward(raw)
    player = PolicyPlayer(str(checkpoint), run_cfg, device="cpu", num_envs=1)
    packed = {"obs": torch.cat((raw["proprio"], raw["extra"]), dim=-1)}
    if algorithm == "sapg":
        packed["sapg_coefficient"] = torch.ones((1, 1), dtype=torch.int64)
    expected = player.predict(packed).action
    if chunk_size > 1:
        expected = expected[:, 0]
    torch.testing.assert_close(action, expected, rtol=0, atol=0)
    driver.reset(torch.tensor([0]))

    assert action.shape == (1, action_dim)
    assert driver.has_pred_obj is False


class _PolicySharingEnv:
    observation_space = None
    action_space = None

    def __init__(self, num_envs: int, obs_dim: int) -> None:
        self.num_envs = num_envs
        self.obs_dim = obs_dim

    def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return {
            "obs": torch.randn(self.num_envs, self.obs_dim),
            "critic_obs": torch.randn(self.num_envs, self.obs_dim),
        }, {}

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        observations, info = self.reset()
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        return observations, torch.ones(self.num_envs), dones, dones.clone(), info
