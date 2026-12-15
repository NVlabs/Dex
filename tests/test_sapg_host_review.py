import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from dex_rl.algos.sapg.ladder import build_ladder
from dex_rl.utils.env import final_keys_from_declarations


@pytest.mark.parametrize("blocks", [1, 2])
def test_production_collector_uses_explicit_clip_and_exploit_index(blocks):
    source = Path(__file__).resolve().parents[1] / "scripts/rl/train.py"
    tree = ast.parse(source.read_text())
    call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "LocalCollector"
    )

    class FakeSAPG(SimpleNamespace):
        pass

    ladder = build_ladder(num_envs=4, block_size=4 // blocks, entropy_coefficient_scale=0.002)
    algo = FakeSAPG(
        ladder=ladder,
        obs_clip=5.0,
        collection_passthrough_keys=(),
        rollout_policy=SimpleNamespace(decision_snapshot_stride=1),
        buffer=SimpleNamespace(timestep_keys=()),
        reward_normalizer=None,
        decision_seq_length=1,
        gamma=0.99,
    )
    exp = SimpleNamespace(
        clip_observations=10.0,
        clip_actions=1.0,
        pack_policy_obs=True,
        num_envs=4,
        rollout_horizon=2,
        algo_cfg={},
    )

    def training_env(*args, **kwargs):
        return kwargs

    def collector(env, **kwargs):
        return env, kwargs

    scope = dict(
        SAPG=FakeSAPG,
        algo=algo,
        exp=exp,
        env=None,
        obs_groups={},
        TrainingEnv=training_env,
        LocalCollector=collector,
        final_keys_from_declarations=final_keys_from_declarations,
    )
    env, args = eval(compile(ast.Expression(call), str(source), "eval"), scope)
    assert env["clip_obs"] == 10.0
    assert torch.equal(args["metric_env_mask"], torch.arange(4) >= (4 - 4 // blocks))
