"""DexProgramEnv publishes its role Dict in Isaac Lab's own space convention.

``_derive_observation_space`` returns role -> channels (``policy`` / ``critic`` /
``teacher``). DirectRLEnv's configurator wraps the whole of ``cfg.observation_space``
under ``single_observation_space["policy"]`` -- right for a flat policy space, one
level too deep for a role Dict: dex-rl reads ``single_observation_space`` first and
flattens exactly one level, so it refused the lift teacher at the host boundary.
The override publishes the role Dict AS ``single_observation_space``, keeps
``observation_space`` the batched role tree DirectRLEnv already published (dex-rl
sizes every role from it by channel name), batches the critic role into
``state_space`` -- all in declared channel order -- and leaves the action spaces,
the zero action tensor and the placeholder call before warmup to DirectRLEnv.

Kit-free: the env is built without ``__init__``; the configurator reads only
``cfg``, ``num_envs`` and ``sim.device``.
"""

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium import spaces

from dextrah.envs.dex_program_env import DexProgramEnv

NUM_ENVS = 4
ACTION_DIM = 23
# Deliberately not alphabetical: gymnasium sorts a plain dict's keys and
# ``batch_space`` rebuilds a Dict from a plain dict, so order is a pin.
POLICY = OrderedDict(
    [
        ("proprio_noisy", (23,)),
        ("img_left", (3, 4, 6)),
        ("hand2object", (15,)),
    ]
)
CRITIC = OrderedDict([("proprio", (23,)), ("object_state", (13,)), ("hand_forces", (4,))])
TEACHER = OrderedDict([("proprio_noisy", (23,)), ("hand2object", (15,))])


def _box(shape: tuple[int, ...]) -> spaces.Box:
    return spaces.Box(-np.inf, np.inf, shape=shape)


def _role(channels: OrderedDict) -> spaces.Dict:
    return spaces.Dict(OrderedDict((name, _box(shape)) for name, shape in channels.items()))


def _env(observation_space) -> DexProgramEnv:
    env = DexProgramEnv.__new__(DexProgramEnv)
    env.cfg = SimpleNamespace(
        observation_space=observation_space,
        action_space=ACTION_DIM,
        state_space=0,
        num_actions=None,
        num_observations=None,
        num_states=None,
    )
    # ``DirectRLEnv.num_envs`` reads the scene.
    env.scene = SimpleNamespace(num_envs=NUM_ENVS)
    env.sim = SimpleNamespace(device="cpu")
    return env


def _roles(*names: str) -> spaces.Dict:
    table = {"policy": POLICY, "critic": CRITIC, "teacher": TEACHER}
    return spaces.Dict(OrderedDict((name, _role(table[name])) for name in names))


def test_role_dict_is_the_single_observation_space() -> None:
    env = _env(_roles("policy", "critic", "teacher"))

    env._configure_gym_env_spaces()

    assert list(env.single_observation_space.spaces) == ["policy", "critic", "teacher"]
    assert list(env.single_observation_space["policy"].spaces) == list(POLICY)
    assert list(env.single_observation_space["critic"].spaces) == list(CRITIC)
    assert list(env.single_observation_space["teacher"].spaces) == list(TEACHER)
    # Per-env leaves: the image stays CHW.
    assert env.single_observation_space["policy"]["img_left"].shape == (3, 4, 6)


def test_observation_space_batches_the_role_tree_in_declared_order() -> None:
    env = _env(_roles("policy", "critic"))

    env._configure_gym_env_spaces()

    assert list(env.observation_space.spaces) == ["policy", "critic"]
    assert list(env.observation_space["policy"].spaces) == list(POLICY)
    assert list(env.observation_space["critic"].spaces) == list(CRITIC)
    assert env.observation_space["policy"]["proprio_noisy"].shape == (NUM_ENVS, 23)
    assert env.observation_space["policy"]["img_left"].shape == (NUM_ENVS, 3, 4, 6)


def test_state_space_batches_the_critic_role_in_declared_order() -> None:
    env = _env(_roles("policy", "critic"))

    env._configure_gym_env_spaces()

    assert list(env.state_space.spaces) == list(CRITIC)
    assert env.state_space["object_state"].shape == (NUM_ENVS, 13)


def test_no_critic_role_means_no_state_space() -> None:
    env = _env(_roles("policy"))

    env._configure_gym_env_spaces()

    assert env.state_space is None
    assert list(env.single_observation_space.spaces) == ["policy"]


def test_action_spaces_and_zero_actions_stay_direct_rl_envs() -> None:
    env = _env(_roles("policy", "critic"))

    env._configure_gym_env_spaces()

    assert env.single_action_space.shape == (ACTION_DIM,)
    assert env.action_space.shape == (NUM_ENVS, ACTION_DIM)
    assert env.actions.shape == (NUM_ENVS, ACTION_DIM)
    assert env.actions.device.type == "cpu"
    assert torch.equal(env.actions, torch.zeros(NUM_ENVS, ACTION_DIM))


def test_placeholder_call_before_warmup_takes_the_native_path() -> None:
    """DirectRLEnv.__init__ configures once on the cfg placeholder (``observation_space = 0``)."""
    env = _env(0)

    env._configure_gym_env_spaces()

    assert env.single_observation_space["policy"].shape == (0,)
    assert env.observation_space.shape == (NUM_ENVS, 0)
    assert env.state_space is None
    assert env.actions.shape == (NUM_ENVS, ACTION_DIM)


def test_program_without_a_policy_role_refuses_in_words() -> None:
    import pytest

    env = _env(_roles("critic"))

    with pytest.raises(ValueError, match="no 'policy' observation role.*\\['critic'\\]"):
        env._configure_gym_env_spaces()
