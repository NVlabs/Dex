"""Rizon-Sharpa left + wrist student encoder and non-vision configuration contracts."""

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AGENTS = _REPO_ROOT / "src/dextrah/envs/rizon_sharpa/lift/agents"
_STEREO_DEX_RL_AGENT_CFG = _AGENTS / "dex_rl_dagger_cfg.yaml"
_LEFT_WRIST_DEX_RL_AGENT_CFG = _AGENTS / "dex_rl_dagger_left_wrist_cfg.yaml"


def _load_yaml(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    assert isinstance(loaded, dict)
    return loaded


def test_left_wrist_dex_rl_agent_cfg_swaps_the_encoder_block_and_nothing_else() -> None:
    """The intended diffs vs the stereo student: per-camera encoders on native sizes.

    Everything outside the encoder nodes, their warmup entries and the fusion wiring
    must stay in lockstep with dex_rl_dagger_cfg.yaml (modulo the wrist key rename).
    """
    stereo = _load_yaml(_STEREO_DEX_RL_AGENT_CFG)
    left_wrist = _load_yaml(_LEFT_WRIST_DEX_RL_AGENT_CFG)

    assert list(left_wrist["policy"]["obs_specs"])[:2] == ["img_left", "img_wrist"]
    for name, img, tokens in (
        ("left_encoder", "img_left", "left_tokens"),
        ("wrist_encoder", "img_wrist", "wrist_tokens"),
    ):
        node = left_wrist["policy"]["graph"][name]
        assert node == {
            "_include": "dexrl:blocks/encoders/image_encoder.yaml",
            "inputs": [img],
            "outputs": [tokens],
            "freeze": True,
        }
    assert left_wrist["policy"]["graph"]["stereo_fusion"]["inputs"] == [
        "left_tokens",
        "wrist_tokens",
    ]
    assert left_wrist["algo_cfg"]["warmup"] == {"left_encoder": 5000, "wrist_encoder": 5000}
    assert left_wrist["algo_cfg"]["vision_obs_keys"] == ["img_left", "img_wrist"]
    assert left_wrist["obs_groups"]["obs"][:2] == ["img_left", "img_wrist"]

    # Normalize exactly the intended diffs; the rest must equal the stereo student.
    text = _LEFT_WRIST_DEX_RL_AGENT_CFG.read_text(encoding="utf-8")
    assert "img_right" not in text
    normalized = yaml.safe_load(text.replace("img_wrist", "img_right"))
    del normalized["policy"]["graph"]["left_encoder"]
    del normalized["policy"]["graph"]["wrist_encoder"]
    normalized["policy"]["graph"]["stereo_resnet"] = stereo["policy"]["graph"]["stereo_resnet"]
    normalized["policy"]["graph"]["stereo_fusion"]["inputs"] = stereo["policy"]["graph"][
        "stereo_fusion"
    ]["inputs"]
    normalized["algo_cfg"]["warmup"] = stereo["algo_cfg"]["warmup"]
    assert normalized == stereo


def test_left_wrist_dex_rl_policy_builds_on_native_sizes() -> None:
    """The real agent cfg builds and runs with 160x120 left + 160x100 wrist inputs."""
    import numpy as np
    import torch
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import build_policy
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.env import EnvInfo

    cfg = load_dex_rl_cfg(
        config_path=str(_LEFT_WRIST_DEX_RL_AGENT_CFG),
        algorithm="dagger",
        extra_args=["algo_cfg.minibatch_size=2"],
    )
    for name in ("left_encoder", "wrist_encoder"):
        cfg["policy"]["graph"][name]["pretrained"] = False
    groups = cfg["obs_groups"]
    keys = {key for group in groups.values() for key in group}
    shapes = {
        key: {"img_left": (3, 120, 160), "img_wrist": (3, 100, 160)}.get(key, (8,)) for key in keys
    }
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="test-task", algorithm="dagger", num_envs=2, device="cpu"
    )
    run.set_env_info(
        EnvInfo(
            obs_dim=sum(int(np.prod(shapes[key])) for key in groups["obs"]),
            action_dim=5,
            critic_obs_dim=sum(int(np.prod(shapes[key])) for key in groups["states"]),
            obs_groups=groups,
            obs_space_shapes=shapes,
            episode_length_steps=600,
        )
    )
    run.resolve_env_info()
    policy = build_policy(run.policy, num_envs=2, device="cpu")
    obs = {key: torch.rand(2, *shapes[key]) for key in groups["obs"]}
    obs["action"] = torch.zeros(2, 5)
    obs["_dones"] = torch.zeros(2, dtype=torch.bool)
    out = policy.forward(obs)
    assert out["loc"].shape == (2, 5)
    assert torch.isfinite(out["loc"]).all()
    out["loc"].square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.parameters())
