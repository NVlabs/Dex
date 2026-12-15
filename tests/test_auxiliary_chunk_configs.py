"""Shipped auxiliary heads follow the action event's chunk dimension."""

from pathlib import Path

import pytest
import torch
from dex_rl.config import TrainingRunConfig
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.nn.blocks import MLPHeadBlock, MLPHeadConfig
from dex_rl.utils.env import EnvInfo
from neural_blocks.utils.yaml_load import load_yaml
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(
    path
    for path in (ROOT / "src/dextrah/envs").rglob("dex_rl_*.yaml")
    if load_yaml(path).get("algo_cfg", {}).get("aux_specs")
)


def _aux_heads(config: DictConfig) -> list[DictConfig]:
    """The graph blocks emitting the predictions the config's aux_specs train."""
    keys = {spec.prediction_key for spec in config.algo_cfg.aux_specs}
    return [
        block
        for block in config.policy.graph.values()
        if isinstance(block, DictConfig)
        and isinstance(block.get("outputs"), DictConfig)
        and block.outputs.get("prediction") in keys
    ]


def test_auxiliary_config_discovery_includes_ka_lift_stereo_student() -> None:
    assert ROOT / "src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_cfg.yaml" in CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: str(path.relative_to(ROOT)))
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_auxiliary_event_follows_action_head(path: Path, chunk_size: int) -> None:
    config = OmegaConf.create(load_yaml(path))
    config.policy.graph.action_head.action_chunk_size = chunk_size
    heads = _aux_heads(config)
    assert heads
    for aux_head in heads:
        shape = tuple(aux_head.output_shape)
        if chunk_size == 1:
            assert len(shape) == 1
        else:
            assert len(shape) == 2 and shape[0] == chunk_size
        assert aux_head.output_dim is None
        head = MLPHeadBlock(
            MLPHeadConfig(
                input_dim=7,
                output_shape=shape,
                hidden_dims=[],
                activation="elu",
                inputs={"emb": "emb"},
                outputs={"prediction": "pred"},
            )
        )
        assert head({"emb": torch.zeros(2, 7)})["pred"].shape == (2, *shape)


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("vision", [False, True])
def test_program_lift_student_graph_uses_declared_role_shapes(
    chunk_size: int, vision: bool
) -> None:
    from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STATE_STUDENT, KA_LIFT_STUDENT
    from dextrah.program.obs_layout import ACTION_DIM

    layout = KA_LIFT_STUDENT if vision else KA_LIFT_STATE_STUDENT
    filename = "dex_rl_dagger_cfg.yaml" if vision else "dex_rl_dagger_state_cfg.yaml"
    cfg = load_yaml(ROOT / "src/dextrah/envs/kuka_allegro/lift/agents" / filename)
    cfg["policy"]["graph"]["action_head"]["action_chunk_size"] = chunk_size
    if vision:
        # Exercise the shipped graph without fetching external initialization weights.
        cfg["policy"]["graph"]["stereo_resnet"]["pretrained"] = False
    shapes = {}
    for role in layout.roles.values():
        for part in role.parts:
            if part.kind == "vision":
                shape = (3, 128, 128)
            else:
                shape = (11 if part.width == ACTION_DIM else part.width,)
            shapes[part.name] = shape
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id="lift-test",
        algorithm=cfg["algorithm"],
        num_envs=2,
        device="cpu",
    )
    groups = {
        "obs": list(layout.layout("policy").names),
        "states": list(layout.layout("critic").names),
        "teacher": list(layout.layout("teacher").names),
    }
    run.set_env_info(
        EnvInfo(
            action_dim=11,
            obs_space_shapes=shapes,
            obs_groups=groups,
            obs_dim=sum(shapes[key][0] for key in groups["obs"] if len(shapes[key]) == 1),
            critic_obs_dim=sum(shapes[key][0] for key in groups["states"]),
        )
    ).resolve_env_info()
    policy = ComposedPolicy(run.policy, num_envs=2).eval()
    policy.configure_auxiliary_predictions(("pred_object_pos",), chunk_size)
    observations = {name: torch.zeros(2, *spec.shape) for name, spec in policy.obs_specs.items()}
    with torch.no_grad():
        result = policy.predict(observations)
    expected_action = (2, 11) if chunk_size == 1 else (2, chunk_size, 11)
    expected_aux = (2, 3) if chunk_size == 1 else (2, chunk_size, 3)
    assert result["action"].shape == expected_action
    assert result["pred_object_pos"].shape == expected_aux
