"""CPU-only contract tests for the adept dex_rl agent configs: obs layouts across
the reposing, FMB PPO and BC stages, the stage settings, the students' graphs and
the BC → PPO checkpoint handoff.
"""

import glob
from pathlib import Path

import dex_rl  # noqa: F401 — registers the dexrl: include scheme
import yaml
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import KA_REPOSING_TEACHER
from dextrah.envs.rizon_sharpa.cspace_reposing.obs_layouts import RS_REPOSING_TEACHER

REPO_ROOT = Path(__file__).resolve().parents[1]
ENVS = REPO_ROOT / "src" / "dextrah" / "envs"

KA_REPOSING_DEX = ENVS / "kuka_allegro/cspace_reposing/agents/dex_rl_cspace_reposing_ppo_cfg.yaml"
RS_REPOSING_DEX = ENVS / "rizon_sharpa/cspace_reposing/agents/dex_rl_cspace_reposing_ppo_cfg.yaml"
KA_FMB_DEX = ENVS / "kuka_allegro/insertion/fmb/agents/dex_rl_insertion_ppo_cfg.yaml"
RS_FMB_DEX = ENVS / "rizon_sharpa/insertion/agents/dex_rl_cspace_fmb_ppo_cfg.yaml"
KA_BC_DEX = ENVS / "kuka_allegro/insertion/fmb/agents/dex_rl_cspace_fmb_dagger_bc_cfg.yaml"
RS_BC_DEX = ENVS / "rizon_sharpa/insertion/agents/dex_rl_cspace_fmb_dagger_bc_cfg.yaml"

ALL_DEX_CFGS = (KA_REPOSING_DEX, RS_REPOSING_DEX, KA_FMB_DEX, RS_FMB_DEX, KA_BC_DEX, RS_BC_DEX)


def _dex(path: Path) -> dict:
    return load_dex_rl_cfg(config_path=str(path))


def _graph_block(cfg: dict, block_type: str) -> dict:
    matches = [b for b in cfg["policy"]["graph"].values() if b.get("type") == block_type]
    assert len(matches) == 1, f"expected exactly one {block_type}"
    return matches[0]


def test_obs_specs_match_obs_groups_and_concat_order():
    for path in ALL_DEX_CFGS:
        cfg = _dex(path)
        obs_keys = cfg["obs_groups"]["obs"]
        assert list(cfg["policy"]["obs_specs"]) == obs_keys, path.name
        assert all(v == "???" for v in cfg["policy"]["obs_specs"].values()), path.name
        concat = _graph_block(cfg, "ConcatBlock")
        assert concat["inputs"] == obs_keys, path.name


def test_bc_students_observe_their_ppo_stages_obs():
    # A BC stage trains the policy its PPO stage fine-tunes: the same env obs.
    for bc_path, ppo_path in ((KA_BC_DEX, KA_FMB_DEX), (RS_BC_DEX, RS_FMB_DEX)):
        assert _dex(bc_path)["obs_groups"]["obs"] == _dex(ppo_path)["obs_groups"]["obs"], (
            bc_path.name
        )


def test_bc_teacher_groups_match_the_trained_reposing_policy():
    """The BC students imitate the trained reposing teacher networks, whose recorded input
    the trimmed reposing teacher yamls no longer train on."""
    for bc_path, trained in (
        (KA_BC_DEX, KA_REPOSING_TEACHER.roles["policy"]),
        (RS_BC_DEX, RS_REPOSING_TEACHER.roles["policy"]),
    ):
        bc_cfg = _dex(bc_path)
        assert bc_cfg["obs_groups"]["teacher"] == list(trained.names), bc_path.name
        assert bc_cfg["obs_groups"]["states"] == [], bc_path.name


# Each cfg's actor LSTM encoder: (lstm_units, mlp_units, concat_input, concat_output). These
# fix the policy's parameter shapes, so a checkpoint loads only into the layout it trained with.
ACTOR_ENCODERS = {
    KA_REPOSING_DEX: (1024, [512, 512], True, False),
    RS_REPOSING_DEX: (1024, [512, 512], True, False),
    KA_FMB_DEX: (1024, [512, 512], True, True),
    RS_FMB_DEX: (1024, [512, 512], True, False),
    KA_BC_DEX: (1024, [512, 512], True, True),
    RS_BC_DEX: (1024, [512, 512], True, False),
}


def test_actor_encoder_layouts():
    assert set(ACTOR_ENCODERS) == set(ALL_DEX_CFGS)
    for path, layout in ACTOR_ENCODERS.items():
        encoder = _graph_block(_dex(path), "LSTMEncoderBlock")
        assert (
            encoder["lstm_units"],
            encoder["mlp_units"],
            encoder["concat_input"],
            encoder["concat_output"],
        ) == layout, path.name
        assert encoder["before_mlp"] is True, path.name
        assert encoder["layer_norm"] is True, path.name


def test_reposing_teacher_hyperparameters():
    # The two robots' teachers differ only in the adaptive LR's KL threshold and the critic LR.
    for path, kl_threshold, critic_lr in (
        (KA_REPOSING_DEX, 0.01, 5.0e-5),
        (RS_REPOSING_DEX, 0.0155, 1.0e-4),
    ):
        cfg = _dex(path)
        algo = cfg["algo_cfg"]
        assert algo["gamma"] == 0.99, path.name
        assert algo["lam"] == 0.95, path.name
        assert algo["clip_eps"] == 0.2, path.name
        assert algo["entropy_coef"] == 0.001, path.name
        assert algo["max_grad_norm"] == 1.0, path.name
        assert algo["normalization"]["reward"] == {
            "enabled": True,
            "mode": "scalar",
            "scale": 0.01,
        }, path.name
        assert algo["value_coef"] == 2.0, path.name
        assert algo["num_epochs"] == 5, path.name
        assert algo["seq_length"] == 16, path.name
        assert algo["minibatch_size"] == 32768, path.name
        assert algo["optimizer"]["lr"] == 1.0e-3, path.name
        assert algo["lr_scheduler"]["type"] == "dex_rl.utils.lr_scheduler.AdaptiveLRScheduler", (
            path.name
        )
        assert algo["lr_scheduler"]["kl_threshold"] == kl_threshold, path.name
        assert algo["lr_scheduler"]["schedule_type"] == "legacy", path.name
        assert algo["bounds_loss_coef"] == 1.0e-4, path.name
        assert algo["bound_loss_type"] == "regularisation", path.name
        assert "num_updates" not in cfg, path.name
        assert algo["num_updates"] == 750000, path.name
        assert cfg["rollout_horizon"] == 32, path.name
        critic = cfg["critic"]
        assert critic["optimizer"]["lr"] == critic_lr, path.name
        assert critic["num_epochs"] == 5, path.name
        assert critic["minibatch_size"] == 32768, path.name
        (encoder,) = [
            block for block in critic["graph"].values() if block.get("type") == "LSTMEncoderBlock"
        ]
        assert encoder["lstm_units"] == 2048, path.name
        assert encoder["mlp_units"] == [1024, 512], path.name


def test_critic_lr_is_constant():
    # The critic trains at a constant LR; a lr_scheduler block here would
    # silently decay it.
    for path in (KA_REPOSING_DEX, RS_REPOSING_DEX, KA_FMB_DEX, RS_FMB_DEX):
        pc = _dex(path)["critic"]
        assert "lr_scheduler" not in pc, path.name


def test_fmb_ppo_stage_settings():
    # The FMB PPO stage values, spelled out once for both cfgs.
    for path in (KA_FMB_DEX, RS_FMB_DEX):
        cfg = _dex(path)
        algo = cfg["algo_cfg"]
        assert algo["gamma"] == 0.998, path.name
        assert algo["clip_eps"] == 0.05, path.name
        assert algo["entropy_coef"] == 0.002, path.name
        assert algo["value_coef"] == 0.0, path.name
        assert algo["minibatch_size"] == 16384, path.name
        assert algo["num_epochs"] == 4, path.name
        assert algo["seq_length"] == 16, path.name
        assert algo["bound_loss_type"] == "regularisation", path.name
        assert algo["bounds_loss_coef"] == 0.005, path.name
        assert algo["policy_update_after"] == 20, path.name
        assert cfg["rollout_horizon"] == 16, path.name
        assert algo["num_updates"] == 200000, path.name
        assert algo["optimizer"]["lr"] == 1.0e-5, path.name
        assert algo["lam"] == 0.95, path.name
        assert algo["max_grad_norm"] == 1.0, path.name
        assert algo["normalization"]["reward"]["scale"] == 0.01, path.name
        head = _graph_block(cfg, "GaussianActionHeadBlock")
        assert head["log_std_init"] == -2.0, path.name
        critic = cfg["critic"]
        assert critic["optimizer"]["lr"] == 5.0e-5, path.name
        assert critic["num_epochs"] == 4, path.name
        assert critic["minibatch_size"] == 16384, path.name
        # Both robots' critics share the before_mlp: false layout.
        critic_encoder = [
            b for b in cfg["critic"]["graph"].values() if b.get("type") == "LSTMEncoderBlock"
        ]
        assert critic_encoder[0]["before_mlp"] is False, path.name


def test_obs_normalizer_clamps_at_five():
    # Every cspace cfg clamps the normalized observation at ±5, teachers and
    # the students that imitate them alike.
    paths = sorted(
        Path(p)
        for p in glob.glob("src/dextrah/envs/**/agents/dex_rl_cspace_*_cfg.yaml", recursive=True)
    )
    assert len(paths) >= 8
    for path in paths:
        assert _dex(path)["algo_cfg"]["normalization"]["obs"]["clip"] == 5.0, path.name


def test_bc_stage_settings():
    for path in (KA_BC_DEX, RS_BC_DEX):
        cfg = _dex(path)
        algo = cfg["algo_cfg"]
        assert cfg["algorithm"] == "dagger", path.name
        assert cfg["rollout_horizon"] == 1, path.name
        assert algo["num_updates"] == 40000, path.name
        assert algo["actor_coef"] == 0.0, path.name
        assert algo["bc_weight"] == 1.0, path.name
        assert algo["bc_loss_type"] == "mse", path.name
        assert algo["rollout_action_mode"] == "mixed_mean", path.name
        assert algo["perform_surgery"] is False, path.name
        assert algo["optimizer"]["lr"] == 1.0e-4, path.name
        assert algo["minibatch_size"] is None, path.name
        assert algo["num_epochs"] == 1, path.name
        assert algo["seq_length"] == 1, path.name
        assert "critic" not in cfg, path.name
        head = _graph_block(cfg, "GaussianActionHeadBlock")
        assert head["log_std_init"] == -2.0, path.name


def test_evaluation_blocks_validate_and_record_video():
    # Every adept cfg opts into periodic deterministic evaluation with
    # viewport video; validate through dex-rl's own fail-loud parser so a
    # schema change there surfaces here, not at run startup.
    from dex_rl.config import EvaluationConfig

    for path in ALL_DEX_CFGS:
        cfg = _dex(path)
        evaluation = EvaluationConfig.from_dict(cfg["evaluation"])
        assert evaluation.enabled, path.name
        assert evaluation.video.enabled, path.name
        # 1-in-20 episodes keeps eval overhead ~5% on long teacher runs.
        assert cfg["evaluation"]["frequency_episodes"] == 20.0, path.name
        assert cfg["evaluation"]["duration_episodes"] == 1.0, path.name


RS_DISTILL_DEX = (
    ENVS / "rizon_sharpa/insertion/fmb/agents/dex_rl_cspace_fmb_distill_vision_cfg.yaml"
)
RS_DISTILL_VT_DEX = (
    ENVS / "rizon_sharpa/insertion/fmb/agents/dex_rl_cspace_fmb_distill_visuotactile_cfg.yaml"
)


def test_distill_vision_student_settings():
    # The distill student is not in ALL_DEX_CFGS (its graph splits state and
    # image keys across two concats), so it gets dedicated pins: it imitates
    # the RS FMB teacher, embeds the stereo pair in 128-D, and trains one
    # aux head.
    from dex_rl.config import EvaluationConfig

    dex_cfg = _dex(RS_DISTILL_DEX)
    assert dex_cfg["obs_groups"]["teacher"] == _dex(RS_FMB_DEX)["obs_groups"]["obs"]
    assert dex_cfg["obs_groups"]["states"] == []

    fusion = [
        b for b in dex_cfg["policy"]["graph"].values() if b.get("type") == "MultiviewFusionBlock"
    ]
    assert fusion[0]["output_dim"] == 128

    algo = dex_cfg["algo_cfg"]
    assert algo["actor_coef"] == 0.0
    assert algo["bc_weight"] == 1.0
    assert algo["optimizer"]["lr"] == 1.0e-4
    assert algo["amp"] is True
    assert algo["minibatch_size"] is None
    assert algo["num_epochs"] == 1
    assert dex_cfg["rollout_horizon"] == 1
    assert algo["num_updates"] == 150000
    assert algo["normalization"]["obs"]["ignore_keys"] == ["img_left", "img_right"]
    (aux,) = algo["aux_specs"]
    assert aux["target_key"] == "aux_peg_tight_keypoints_flat"
    assert aux["loss_coef"] == 20.0
    assert "critic" not in dex_cfg
    assert dex_cfg["policy"]["requires_cameras"] is True

    evaluation = EvaluationConfig.from_dict(dex_cfg["evaluation"])
    assert evaluation.enabled and evaluation.video.enabled


def test_critic_value_head_dim_matches_concat_output():
    # before_mlp: false + concat_input + concat_output makes the critic
    # embedding cat(lstm_out, critic_obs) — the value head must size for it.
    for path in (KA_REPOSING_DEX, RS_REPOSING_DEX, KA_FMB_DEX, RS_FMB_DEX):
        pc = _dex(path)["critic"]
        encoder = [b for b in pc["graph"].values() if b.get("type") == "LSTMEncoderBlock"][0]
        value_head = [b for b in pc["graph"].values() if b.get("type") == "LinearValueHeadBlock"][0]
        assert encoder["before_mlp"] is False, path.name
        assert encoder["concat_output"] is True, path.name
        units = encoder["lstm_units"]
        assert value_head["input_dim"] == f"${{eval:'${{critic_obs_dim}} + {units}'}}", path.name


def test_distill_visuotactile_graph_resolves_state_obs_keys():
    # The width and the wiring come from one list: after dims are resolved the
    # concat block reads exactly the declared keys and the LSTM input is their
    # width plus the two embeddings.
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.env import EnvInfo

    cfg = _dex(RS_DISTILL_VT_DEX)
    groups = cfg["obs_groups"]
    shapes = {key: (8 + len(key),) for keys in groups.values() for key in keys}
    shapes["img_left"] = shapes["img_right"] = (3, 8, 8)
    shapes["sharpa_tactile_deform"] = (5, 6, 6)
    shapes["sharpa_tactile_anchor_xyz"] = (5, 3)
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="test-task", algorithm=cfg["algorithm"], num_envs=2, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=sum(_prod(shapes[k]) for k in groups["obs"]),
            action_dim=5,
            critic_obs_dim=0,
            obs_groups=groups,
            obs_space_shapes=shapes,
            episode_length_steps=600,
        )
    )
    exp.resolve_env_info()
    graph = exp.policy["graph"]
    state_keys = cfg["state_obs_keys"]
    assert graph["concat_state"]["inputs"] == state_keys
    state_width = sum(_prod(shapes[k]) for k in state_keys)
    assert graph["lstm_encoder"]["input_dim"] == state_width + 128 + 40
    assert graph["aux_head"]["input_dim"] == 512 + state_width + 128 + 40


def _prod(shape: tuple[int, ...]) -> int:
    width = 1
    for extent in shape:
        width *= int(extent)
    return width


def _build_stage_policy(path: Path):
    """Build a stage cfg's policy exactly as training does — dims resolved from
    a synthetic EnvInfo, then the obs/value normalizers the algorithm attaches
    as policy submodules — so its state_dict keys are the checkpoint's keys."""
    from dex_rl.config import TrainingRunConfig
    from dex_rl.models.factory import attach_inference_normalizers, build_policy
    from dex_rl.utils.env import EnvInfo

    cfg = _dex(path)
    groups = cfg["obs_groups"]
    env_keys = sorted({k for keys in groups.values() for k in keys})
    # Width is a function of the key name alone, so the BC cfg (which also
    # declares the teacher group) and the PPO cfg resolve identical dims.
    shapes = {key: (8 + len(key),) for key in env_keys}
    exp = TrainingRunConfig.from_dex_rl_cfg(
        cfg, task_id="test-task", algorithm=cfg["algorithm"], num_envs=2, device="cpu"
    )
    exp.set_env_info(
        EnvInfo(
            obs_dim=sum(shapes[k][0] for k in groups["obs"]),
            action_dim=5,
            critic_obs_dim=sum(shapes[k][0] for k in groups.get("states", [])),
            obs_groups=groups,
            obs_space_shapes=shapes,
            episode_length_steps=600,
        )
    )
    exp.resolve_env_info()
    policy = build_policy(exp.policy, num_envs=2, device="cpu")
    attach_inference_normalizers(policy, exp.algo_cfg, "cpu")
    return policy, exp


def _submodule_keys(policy, module) -> set[str]:
    name = next(n for n, m in policy.named_modules() if m is module)
    return {f"{name}.{key}" for key in module.state_dict()}


def test_bc_and_ppo_stage_policies_share_state_dict_keys():
    # The PPO stage loads the BC stage's policy state via --init_policy_ckpt
    # (weights and the obs normalizer; the value normalizer stays with the PPO
    # stage's fresh value function), which would otherwise fail only after
    # Isaac boots at stage 2. Pin the pair's compatibility here instead.
    for bc_path, ppo_path in (
        (KA_BC_DEX, KA_FMB_DEX),
        (RS_BC_DEX, RS_FMB_DEX),
    ):
        bc_policy, bc_exp = _build_stage_policy(bc_path)
        ppo_policy, ppo_exp = _build_stage_policy(ppo_path)
        bc_state = bc_policy.state_dict()
        ppo_state = ppo_policy.state_dict()
        assert bc_policy.value_normalizer is None, bc_path.name
        value_keys = _submodule_keys(ppo_policy, ppo_policy.value_normalizer)
        assert set(bc_state) == set(ppo_state) - value_keys, (bc_path.name, ppo_path.name)
        for key, tensor in bc_state.items():
            assert tensor.shape == ppo_state[key].shape, (bc_path.name, key)
        loaded = ppo_policy.load_state_dict(bc_state, strict=False)
        assert set(loaded.missing_keys) == value_keys
        assert loaded.unexpected_keys == []
        bc_obs = bc_exp.algo_cfg["normalization"]["obs"]
        expected_ppo_obs = dict(bc_obs)
        if ppo_path == KA_FMB_DEX:
            # The insertion PPO config explicitly normalizes every observation key.
            expected_ppo_obs["ignore_keys"] = []
        assert ppo_exp.algo_cfg["normalization"]["obs"] == expected_ppo_obs, bc_path.name


def test_distill_visuotactile_is_the_vision_student_plus_tactile():
    # The visuo-tactile student is the vision student plus a tactile delta: two
    # more obs keys, a tactile_film_cnn branch on them, "+ 40" on the two widths
    # that see the embeddings, and the deformation map excluded from
    # normalization (the anchors are not). state_obs_keys names the flat
    # proprio keys so ${state_obs_dim} counts only them.
    dex_cfg = _dex(RS_DISTILL_VT_DEX)
    vision_cfg = _dex(RS_DISTILL_DEX)
    obs = dex_cfg["obs_groups"]["obs"]
    assert dex_cfg["obs_groups"]["teacher"] == vision_cfg["obs_groups"]["teacher"]
    assert dex_cfg["obs_groups"]["states"] == []
    assert list(dex_cfg["policy"]["obs_specs"]) == obs
    assert set(obs) - set(vision_cfg["obs_groups"]["obs"]) == {
        "sharpa_tactile_deform",
        "sharpa_tactile_anchor_xyz",
    }

    graph = dex_cfg["policy"]["graph"]
    tactile = _graph_block(dex_cfg, "TactileFilmCNNEncoderBlock")
    assert tactile["inputs"] == {
        "tactile": "sharpa_tactile_deform",
        "anchor": "sharpa_tactile_anchor_xyz",
    }
    tactile_fields = {
        "tactile_mode": "pressure_binary",
        "num_fingers": 5,
        "embed_dim": 40,
        "per_finger_embed_dim": 32,
        "anchor_dim": 3,
        "anchor_fourier_bands": 4,
        "film_hidden_dim": 128,
        "binary_threshold": 0.00392156862745098,  # one uint8 TacMap count, 1/255
        "use_film": True,
        "aggregate": "flatten",
    }
    assert {field: tactile[field] for field in tactile_fields} == tactile_fields
    assert _graph_block(dex_cfg, "MultiviewFusionBlock")["output_dim"] == 128

    state_keys = dex_cfg["state_obs_keys"]
    # One list for the width and the wiring: the block references the field.
    assert graph["concat_state"]["inputs"] == "${state_obs_keys}"
    assert set(state_keys) == set(obs) - {
        "img_left",
        "img_right",
        "sharpa_tactile_deform",
        "sharpa_tactile_anchor_xyz",
    }
    assert graph["concat_obs"]["inputs"] == ["state_obs_flat", "stereo_emb", "tactile_emb"]
    assert graph["concat_emb_obs"]["inputs"] == [
        "emb",
        "state_obs_flat",
        "stereo_emb",
        "tactile_emb",
    ]
    assert graph["lstm_encoder"]["input_dim"] == "${eval:'${state_obs_dim} + 128 + 40'}"
    assert graph["aux_head"]["input_dim"] == "${eval:'512 + ${state_obs_dim} + 128 + 40'}"

    algo = dex_cfg["algo_cfg"]
    assert algo["normalization"]["obs"]["ignore_keys"] == [
        "img_left",
        "img_right",
        "sharpa_tactile_deform",
    ]
    assert algo["vision_obs_keys"] == ["img_left", "img_right"]
    # Everything the tactile delta does not touch is the vision student's.
    for key in (
        "actor_coef",
        "bc_weight",
        "bc_loss_type",
        "optimizer",
        "amp",
        "minibatch_size",
        "num_epochs",
        "num_updates",
        "aux_specs",
        "perform_surgery",
    ):
        assert algo[key] == vision_cfg["algo_cfg"][key], key
    for key in ("rollout_horizon", "evaluation", "best_selector", "embedding"):
        assert dex_cfg[key] == vision_cfg[key], key
    assert dex_cfg["policy"]["requires_cameras"] is True
    assert "critic" not in dex_cfg


def test_dagger_student_configs_carry_no_critic():
    # Every shipped DAgger student is pure BC (actor_coef 0) and nothing reads its
    # critic: dex-rl's ``init_policy_from_checkpoint`` seeds the PPO stage from the
    # policy entry alone, so a BC checkpoint's critic never reaches a fine-tune.
    # dex-rl trains a configured critic on GAE returns regardless (five DDP epochs
    # on a 22M-parameter LSTM per update, ~60 ms of a 240 ms update on the CI
    # pods), so the block is omitted and the recipes pass no critic.* override —
    # dex-rl refuses a token whose section the YAML does not spell.
    students = sorted(
        Path(p).resolve()
        for p in glob.glob("src/dextrah/envs/**/agents/dex_rl_dagger*.yaml", recursive=True)
    )
    assert len(students) >= 5
    for path in students:
        cfg = _dex(path)
        assert cfg["algo_cfg"]["actor_coef"] == 0.0, path.name
        assert "critic" not in cfg, path.name
        assert "critic_obs_dim" not in cfg, path.name
    recipes = sorted(Path(p) for p in glob.glob("configs/train/**/*distill*.yaml", recursive=True))
    assert len(recipes) >= 5
    for path in recipes:
        with path.open(encoding="utf-8") as stream:
            recipe = yaml.safe_load(stream)
        assert recipe["algorithm"] == "dagger", path.name
        critic_keys = [k for k in recipe.get("hydra_args", {}) if k.startswith("critic.")]
        assert critic_keys == [], (path.name, critic_keys)
