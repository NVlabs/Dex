"""KA FMB distillation binds the post-training teacher and the stereo robot policy."""

from pathlib import Path

import gymnasium as gym
import pytest
import torch
from dex_rl.config import TrainingRunConfig
from dex_rl.models.policies.composed import ComposedPolicy
from dex_rl.utils.env import EnvInfo
from dex_tensors.engine import DeployBuild, InertNode, Program
from neural_blocks.utils.yaml_load import load_yaml

from dextrah.envs.kuka_allegro.common import KA_STEREO_CAMERAS
from dextrah.envs.kuka_allegro.insertion.fmb.obs_layouts import (
    KA_FMB_TEACHER,
    KA_FMB_VISION_STUDENT,
)
from dextrah.program.contract import PlanHandle
from dextrah.program.deploy import validate_deployment
from dextrah.robots.base import create_action_layout
from tests.program.cases import kuka_allegro_fmb_distill_vision
from tests.program.conftest import fake_env_for
from tests.program.cpu_boundary import apply_cpu_boundary

ROOT = Path(__file__).resolve().parents[2]
AGENT = (
    ROOT
    / "src/dextrah/envs/kuka_allegro/insertion/fmb/agents/dex_rl_cspace_fmb_distill_vision_cfg.yaml"
)
TEACHER_ID = "Dextrah-KukaAllegro-Cspace-FMB-Program"


def test_student_keeps_the_posttraining_teacher_scene() -> None:
    teacher = gym.spec(TEACHER_ID).kwargs["env_cfg_entry_point"]()
    student = kuka_allegro_fmb_distill_vision.CFG()
    assert student.program_inputs()["spec"] is teacher.program_inputs()["spec"]
    assert KA_FMB_VISION_STUDENT.roles["teacher"] is KA_FMB_TEACHER.roles["policy"]
    for field in (
        "profile_cfg",
        "robot_cfg",
        "table",
        "goal_path",
        "scene_spawn",
        "joint_reset",
        "physics_adr_ranges",
        "adr_custom_cfg_dict",
        "static_params_dict",
    ):
        assert getattr(student, field) == getattr(teacher, field), field
    assert student.enable_adr_advancement is False
    assert student.sim.render_interval == student.decimation
    assert student.cameras == KA_STEREO_CAMERAS


def test_agent_binds_the_full_teacher_and_only_robot_policy_channels() -> None:
    cfg = load_yaml(AGENT)
    layouts = KA_FMB_VISION_STUDENT.roles
    assert cfg["obs_groups"]["teacher"] == list(layouts["teacher"].names)
    assert cfg["obs_groups"]["obs"] == list(layouts["policy"].names)
    assert cfg["obs_groups"]["states"] == []
    assert list(cfg["policy"]["obs_specs"]) == cfg["obs_groups"]["obs"]
    assert cfg["policy"]["graph"]["concat_state"]["inputs"] == [
        "joint_pos_noisy",
        "arm_0_fk_pos_noisy",
        "fabric_q",
    ]
    assert cfg["algo_cfg"]["normalization"]["obs"]["ignore_keys"] == ["img_left", "img_right"]
    assert all(
        cfg["embedding"]["augmentation"][part]["enabled"]
        for part in ("color", "motion_blur", "background")
    )


@pytest.fixture
def ready_program(monkeypatch: pytest.MonkeyPatch) -> Program:
    cfg = kuka_allegro_fmb_distill_vision.CFG()
    env = fake_env_for(cfg, 2)
    program = cfg.build_program(env)
    apply_cpu_boundary(program, monkeypatch)
    values = kuka_allegro_fmb_distill_vision.cut_values(env.num_envs)
    for name, value in values.items():
        program.graph.pin(program.graph.ref(name), value)
    program.setup(
        warmup_args={
            "pre_physics_step": (torch.zeros(2, create_action_layout(env.profile).total_dim),)
        },
        warmup_repeats={"apply_action": cfg.decimation},
    )
    return program


def test_shipped_policy_runs_on_the_built_program_observations(ready_program: Program) -> None:
    observations, aux = ready_program.get_observations()
    cfg = load_yaml(AGENT)
    # Keep this CPU build offline; the shipped architecture and wiring are unchanged.
    cfg["policy"]["graph"]["stereo_resnet"]["pretrained"] = False
    shapes = {
        name: tuple(value.shape[1:])
        for role in observations.values()
        for name, value in role.items()
    }
    groups = cfg["obs_groups"]
    run = TrainingRunConfig.from_dex_rl_cfg(
        cfg,
        task_id=kuka_allegro_fmb_distill_vision.ID,
        algorithm="dagger",
        num_envs=2,
        device="cpu",
    )
    run.set_env_info(
        EnvInfo(
            action_dim=23,
            obs_space_shapes=shapes,
            obs_groups=groups,
            obs_dim=61,
            critic_obs_dim=0,
            episode_length_steps=fake_env_for(
                kuka_allegro_fmb_distill_vision.CFG(), 2
            ).max_episode_length,
        )
    ).resolve_env_info()
    policy = ComposedPolicy(run.policy, num_envs=2).eval()
    policy.configure_auxiliary_predictions(("pred_peg_tight_keypoints_flat",), 1)
    with torch.no_grad():
        result = policy.predict(observations["policy"])
    assert result["action"].shape == (2, 23)
    assert (
        result["pred_peg_tight_keypoints_flat"].shape
        == aux["peg_tight_keypoints_flat"].shape
        == (2, 24)
    )
    assert torch.isfinite(result["action"]).all()
    assert torch.cat(list(observations["teacher"].values()), dim=-1).shape == (2, 308)
    for side in ("left", "right"):
        assert aux[f"mask_{side}"].shape[2:] == observations["policy"][f"img_{side}"].shape[2:]


def test_robot_plan_serves_every_student_channel(ready_program: Program) -> None:
    handle = PlanHandle.find(ready_program)
    assert handle is not None
    policy, fabric = handle.robot_processes()
    assert (policy.name, fabric.name) == ("policy", "fabric")
    assert (
        validate_deployment(ready_program.graph, ready_program.deployment_plan)
        == ready_program.deployment_regions
    )
    key = ready_program.graph.ref_key
    served = {name: key(ref) for name, ref in policy.outputs.items()}
    served["joint_pos_noisy"] = key(policy.inputs["q"])
    assert policy.observed == ("fabric_q",)
    served["fabric_q"] = key(policy.inputs["fabric_q"])
    channels = ready_program.observation_refs()["policy"]
    assert {name: key(ref) for name, ref in channels.items()} == {
        name: served[name] for name in channels
    }
    assert {"img_left_raw", "img_right_raw"} <= policy.inputs.keys()
    cfg = kuka_allegro_fmb_distill_vision.CFG()
    cfg.deploy_build = DeployBuild("policy", set(ready_program.deployment_regions["policy"]))
    rebuilt = cfg.build_program(fake_env_for(cfg, 2))
    assert isinstance(rebuilt.graph.nodes["articulation"], InertNode)
    assert not any(
        isinstance(rebuilt.graph.nodes[name], InertNode) for name in cfg.deploy_build.members
    )
