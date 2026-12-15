"""Program articulation joint mapping and cfg ownership.

The program's articulation serves a profile that lists a subset of the
simulation's joints by writing and reading the profile's joints only, when the
joints it leaves out are URDF mimics of its own joints. The program leaves those
joints to the simulator's mimic constraint. A profile joint the
simulation lacks, or a left-out joint that is no mimic of the profile's, is
refused by name, before any reset writes. Its `setup_scene` patches a copy of
the env's robot cfg: the env cfg keeps the asset's own init_state and spawn, so
a second construction from the same env cfg starts from the same cfg.
"""

import pytest
import torch
from dex_tensors.engine import Tick, build, external

from dextrah.assets.tree_paths import KUKA_ALLEGRO_USD_TREE
from dextrah.nodes.scene.articulation import profile_sim_joint_indices
from dextrah.program.bases import Info
from tests.conftest import bind_library_trees, stand_in_pin
from tests.program.conftest import CASES, TaskCase, fake_env_for
from tests.program.test_scene_nodes_reset import install_recorder

SIM_JOINTS = ["arm_0", "arm_1", "hand_0", "hand_1"]


def test_drift_full_profile_maps_to_sim_order() -> None:
    profile = ["hand_1", "arm_0", "arm_1", "hand_0"]
    assert profile_sim_joint_indices(profile, SIM_JOINTS, {}) == [3, 0, 1, 2]


def test_drift_partial_profile_refused() -> None:
    with pytest.raises(ValueError, match=r"omits simulation joints \['hand_1'\]"):
        profile_sim_joint_indices(["arm_0", "arm_1", "hand_0"], SIM_JOINTS, {})


def test_drift_profile_joint_missing_from_sim_refused() -> None:
    with pytest.raises(ValueError, match=r"not simulation joints: \['wrist'\]"):
        profile_sim_joint_indices([*SIM_JOINTS, "wrist"], SIM_JOINTS, {})


def test_drift_setup_scene_leaves_the_env_robot_cfg_unpatched(
    task_case: TaskCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_library_trees(
        {KUKA_ALLEGRO_USD_TREE: stand_in_pin(KUKA_ALLEGRO_USD_TREE)}, "mocked articulation spawn"
    )
    env = fake_env_for(task_case.cfg_factory())
    cfg = env.cfg.build_program(env).graph.nodes["articulation"].cfg
    asset_init = env.cfg.robot_cfg.init_state
    asset_joint_pos = dict(asset_init.joint_pos)
    asset_spawn_path = env.cfg.robot_cfg.spawn.spawn_path
    recorder = install_recorder(env, monkeypatch)
    with build("articulation", profile=env.profile, info=Info(env.num_envs, "cpu")):
        node = cfg.make(
            env,
            refresh_on=Tick().tick,
            spawn_pos_noise=external("spawn_pos_noise", shape=(), dtype=torch.float32),
            spawn_vel_noise=external("spawn_vel_noise", shape=(), dtype=torch.float32),
        )
    node.setup_scene()

    pcfg = env.profile.cfg
    assert env.cfg.robot_cfg.init_state is asset_init
    assert dict(env.cfg.robot_cfg.init_state.joint_pos) == asset_joint_pos
    assert env.cfg.robot_cfg.spawn.spawn_path == asset_spawn_path
    assert recorder.cfg.init_state.joint_pos == dict(zip(pcfg.joint_names, pcfg.home_position))
    assert recorder.cfg.spawn.spawn_path == node._spawn_path


# one task per robot
NODE_IDS = ("Dextrah-KukaAllegro-Pose-Lift-Distill-Program", "Dextrah-RizonSharpa-Lift-Program")
NODE_CASES = [case for case in CASES if case.id in NODE_IDS]


@pytest.mark.parametrize("case", NODE_CASES, ids=[case.id for case in NODE_CASES])
@pytest.mark.parametrize(
    ("sim_joints", "refusal"),
    [
        (lambda profile: [*profile, "extra_joint"], r"omits simulation joints \['extra_joint'\]"),
        (lambda profile: profile[:-1], r"not simulation joints: \['"),
    ],
    ids=["partial-profile", "joint-missing-from-sim"],
)
def test_drift_first_reset_refuses_a_profile_that_is_not_the_sim_joints(
    case: TaskCase, sim_joints, refusal: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node's first reset resolves the profile against the simulation's joints and
    refuses, by name, a profile joint the simulation lacks or a simulation joint that is
    neither a profile joint nor a URDF mimic of one."""
    bind_library_trees(
        {KUKA_ALLEGRO_USD_TREE: stand_in_pin(KUKA_ALLEGRO_USD_TREE)}, "mocked articulation spawn"
    )
    env = fake_env_for(case.cfg_factory())
    cfg = env.cfg.build_program(env).graph.nodes["articulation"].cfg
    recorder = install_recorder(env, monkeypatch)
    recorder.joint_names = sim_joints(list(env.profile.cfg.joint_names))
    with build("articulation", profile=env.profile, info=Info(env.num_envs, "cpu")) as graph:
        node = cfg.make(
            env,
            refresh_on=Tick().tick,
            spawn_pos_noise=external("spawn_pos_noise", shape=(), dtype=torch.float32),
            spawn_vel_noise=external("spawn_vel_noise", shape=(), dtype=torch.float32),
        )
    node.setup_scene()
    with pytest.raises(ValueError, match=refusal):
        graph.reset()
