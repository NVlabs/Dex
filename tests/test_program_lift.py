"""Lift-to-target program: node math + full CPU build (no Isaac Lab)."""

from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.envs.kuka_allegro.lift.obs_layouts import KA_LIFT_STUDENT, KA_LIFT_TEACHER
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.nodes.kinematics import PalmPoseNodeCfg
from dextrah.program.bases import Info
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.tasks.lift import build_lift_program
from dextrah.tasks.nodes.actions import PoseActionTargetsNode
from dextrah.tasks.observations.geometry import CenterGoalDistanceNodeCfg
from tests.program.fakes import N, _fake_distill_env, _fake_lift_env


class TestCenterGoalDistance:
    def test_center_and_vertical_error(self):
        with build("g"):
            pos = external("pos", shape=(N, 3))
            goal = external("goal", shape=(N, 3))
            node = CenterGoalDistanceNodeCfg().make(object_pos=pos, object_goal=goal)
        pos.set(torch.zeros(N, 3))
        g = torch.tensor([[3.0, 0.0, 4.0]]).expand(N, 3)
        goal.set(g.contiguous())
        assert torch.allclose(node.object_to_goal_error, torch.full((N,), 5.0))
        assert torch.allclose(node.object_vertical_error, torch.full((N,), 4.0))


class TestPalmPose:
    def test_palm_index_picks_the_palm_point(self):
        """``palm_pose`` = FK point ``cfg.palm_index`` ++ the commanded orientation (a pose_pca
        target's EulerZYX passes through); the slice follows the cfg, never the first point."""
        profile = _fake_lift_env("pose_pca").profile
        with build("g", profile=profile, info=Info(N, "cpu")):
            fk_pos = external("fk_pos", shape=(N, 9))
            arm_target = external("arm_target", shape=(N, 6))
            node = PalmPoseNodeCfg(palm_index=1).make(fk_pos=fk_pos, arm_target=arm_target)
        points = torch.arange(N * 9, dtype=torch.float32).reshape(N, 9)
        target = -torch.arange(N * 6, dtype=torch.float32).reshape(N, 6)
        fk_pos.set(points)
        arm_target.set(target)
        expected = torch.cat([points[:, 3:6], target[:, 3:6]], dim=-1)
        torch.testing.assert_close(node.palm_pose, expected)


class TestLiftBuild:
    @pytest.mark.parametrize("action_mode", ["cspace", "pose_pca"])
    def test_task_facts_match_lift_values(self, action_mode):
        env = _fake_lift_env(action_mode)
        nodes = build_lift_program(env, obs=KA_LIFT_TEACHER).graph.nodes
        assert nodes["object_state"].cfg.robot_height == 0.0
        assert nodes["wrench"].cfg.dist_threshold == 0.3
        assert nodes["true_objective"].cfg.max_adr_level == 49.0
        assert nodes["hand2object_obs"].cfg.num_points_per_arm == 5
        assert nodes["constants"].cfg.object_goal == (-0.5, 0.0, 0.75)
        assert nodes["in_success"].cfg.goal_tolerance == 0.1
        assert nodes["terminations"].cfg.truncate_on_success is False

    def test_palm_pose_takes_the_cells_palm_index(self):
        """``palm_pose`` reads the palm at the index of the hand rig's ``palm_body`` in the
        profile's primary FK list — KA leads with the palm (index 0, today's slice);
        Rizon-Sharpa ends with it (its T1 pin)."""
        env = _fake_lift_env()
        nodes = build_lift_program(env, obs=KA_LIFT_TEACHER).graph.nodes
        primary = env.profile.cfg.arm_configs[0].fk_body_names["primary"]
        assert primary.index(KUKA_ALLEGRO_CELL.hands["primary"].palm_body) == 0
        assert nodes["palm_pose"].cfg.palm_index == 0

    def test_palm_outside_the_primary_bodies_fails_at_build(self, monkeypatch):
        from tests.program.fakes import patch_robot_cell

        cell = KUKA_ALLEGRO_CELL.copy()
        cell.hands["primary"].palm_body = "not_a_body"
        patch_robot_cell(monkeypatch, cell)
        with pytest.raises(ValueError, match="palm_body_name='not_a_body'"):
            build_lift_program(_fake_lift_env(), obs=KA_LIFT_TEACHER)

    def test_robot_height_comes_from_profile(self):
        env = _fake_lift_env()
        env.profile.cfg.robot_base_pos = (0.0, 0.0, 0.4)
        nodes = build_lift_program(env, obs=KA_LIFT_TEACHER).graph.nodes
        assert nodes["object_state"].cfg.robot_height == 0.4

    def test_builds_and_finalizes(self):
        program = build_lift_program(_fake_lift_env(), obs=KA_LIFT_TEACHER)
        graph = program.graph
        names = set(graph.nodes)
        # old-lift match: fixed goal (no resampler/quat), no keypoint
        # chain, no pointcloud/contacts in the graph, wrench present
        assert "goal_quat" not in names
        assert "object_goal_pos" not in names
        assert "peg_keypoints" not in names
        assert "pointcloud" not in names
        expected = {
            "articulation",
            "obj",
            "table",
            "ground",
            "lighting",
            "adr_stepper",
            "adr",
            "static",
            "noise_params",
            "episode",
            "noise_q",
            "noise_qd",
            "object_state",
            "noise_op",
            "noise_orot",
            "constants",
            "fk_clean",
            "fk_noisy",
            "fk_nominal",
            "proprio_clean",
            "nominal_delta_noisy",
            "nominal_delta_clean",
            "task_obs_noisy",
            "task_obs_clean",
            "object_goal_distance",
            "hand2obj_dist",
            "hand2object_obs",
            "wrench",
            "out_of_bounds",
            "in_success",
            "dwell",
            "success_metric",
            "success_trunc",
            "terminations",
            "object_to_goal_reward",
            "lift_reward",
            "hand_to_object_reward",
            "finger_curl_penalty",
            "reward_agg",
            "true_objective",
            "action_mapping",
            "last_actions",
            "fabric",
            "fabric_targets",
            "Tick",
        }
        missing = expected - names
        assert not missing, f"missing nodes: {missing}"
        # no table reads the noisy velocities, the scaled fabric readback or zero hand
        # forces, so the lift builds none of them
        assert not {"proprio_noisy", "fabric_split", "hand_forces"} & names

    def test_entries_and_observation_refs(self):
        program = build_lift_program(_fake_lift_env(), obs=KA_LIFT_TEACHER)
        for entry in (
            "pre_physics_step",
            "apply_action",
            "get_dones",
            "get_rewards",
            "get_observations",
        ):
            assert callable(getattr(program, entry))
        # Observation hooks read channels directly. Their build-time refs
        # identify live outputs even before the first simulated cycle.
        observed = {
            program.graph.ref_key(ref)
            for channels in program.observation_refs().values()
            for ref in channels.values()
        }
        for alive in ("hand2object_obs", "nominal_delta_noisy", "task_obs_noisy", "fabric"):
            assert any(key.startswith(f"{alive}.") for key in observed), alive


class TestPoseActionTargets:
    def test_lerp_to_limits(self):
        from dextrah.tasks.nodes.actions import PoseActionTargetsNodeCfg

        lo6, hi6 = -torch.ones(6), torch.ones(6) * 3.0
        lo5, hi5 = torch.zeros(5), torch.ones(5)
        with build("g"):
            action = external("action", shape=(N, 11))
            node = PoseActionTargetsNodeCfg().make(
                action=action, arm_lower=lo6, arm_upper=hi6, hand_lower=lo5, hand_upper=hi5
            )
        # -1 → lower, +1 → upper, 0 → midpoint; out-of-range clamps
        a = torch.zeros(N, 11)
        a[0, :] = -1.0
        a[1, :] = 1.0
        a[3, :] = -2.0  # clamps to lower
        action.set(a)
        assert torch.allclose(node.arm_target[0], lo6)
        assert torch.allclose(node.hand_target[0], lo5)
        assert torch.allclose(node.arm_target[1], hi6)
        assert torch.allclose(node.hand_target[1], hi5)
        assert torch.allclose(node.arm_target[2], (lo6 + hi6) / 2)
        assert torch.allclose(node.arm_target[3], lo6)


class TestPoseLiftBuild:
    def test_pose_action_chain(self):
        program = build_lift_program(_fake_lift_env(action_mode="pose_pca"), obs=KA_LIFT_TEACHER)
        nodes = program.graph.nodes
        # same node names as the cspace variant, pose mapping class
        assert isinstance(nodes["action_mapping"], PoseActionTargetsNode)
        mapping = nodes["action_mapping"]
        assert mapping.arm_lower.shape == (6,)
        assert mapping.hand_lower.shape == (5,)


class TestDistillLiftBuild:
    def test_camera_flip_facts_match_the_rig(self):
        from dextrah.tasks.lift import DistillLiftTask, Info

        env = _fake_distill_env()
        with build("lift_distill", profile=env.profile, info=Info(N, "cpu")) as graph:
            DistillLiftTask(env, obs=KA_LIFT_STUDENT)
        nodes = graph.nodes
        assert nodes["right_image_preproc"].cfg.flip == "rotate180"
        assert nodes["left_camera"].cfg.flip == "none"
        assert nodes["right_camera"].cfg.flip == "rotate180"

    @pytest.mark.parametrize("gate_min_dist", [None, 0.1])
    def test_finger_curl_gate_reaches_the_student_penalty(self, gate_min_dist):
        """The student carries the teacher's finger-curl gate: a distilled run inherits
        ``env.finger_curl_gate_min_dist`` with its teacher's env args, so the student
        builder must honor it; ``None`` (what the KA student passes) keeps the penalty on."""
        from dextrah.tasks.lift import build_lift_distill_program

        program = build_lift_distill_program(
            _fake_distill_env(),
            obs=KA_LIFT_STUDENT,
            finger_curl_gate_min_dist=gate_min_dist,
        )
        graph = program.graph
        assert graph.nodes["finger_curl_penalty"].cfg.gate_min_dist == gate_min_dist
        # gated, the penalty reads the hand-to-object distances (the engine's wiring view)
        gated = "hand2obj_dist.dists" in graph.reads("finger_curl_penalty")
        assert gated == (gate_min_dist is not None)

    @pytest.mark.parametrize(
        "left_flip,right_flip",
        [
            ("none", "rotate180"),
            ("rotate180", "none"),
            ("none", "none"),
            ("rotate180", "rotate180"),
        ],
    )
    def test_camera_flips_keep_rgb_and_masks_aligned(self, left_flip: str, right_flip: str) -> None:
        from dextrah.tasks.lift import DistillLiftTask, Info, LiftSimIO

        background = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        background = background[None, :, :, None].repeat(N, 1, 1, 1)
        rgba = (background * 255).to(torch.uint8).expand(-1, -1, -1, 4)
        depth = 0.5 + 1.5 * background

        class FrameCameraSim:
            """Every camera's sensor serves these frames and ignores pose writes."""

            def make_sensor(self, node: object, camera_cfg: object) -> SimpleNamespace:
                return SimpleNamespace(
                    data=SimpleNamespace(output={"rgb": rgba, "depth": depth}),
                    set_world_poses=lambda **kwargs: None,
                )

        env = _fake_distill_env()
        env.cfg.renderer_cfg = DextrahRendererCfg().default  # setup_scene needs a real renderer
        for name, flip in (("left", left_flip), ("right", right_flip)):
            env.cfg.cameras[name] = env.cfg.cameras[name].replace(
                flip=flip, img_height=2, img_width=3
            )
        env.scene = SimpleNamespace(env_origins=torch.zeros(N, 3), sensors={})
        with build("lift_distill", profile=env.profile, info=Info(N, "cpu")) as graph:
            DistillLiftTask(env, obs=KA_LIFT_STUDENT, sim_io=LiftSimIO(camera=FrameCameraSim()))

        for name, flip in (("left", left_flip), ("right", right_flip)):
            camera = graph.nodes[f"{name}_camera"]
            camera.setup_scene()
            camera.reset(torch.arange(N))
            camera.refresh()
            preproc = graph.nodes[f"{name}_image_preproc"]
            torch.testing.assert_close(preproc.out[:, :1], getattr(camera, f"mask_{name}"))
            assert camera.cfg.flip == preproc.cfg.flip == flip

    @pytest.mark.parametrize(
        "left_flip,right_flip",
        [
            ("vertical", "none"),
            ("none", "vertical"),
            ("invalid", "none"),
        ],
    )
    def test_unsupported_camera_flips_fail_at_build(self, left_flip: str, right_flip: str) -> None:
        from dextrah.tasks.lift import DistillLiftTask, Info

        env = _fake_distill_env()
        env.cfg.cameras["left"].flip = left_flip
        env.cfg.cameras["right"].flip = right_flip
        with pytest.raises(ValueError, match="flip"):
            with build("lift_distill", profile=env.profile, info=Info(N, "cpu")):
                DistillLiftTask(env, obs=KA_LIFT_STUDENT)

    def test_builds_and_deployment_plan_validates(self):
        from dex_tensors import engine

        from dextrah.tasks.lift import DistillLiftTask, Info

        env = _fake_distill_env()
        cfg = env.cfg
        with engine.build(
            "lift_distill", profile=env.profile, info=Info(cfg.scene.num_envs, cfg.sim.device)
        ) as g:
            task = DistillLiftTask(env, obs=KA_LIFT_STUDENT)
        program = task.program(g)  # validates the deployment plan

        nodes = set(g.nodes)
        assert {"left_camera", "right_camera", "left_image_preproc", "right_image_preproc"} <= nodes

        # the derived closures — the student pipeline exactly, nothing
        # sim-side absorbed (teacher-only channels fall outside on their own)
        # regions are NAME-keyed sets (the engine's public contract)
        policy = task.deployment_regions["policy"]
        assert policy == {
            "left_image_preproc",
            "right_image_preproc",
            "fk_noisy",
            "nominal_delta_noisy",
            "last_actions",
            "action_mapping",
        }
        fabric = task.deployment_regions["fabric"]
        # fk_palm + palm_pose: the cortex's task-space feedback output
        # (measured-q FK ++ commanded ori) lives with the fabric
        assert fabric == {"fabric", "fabric_targets", "fk_palm", "palm_pose"}

        # Dict observations: stereo student channels and state teacher channels.
        for entry in ("pre_physics_step", "get_observations"):
            assert callable(getattr(program, entry))

        # the Program carries the plan downstream (the deployment plan
        # export)
        assert program.deployment_plan is task.deployment_plan
        assert program.deployment_regions is task.deployment_regions

        # the trained goal is a frozen input of the policy process: fed
        # straight to the network (no wiring consumer), snapshotted into
        # the sidecar and pinned at deploy
        policy_proc = next(p for p in task.deployment_plan if p.name == "policy")
        assert "object_goal" in policy_proc.frozen
        assert "object_goal" not in policy_proc.frozen_nominals

    def test_obs_role_key_orders_pinned(self):
        """CHECKPOINT-DEFINING: the role payloads' insertion orders ARE
        the network input layouts (byte-compatible with the retired yaml
        obs_groups lists). Reordering, adding or removing a key here is a
        breaking change for every trained student checkpoint."""
        from dex_tensors import engine
        from dex_tensors.engine import TensorRef

        from dextrah.tasks.lift import DistillLiftTask, Info

        env = _fake_distill_env()
        cfg = env.cfg
        with engine.build(
            "lift_distill", profile=env.profile, info=Info(cfg.scene.num_envs, cfg.sim.device)
        ):
            task = DistillLiftTask(env, obs=KA_LIFT_STUDENT)
            # capture-mode reads return refs: the emitted structure is
            # inspectable without running the graph
            obs, _aux = task.get_observations()

        assert list(obs) == ["policy", "critic", "teacher"]
        assert list(obs["policy"]) == [
            "img_left",
            "img_right",
            "joint_pos_noisy",
            "arm_0_fk_pos_noisy",
            "object_goal",
            "last_actions",
            "fabric_q",
            "nominal_delta_noisy",
        ]
        assert list(obs["critic"]) == [
            "proprio",
            "measured_joint_torque",
            "object_state",
            "object_goal",
            "5pt_hand2object",
            "last_actions",
            "fabric_q",
            "proprio_nominal_delta",
        ]
        assert list(obs["teacher"]) == [
            "joint_pos_noisy",
            "arm_0_fk_pos_noisy",
            "object_state_noisy",
            "object_goal",
            "hand2object",
            "last_actions",
            "fabric_q",
            "nominal_delta_noisy",
        ]
        for role in ("policy", "critic", "teacher"):
            assert all(isinstance(ref, TensorRef) for ref in obs[role].values())

    def test_teacher_task_obs_roles_conform(self):
        # The teacher exposes the same channel contract as student supervision.
        from dex_tensors import engine
        from dex_tensors.engine import TensorRef

        from dextrah.tasks.lift import Info, LiftTask

        env = _fake_lift_env(action_mode="pose_pca")
        cfg = env.cfg
        with engine.build(
            "lift", profile=env.profile, info=Info(cfg.scene.num_envs, cfg.sim.device)
        ):
            task = LiftTask(env, obs=KA_LIFT_TEACHER)
            obs, _aux = task.get_observations()
        assert list(obs) == ["policy", "critic"]
        assert isinstance(obs["policy"], dict)
        assert isinstance(obs["critic"], dict)
        assert all(
            isinstance(ref, TensorRef) for channels in obs.values() for ref in channels.values()
        )


class TestRendererGate:
    def test_task_calls_validate_renderer(self, monkeypatch):
        """The construction-time renderer gate must actually RUN whenever
        the cfg carries a resolved renderer — only headless test builds
        (renderer_cfg=None) may skip it. Deploy scaffolds resolve presets
        before the build, so this pins the whole chain."""
        from dex_tensors import engine

        from dextrah.compat.isaaclab_cfg import RendererCfg
        from dextrah.nodes.scene.visual_randomization import VisualRandomizationNodeCfg
        from dextrah.tasks.lift import DistillLiftTask, Info

        calls = []
        real = VisualRandomizationNodeCfg.validate_renderer

        def spy(self, renderer_type, *, node_name):
            calls.append((renderer_type, node_name))
            return real(self, renderer_type, node_name=node_name)

        monkeypatch.setattr(VisualRandomizationNodeCfg, "validate_renderer", spy)

        env = _fake_distill_env()
        env.cfg.renderer_cfg = RendererCfg(renderer_type="isaac_rtx")
        with engine.build(
            "lift_distill",
            profile=env.profile,
            info=Info(env.cfg.scene.num_envs, env.cfg.sim.device),
        ):
            DistillLiftTask(env, obs=KA_LIFT_STUDENT)
        assert calls == [("isaac_rtx", "visual_randomization")]

    def test_unresolved_preset_is_rejected_at_build(self):
        """A cfg whose renderer_cfg is still a preset holder (no
        renderer_type) must fail AT CONSTRUCTION, not later in setup —
        the failure mode program_scaffold's resolve_presets call prevents."""
        from dex_tensors import engine

        from dextrah.tasks.lift import DistillLiftTask, Info

        env = _fake_distill_env()
        env.cfg.renderer_cfg = SimpleNamespace()  # preset-shaped: no type
        with pytest.raises(AttributeError, match="renderer_type"):
            with engine.build(
                "lift_distill",
                profile=env.profile,
                info=Info(env.cfg.scene.num_envs, env.cfg.sim.device),
            ):
                DistillLiftTask(env, obs=KA_LIFT_STUDENT)
