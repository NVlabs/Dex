"""Distillation-student parts: what the vision and visuotactile students of every family share
— the stereo pair and its fabric collision boxes, the robot-side handles the student's plan
reads, the ``object_rot_6d`` and fingertip contact labels, the aux-label emission and the
deployment plan (the student's own ``policy`` process, then the standard robot's ``fabric`` and
``sim``).

``VisionStudent`` and ``TactileStudent`` are mixins a family's student lists before its BC
base — ``VisionDistillXTask(VisionStudent, DistillXTask)``,
``VisuotactileDistillXTask(TactileStudent, VisionDistillXTask)`` — so each ``super()`` reaches
the family's. The host provides ``profile``, ``sensing``, ``control``, ``sim_tick``, ``adr``,
``object_state``, ``obj``, ``contact_sensors``, ``camera_rig``, ``articulation`` and
``policy_actions``;
its ``student_channels`` sets ``world_yaml_name``, calls ``vision_channels`` and
``fingertip_contact_label`` with its own labels between them and sets ``_aux``, the labels
``get_observations`` publishes beside the base's and the image masks. Node names are the
assignment targets here, so a student's shared nodes carry the same names in every family.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dextrah.nodes.contact import ENV_PREFIX, ContactBinaryNodeCfg
from dextrah.nodes.delay import TactileDelayNodeCfg, delayed, ring_capacity
from dextrah.nodes.keypoint import ObjectRot6dNodeCfg
from dextrah.nodes.kinematics import FKBodyPoseNodeCfg
from dextrah.nodes.scene.mesh_object import MESH_OBJECT_PRIM_TEMPLATE
from dextrah.nodes.tactile import (
    SharpaTactileSourceNodeCfg,
    TactileAnchorNodeCfg,
    TactilePreprocNodeCfg,
)
from dextrah.program.contract import NODE, PORT, PROCESS, arm_output, arm_port
from dextrah.program.deploy import Process
from dextrah.robots.cell import active_hand, table_world
from dextrah.sensors.tactile import TACTILE_RECORD_VERSION, TactileRecord

from .deploy_plan import robot_fabric_process, robot_sim_complement
from .vision import Vision

if TYPE_CHECKING:
    import torch
    from dex_tensors.engine import Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.delay import TactileDelayNode
    from dextrah.nodes.fixture import FixtureSourceNode
    from dextrah.program.deploy import ComplementProcess
    from dextrah.program.specs.insertion import InsertionSpec
    from dextrah.program.specs.reposing import ReposingSpec
    from dextrah.robots.cell import RobotCellCfg

# Force threshold in newtons for the vision students' contact labels.
AUX_CONTACT_THRESHOLD = 0.1
# Minimum TacMap byte maximum that counts as finger contact.
TACTILE_CONTACT_THRESHOLD_UINT8 = 1.0


class VisionStudent:
    """The stereo vision student's shared parts: the host's resolved camera rig (``camera_rig``,
    through ``Vision``) with the fabric's camera collision boxes, ``object_rot_6d``, the
    fingertip contact label, the aux labels and image masks beside the base's, and the plan."""

    def vision_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, *, board: FixtureSourceNode | None
    ) -> dict[str, tuple[object, str, None]]:
        """The robot handles the plan reads, the stereo pair and ``object_rot_6d`` — the first
        nodes a student's ``student_channels`` builds — and the image channels for its pool.
        ``board`` is the scene's board, whose materials the randomizer recolours, or None."""
        cfg = env.cfg
        # the handles the robot's plan reads (tasks/deploy_plan.py StandardRobotTask)
        self.noise_q, self.noise_qd = self.sensing.noise_q, self.sensing.noise_qd
        control = self.control
        self.action_mapping, self.fabric = control.action_mapping, control.fabric
        self.palm_pose = control.palm_pose
        self.vision = Vision(
            env,
            tick=self.sim_tick,
            rig=self.camera_rig,
            articulation=self.articulation,
            allow_partial_newton=cfg.visual_dr.allow_partial_newton,
            texture_curriculum_full_from_start=cfg.visual_dr.texture_curriculum_full_from_start,
            num_adr_increments=cfg.num_adr_increments,
            adr_increments=self.adr.adr_num_increments,
            robot_shader_subpaths=table_world(cell).robot_shader_subpaths,
            table_shader_subpath=table_world(cell).table_shader_subpath,
            board=board,
            randomize_board_materials=cfg.visual_dr.randomize_board_materials,
            randomize_sphere_light=cfg.visual_dr.randomize_sphere_light,
        )
        self.raw_images, self.images = self.vision.raw_images, self.vision.images
        object_rot = self.object_state.object_rot
        self.object_rot_6d = ObjectRot6dNodeCfg().make(object_rot=object_rot)
        # an image's shape is the camera's: no width
        return {name: (ref.node, ref.attr, None) for name, ref in self.images.items()}

    def fingertip_contact_label(self) -> None:
        """``fingertip_contact_binary``: each fingertip's force over ``AUX_CONTACT_THRESHOLD``."""
        sensors = self.contact_sensors
        self.fingertip_contact_binary = ContactBinaryNodeCfg(threshold=AUX_CONTACT_THRESHOLD).make(
            forces=sensors.fingertip_contact_forces
        )

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        """Advance the cameras' delay rings at the cycle's start (``Vision.step``)."""
        self.vision.step()
        super().pre_physics_step(actions)

    def get_observations(
        self,
    ) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
        roles, aux = super().get_observations()
        return roles, {
            **aux,
            **{name: getattr(node, attr) for name, node, attr in self._aux},
            **self.vision.policy_masks(),
        }

    def robot_plan(self) -> list[Process | ComplementProcess]:
        """The policy process (the robot's sensors and cameras in, the student's inputs and
        the fabric targets out), then the standard robot's fabric and sim processes."""
        fabric = robot_fabric_process(self)
        return [
            # the network reads the fabric readback as its ``fabric_q`` channel
            Process(
                PROCESS.POLICY,
                inputs=self.policy_inputs(),
                outputs=self.policy_outputs(),
                observed=(PORT.FABRIC_Q,),
                camera_records=self.vision.camera_records,
                camera_pairs=self.vision.camera_pairs,
                tactile_record=self.tactile_record(),
            ),
            fabric,
            robot_sim_complement(self),
        ]

    def tactile_record(self) -> TactileRecord | None:
        """The policy process's TacMap record: a vision student streams none."""
        return None

    def policy_inputs(self) -> dict[str, object]:
        return {
            # device: the robot's sensors (sim models these)
            PORT.Q: self.noise_q.out,
            PORT.QD: self.noise_qd.out,
            **self.raw_images,
            # readback transport from the fabric process
            PORT.FABRIC_Q: self.fabric.fabric_q,
            # the policy network output (driver-side)
            PORT.POLICY_ACTIONS: self.policy_actions,
        }

    def policy_outputs(self) -> dict[str, object]:
        arm = self.sensing.arm
        return {
            # the student network's inputs (driver-side reads; joint_pos_noisy is PORT.Q)
            **self.images,
            arm_port(arm, "fk_pos_noisy"): arm_output(self.sensing.fk_noisy, arm, "pos"),
            # to the fabric process
            PORT.ARM_TARGET: self.action_mapping.arm_target,
            PORT.HAND_TARGET: self.action_mapping.hand_target,
        }


class TactileStudent:
    """The cell's TacMap rig on a vision student: the sensor on the mesh object, the per-finger
    anchors from FK of the noisy joints and the byte maps' float preprocessing; the policy may
    read ``sharpa_tactile_deform`` and ``sharpa_tactile_anchor_xyz``, the five per-finger
    summaries are aux labels, and the robot's TacMap bytes enter the policy process raw. A
    nonzero ``cfg.tactile`` delay range puts the byte maps through a delay node (the fingers
    its lanes) before the preprocessing and the policy port; the aux labels stay current."""

    def student_channels(
        self, env: DexProgramEnv, cell: RobotCellCfg, spec: InsertionSpec | ReposingSpec
    ) -> dict[str, tuple[object, str, int | None]]:
        channels = super().student_channels(env, cell, spec)
        cfg, rig = env.cfg, active_hand(env.profile.cfg).tactile
        if rig is None:
            raise ValueError(
                f"{type(self).__name__}: cell {cell.profile_cfg.name!r} records no tactile rig"
            )
        self.sharpa_tactile = SharpaTactileSourceNodeCfg(
            finger_bodies=dict(rig.finger_bodies),
            finger_order=tuple(rig.finger_order),
            blur=rig.blur,
            max_distance=rig.max_distance,
            cpd_max_dist=rig.cpd_max_dist,
            correction_scale=rig.correction_scale,
            pts_offsets=rig.pts_offsets,
            offset_pos=rig.offset_pos,
            offset_rot_xyzw=rig.offset_rot_xyzw,
            pattern_resolution=rig.pattern_resolution,
            pattern_size=rig.pattern_size,
            robot_prim_name=cfg.robot_cfg.prim_path.removeprefix(ENV_PREFIX),
            resolution_step=cfg.tactile.resolution_step,
            # Sense the mesh at the object source's authored prim path.
            target_mesh_prim_expr=MESH_OBJECT_PRIM_TEMPLATE.format(".*"),
            contact_threshold_uint8=TACTILE_CONTACT_THRESHOLD_UINT8,
        ).make(
            env,
            object_root_pos=self.obj.object_root_pos,
            object_root_quat=self.obj.object_root_quat,
        )
        self.tactile_driver_order = tuple(rig.driver_finger_order)
        self.tactile_anchor_fk = FKBodyPoseNodeCfg(link_names=tuple(rig.anchor_link_names)).make(
            joint_pos=self.sensing.noise_q.out
        )
        self.tactile_anchor = TactileAnchorNodeCfg(finger_order=tuple(rig.finger_order)).make(
            pos=self.tactile_anchor_fk.pos, quat=self.tactile_anchor_fk.quat
        )
        self.tactile_deform_raw, self.tactile_delays = self._tactile_delay(
            env, len(rig.finger_order), self.sharpa_tactile.sharpa_tactile_deform_raw
        )
        tactile, anchor = self.sharpa_tactile, self.tactile_anchor
        self.tactile_preproc = TactilePreprocNodeCfg(
            blur=tactile.cfg.blur, resolution_step=tactile.cfg.resolution_step
        ).make(deform_raw=self.tactile_deform_raw)
        self._aux += (
            ("sharpa_tactile_deform_max", tactile, "sharpa_tactile_deform_max"),
            ("sharpa_tactile_deform_mean", tactile, "sharpa_tactile_deform_mean"),
            ("sharpa_tactile_contact", tactile, "sharpa_tactile_contact"),
            ("sharpa_tactile_anchor_xyz", anchor, "sharpa_tactile_anchor_xyz"),
            ("sharpa_tactile_anchor_pose6d", anchor, "sharpa_tactile_anchor_pose6d"),
        )
        # per-finger maps and vectors: their shape is the rig's, no width
        return {
            **channels,
            "sharpa_tactile_deform": (self.tactile_preproc, "sharpa_tactile_deform", None),
            "sharpa_tactile_anchor_xyz": (anchor, "sharpa_tactile_anchor_xyz", None),
        }

    def tactile_record(self) -> TactileRecord:
        """The trained maps' sensor facts, which the robot's TacMap stream must reproduce."""
        cfg = self.sharpa_tactile.cfg
        return TactileRecord(
            version=TACTILE_RECORD_VERSION,
            port=PORT.TACTILE_DEFORM_RAW,
            finger_order=list(cfg.finger_order),
            driver_finger_order=list(self.tactile_driver_order),
            anchor_link_names=list(self.tactile_anchor_fk.cfg.link_names),
            blur=cfg.blur,
            resolution_step=cfg.resolution_step,
        )

    @staticmethod
    def _tactile_delay(
        env: DexProgramEnv, fingers: int, deform_raw: Ref
    ) -> tuple[Ref, tuple[TactileDelayNode, ...]]:
        """The byte maps the readers wire and the delay ring behind them: the source's and none
        where every ``cfg.tactile`` range is zero."""
        tactile = env.cfg.tactile
        delay_steps, delay_fraction = tuple(tactile.delay_steps), tuple(tactile.delay_fraction)
        lane_fractions = (tuple(tactile.finger_delay_fraction),) * fingers
        capacity = ring_capacity("TactileCfg", delay_steps, delay_fraction, lane_fractions)
        if capacity == 0:
            return deform_raw, ()
        channel = PORT.TACTILE_DEFORM_RAW
        ring_cfg = TactileDelayNodeCfg(
            channels=(channel,),
            delay_steps=delay_steps,
            delay_fraction=delay_fraction,
            lane_fractions=lane_fractions,
            capacity=capacity,
        )
        ring, served = delayed(ring_cfg, env, NODE.SHARPA_TACTILE, {channel: deform_raw})
        return served[channel], (ring,)

    def pre_physics_step(self, actions: torch.Tensor) -> None:
        """Advance the TacMap delay ring at the cycle's start, then the cameras'."""
        for delay in self.tactile_delays:
            delay.step()
        super().pre_physics_step(actions)

    def policy_inputs(self) -> dict[str, object]:
        return {
            **super().policy_inputs(),
            PORT.TACTILE_DEFORM_RAW: self.tactile_deform_raw,
        }

    def policy_outputs(self) -> dict[str, object]:
        return {
            **super().policy_outputs(),
            PORT.TACTILE_DEFORM: self.tactile_preproc.sharpa_tactile_deform,
            PORT.TACTILE_ANCHOR_XYZ: self.tactile_anchor.sharpa_tactile_anchor_xyz,
        }
