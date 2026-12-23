"""Touch on an instructed clutter lift: the policy also reads the hand's TacMap maps.

``ClutterTouch`` is a mixin a camera task lists before itself
(``TactileFoveatedClutterLiftTask(ClutterTouch, FoveatedClutterLiftTask)``), each a program
of its own. Each finger's elastomer feels every object of its env, so the policy can tell a
grasp of the instructed object from a brush against another. The TacMap sensor is a PhysX ray
caster, so touch runs under PhysX alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dextrah.nodes.clutter_tactile import ClutterTactileSourceNodeCfg
from dextrah.nodes.contact import ENV_PREFIX
from dextrah.nodes.delay import ring_capacity
from dextrah.nodes.kinematics import FKBodyPoseNodeCfg
from dextrah.nodes.scene.clutter_objects import OBJECTS_ROOT_TEMPLATE
from dextrah.nodes.tactile import TactileAnchorNodeCfg, TactilePreprocNodeCfg
from dextrah.program.contract import PORT
from dextrah.robots.cell import active_hand
from dextrah.sensors.tactile import TACTILE_RECORD_VERSION, TactileRecord

from .student_parts import TACTILE_CONTACT_THRESHOLD_UINT8

if TYPE_CHECKING:
    from dex_tensors.engine import Ref

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.program.deploy import Commanded, Frozen
    from dextrah.program.obs_layout import RoleObs


class ClutterTouch:
    """The cell's TacMap rig over the clutter's objects, on an instructed clutter lift: the
    sensor, the per-finger anchors from FK of the noisy joints and the byte maps' float
    preprocessing. The policy reads ``sharpa_tactile_deform`` and
    ``sharpa_tactile_anchor_xyz``, and the robot's TacMap bytes enter the policy process raw."""

    def __init__(self, env: DexProgramEnv, obs: RoleObs) -> None:
        super().__init__(env, obs)
        cfg = env.cfg
        rig = active_hand(env.profile.cfg).tactile
        if rig is None:
            raise ValueError(
                f"{type(self).__name__}: cell {env.profile.cfg.name!r} records no tactile rig"
            )
        tactile = cfg.tactile
        delay_steps, delay_fraction = tuple(tactile.delay_steps), tuple(tactile.delay_fraction)
        lane_fractions = (tuple(tactile.finger_delay_fraction),) * len(rig.finger_order)
        if ring_capacity("env.tactile", delay_steps, delay_fraction, lane_fractions):
            raise ValueError(
                f"{type(self).__name__} wires no delay ring on its tactile maps; env.tactile "
                f"states delay_steps={delay_steps}, delay_fraction={delay_fraction}, "
                f"finger_delay_fraction={tuple(tactile.finger_delay_fraction)}"
            )
        self.sharpa_tactile = ClutterTactileSourceNodeCfg.for_rig(
            rig,
            robot_prim_name=cfg.robot_cfg.prim_path.removeprefix(ENV_PREFIX),
            resolution_step=tactile.resolution_step,
            target_mesh_prim_expr=OBJECTS_ROOT_TEMPLATE.format(".*"),
            contact_threshold_uint8=TACTILE_CONTACT_THRESHOLD_UINT8,
        ).make(
            env,
            object_root_pos=self.obj.all_object_root_pos,
            object_root_quat=self.obj.all_object_root_quat,
            object_source=self.obj,
        )
        # The anchors tell the policy where each finger's map is, from the joints it senses.
        self.tactile_anchor_fk = FKBodyPoseNodeCfg(link_names=tuple(rig.anchor_link_names)).make(
            joint_pos=self.noise_q.out
        )
        self.tactile_anchor = TactileAnchorNodeCfg(finger_order=tuple(rig.finger_order)).make(
            pos=self.tactile_anchor_fk.pos, quat=self.tactile_anchor_fk.quat
        )
        self.tactile_preproc = TactilePreprocNodeCfg(
            blur=rig.blur, resolution_step=tactile.resolution_step
        ).make(deform_raw=self.sharpa_tactile.sharpa_tactile_deform_raw)
        self._driver_finger_order = tuple(rig.driver_finger_order)

    def tactile_record(self) -> TactileRecord:
        """The trained maps' sensor facts, which the robot's TacMap stream must reproduce."""
        cfg = self.sharpa_tactile.cfg
        return TactileRecord(
            version=TACTILE_RECORD_VERSION,
            port=PORT.TACTILE_DEFORM_RAW,
            finger_order=list(cfg.finger_order),
            driver_finger_order=list(self._driver_finger_order),
            anchor_link_names=list(self.tactile_anchor_fk.cfg.link_names),
            blur=cfg.blur,
            resolution_step=cfg.resolution_step,
        )

    def policy_inputs(self) -> dict[str, Ref | Frozen | Commanded]:
        return {
            **super().policy_inputs(),
            # device: the hand's TacMap bytes
            PORT.TACTILE_DEFORM_RAW: self.sharpa_tactile.sharpa_tactile_deform_raw,
        }

    def policy_outputs(self) -> dict[str, Ref]:
        return {
            **super().policy_outputs(),
            PORT.TACTILE_DEFORM: self.tactile_preproc.sharpa_tactile_deform,
            PORT.TACTILE_ANCHOR_XYZ: self.tactile_anchor.sharpa_tactile_anchor_xyz,
        }

    def observation_channels(self) -> dict[str, tuple[object, str]]:
        return {
            **super().observation_channels(),
            "sharpa_tactile_deform": (self.tactile_preproc, "sharpa_tactile_deform"),
            "sharpa_tactile_anchor_xyz": (self.tactile_anchor, "sharpa_tactile_anchor_xyz"),
        }
