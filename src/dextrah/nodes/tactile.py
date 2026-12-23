"""Tactile sensing: the Sharpa TacMap source, its per-finger anchors and the
policy preprocessing of its byte maps.

- ``SharpaTactileSourceNode`` — the TacMap sensors of one robot cell's tactile
  rig (``RobotCellCfg.tactile``, a ``TactileRigCfg``): one ray-cast sensor per
  finger elastomer against the manipulated object's mesh, published as the
  unblurred byte maps ``sharpa_tactile_deform_raw`` (N, F, H, W) uint8 in
  ``finger_order`` and the per-finger max, mean and contact flag of the blurred
  maps. The sensor itself is the repository's ``src/dextrah/tacmap_sensor``
  adapter, built with its blur off.
- ``TactileAnchorNode`` — position and normalized-quaternion rot6d from wired
  ``FKBodyPoseNode`` outputs for the rig's ``anchor_link_names``. Reuses FK
  instead of running a duplicate.
  Unknown links are refused by FK at construction rather than a bare KeyError.
- ``TactilePreprocNode`` — the sensor's Gaussian blur on the byte maps when the
  rig blurs, then float32 divided by 255. Invalid shape/dtype is refused on
  first compute; the anchor's pose dimensions are also checked
  on first compute.

The blur sits in the policy's preprocessing, as ``ImagePreprocNode``'s flip does,
so the robot's TacMap stream carries the subsampled taxels unblurred and the
deployed policy blurs them exactly as training did. Blurring is per frame and
per finger, so it commutes with the delay ring's per-finger lanes. The
per-finger summaries stay the blurred maps' (the aux labels are unchanged).

The CPU tests exercise the node contracts; the GPU test runs the real ray cast.
Construction and reset contracts:

- the sensor's target mesh is posed from the wired object root pose
  (``object_root_pos`` / ``object_root_quat``, the object source's copies of
  ``root_pos_w`` / ``root_quat_w``). The sensors must stay lazily updated (Isaac
  Lab's ``lazy_sensor_update``, on by default): an eager scene update would read
  the pose outside this node's stage, which the engine refuses in words.
- ``reset(env_ids)`` publishes the current reading for every env and zeros the
  channels of the reset envs (the ``ContactSensorSourceNode`` shape). The first
  sensor read after a reset ray-casts from the pre-reset fingertip poses
  (articulation links move on the next physics step) against the post-reset
  object, so reset envs publish zero tactile channels on that step.
- construction refuses a ``finger_order`` and ``finger_bodies`` naming different
  fingers, a finger with no TacMap map
  file, a finger body that is not a link of the profile's kinematic model
  (its USD, else its URDF; the RS USD bodies carry the URDF link names), a
  ``resolution_step`` that is not a
  positive int, a non-finite sensor-model
  value, a ``max_distance``, ``cpd_max_dist``, ``correction_scale``,
  ``pattern_resolution`` or ``pattern_size`` entry that is not positive, a mount
  rotation that is not a unit quaternion and a target
  expression
  without the per-env regex ``/World/envs/env_.*/`` (it would bind one prim or
  every env's at once, and the per-env mesh table comes out wrong); the sensor
  paths are the node's own, built under that regex. Whether the
  target expression resolves to prims is the sensor's check at sim start
  (``find_matching_prims``).
- ``resolution_step``, ``target_mesh_prim_expr`` and ``contact_threshold_uint8``
  have no default. The sensor-model values are required cfg fields stated by
  the robot cell. The map files live under ``assets/rizon_sharpa/tactile/maps``.

Quaternions are xyzw (Isaac Lab 3.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.assets.tree_paths import RIZON_SHARPA_TACTILE_TREE, tree_file
from dextrah.geometry.transforms import quat_xyzw_to_rot6d
from dextrah.nodes.scene.object_geometry import check_unit_quat
from dextrah.nodes.scene.sim_io import resolve_sim_io
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import ComputeNode, IdempotentPrivilegedNode
from dextrah.tacmap_sensor.torch_jit_utils import tacmap_blur, tacmap_blur_kernel

if TYPE_CHECKING:
    from typing import Self  # Python 3.11's; the robot path also runs on 3.10

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.robots.cell import TactileRigCfg
    from dextrah.tacmap_sensor.sharpa_tacmap import SharpaTacmap
    from dextrah.tacmap_sensor.sharpa_tacmap_cfg import SharpaTacmapCfg

_ENV_PREFIX = "/World/envs/env_.*/"

# The thumb has its own map, the four fingers share one; the files sit in the
# rizon_sharpa_tactile tree
_MAP_DIR = "tactile/maps"
_THUMB_MAPS = ("tactileSensor_map_TH_point.npy", "tactileSensor_map_TH_normal.npy")
_FINGER_MAPS = ("tactileSensor_map_4F_point_origin.npy", "tactileSensor_map_4F_normal_origin.npy")
_MAP_FILES = {
    "thumb": _THUMB_MAPS,
    **dict.fromkeys(("index", "middle", "ring", "pinky"), _FINGER_MAPS),
}

_CHANNELS = (
    "sharpa_tactile_deform_raw",
    "sharpa_tactile_deform_max",
    "sharpa_tactile_deform_mean",
    "sharpa_tactile_contact",
)


def _check_env_path(cfg_name: str, field: str, path: str) -> None:
    if not path.startswith(_ENV_PREFIX):
        raise ValueError(
            f"{cfg_name}.{field}: tactile paths are per env and must start with {_ENV_PREFIX!r}; got {path!r}"
        )


def _check_finite(cfg: NodeCfg, field: str, *, positive: bool) -> None:
    """Every entry of ``cfg.field`` (a number or a tuple) is finite, and positive when
    ``positive``, or a ValueError names it. Finiteness comes first: a NaN quaternion
    passes a norm check."""
    value = getattr(cfg, field)
    values = value if isinstance(value, tuple) else (value,)
    if not all(math.isfinite(float(v)) and (not positive or v > 0) for v in values):
        kind = "positive finite" if positive else "finite"
        raise ValueError(f"{type(cfg).__name__}.{field} must be {kind}; got {value!r}")


def blur_maps(maps: torch.Tensor, blur: tuple[torch.Tensor, int] | None) -> torch.Tensor:
    """(N, F, H, W) uint8 maps through the TacMap sensor's Gaussian, all N*F maps in one conv;
    each map's bytes equal its finger sensor's own blur. ``blur``
    is ``tacmap_blur_kernel``'s result, None (no kernel at this step) returning the maps."""
    if blur is None:
        return maps
    kernel, padding = blur
    n, fingers, height, width = maps.shape
    blurred = tacmap_blur(maps.reshape(n * fingers, height, width), kernel, padding)
    return blurred.reshape(n, fingers, height, width)


def _rig_blur(blur: bool, resolution_step: int, device: str) -> tuple[torch.Tensor, int] | None:
    """The sensor's blur kernel at ``resolution_step``, built on ``device`` (a kernel built
    elsewhere is not bitwise the device's own), or None when the rig does not blur."""
    return tacmap_blur_kernel(resolution_step, device=device) if blur else None


def _body_path(cfg: SharpaTactileSourceNodeCfg, finger: str) -> str:
    """One finger's sensor prim: its elastomer body under the robot."""
    return f"{_ENV_PREFIX}{cfg.robot_prim_name}/{cfg.finger_bodies[finger]}"


class TactileSim(Protocol):
    """The simulator side of ``SharpaTactileSourceNode``: ``read_sim`` at reset
    (before the node zeroes the reset rows) and at refresh. It serves the node
    it is given."""

    def read_sim(self, node: SharpaTactileSourceNode) -> None:
        """One read of every finger's sensor into the node's published channels."""


class IsaacTacmapSensor:
    """``TactileSim``'s default: the node's own read of its TacMap sensors."""

    def read_sim(self, node: SharpaTactileSourceNode) -> None:
        node._read_channels()


# PhysX only (resolve_sim_io refuses Newton at build, naming the node): the TacMap
# sensor is isaaclab_isaacsim's RayCaster.
TACTILE_SIMS = {PhysicsBackend.PHYSX: IsaacTacmapSensor}


class _WiredRootPose:
    """What a TacMap sensor reads as its bound target object's
    ``data.root_pos_w`` / ``data.root_quat_w``: the node's wired object root
    pose, resolved inside the node's stage."""

    def __init__(self, node: SharpaTactileSourceNode) -> None:
        self._node = node

    @property
    def data(self) -> _WiredRootPose:
        return self

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._node.object_root_pos

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self._node.object_root_quat


class SharpaTactileSourceNode(IdempotentPrivilegedNode):
    """Per-finger TacMap deformation maps from one ray-cast sensor per finger
    elastomer.

    ``setup_scene`` builds one ``SharpaTacmapCfg`` per finger under the scene keys
    ``sharpa_tactile_<finger>``; ``reset`` publishes the current reading and zeros
    the reset envs. The sensor read goes through ``sim_io`` (a
    ``TactileSim``; None = ``IsaacTacmapSensor``). The rig is the cell's
    ``TactileRigCfg``: ``finger_bodies``, ``finger_order`` and ``blur`` are its
    fields; its ``anchor_link_names`` feed the anchors, not this node. The
    sensors are built with their blur off; ``blur`` applies the Gaussian to the summaries, and
    ``TactilePreprocNode`` to the policy's maps.

    Inputs: ``object_root_pos`` (N, 3) and ``object_root_quat`` (N, 4) xyzw —
    the world root pose of the object whose mesh ``target_mesh_prim_expr``
    names.

    Outputs, in ``finger_order`` (F fingers, H = W = ceil(240 / step): 60 at
    step 4, 120 at step 2): ``sharpa_tactile_deform_raw`` (N, F, H, W) uint8,
    the sensor's unblurred byte maps; ``sharpa_tactile_deform_max`` and
    ``sharpa_tactile_deform_mean`` (N, F), the blurred maps' byte max and
    mean / 255; ``sharpa_tactile_contact`` (N, F), 1.0 where that byte max
    reaches ``contact_threshold_uint8``.
    """

    post_clone_setup = False  # sensors bind regex paths; views resolve at sim.reset

    def __init__(
        self,
        cfg: SharpaTactileSourceNodeCfg,
        env: DexProgramEnv,
        *,
        object_root_pos: Ref,
        object_root_quat: Ref,
        sim_io: TactileSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(type(self).__name__, sim_io, TactileSim, TACTILE_SIMS, env)
        name = type(cfg).__name__
        order = tuple(cfg.finger_order)
        links = self.profile.get_kinematics(self.info.num_envs, self.info.device)[0].link_index_map
        missing = {f: cfg.finger_bodies[f] for f in order if cfg.finger_bodies[f] not in links}
        if missing:
            raise ValueError(
                f"{name}.finger_bodies: {missing} is not a link of the profile's kinematic model "
                f"(its USD, else its URDF); "
                f"its links are {sorted(links)}"
            )

        self.env = env
        self.object_root_pos = object_root_pos
        self.object_root_quat = object_root_quat
        for channel in _CHANNELS:
            setattr(self, channel, OutTensor())
        self._sensors: list[Any] = []
        self._setup_done = False

    # ── scene ──────────────────────────────────────────────────────────────

    def setup_scene(self) -> None:
        """Create one TacMap sensor per finger (pre-clone; Isaac Lab expands the env regex)."""
        from isaaclab.sensors.ray_caster import patterns

        cfg = self.cfg
        sensor_cfg_type = self._sensor_cfg_type()
        self._sensors = []
        for finger in cfg.finger_order:
            points, normals = (
                str(tree_file(RIZON_SHARPA_TACTILE_TREE, f"{_MAP_DIR}/{f}"))
                for f in _MAP_FILES[finger]
            )
            sensor_cfg = sensor_cfg_type(
                prim_path=_body_path(cfg, finger),
                mesh_prim_paths=[cfg.target_mesh_prim_expr],
                update_period=0.0,
                pattern_cfg=patterns.GridPatternCfg(
                    resolution=cfg.pattern_resolution, size=cfg.pattern_size
                ),
                offset=sensor_cfg_type.OffsetCfg(pos=cfg.offset_pos, rot=cfg.offset_rot_xyzw),
                data_types=["distance_along_normal"],
                points_npy=points,
                normals_npy=normals,
                resolution_step=cfg.resolution_step,
                max_distance=cfg.max_distance,
                cpd_max_dist=cfg.cpd_max_dist,
                correction_scale=cfg.correction_scale,
                pts_offsets=cfg.pts_offsets,
                blur=False,
                debug_vis=False,
            )
            sensor = sensor_cfg.class_type(sensor_cfg)
            self._sensors.append(sensor)
            self.env.scene.sensors[f"sharpa_tactile_{finger}"] = sensor

    def _sensor_cfg_type(self) -> type[SharpaTacmapCfg]:
        """The cfg of each finger's sensor, whose ``class_type`` is the sensor. A subclass
        whose target is not one object's mesh names its own here and binds it in
        ``_bind_target``."""
        from dextrah.tacmap_sensor.sharpa_tacmap_cfg import SharpaTacmapCfg

        return SharpaTacmapCfg

    def _bind_target(self, sensor: SharpaTacmap) -> None:
        """Give a sensor the poses of what its rays are cast against: the wired object root
        pose."""
        sensor.bind_target_object(_WiredRootPose(self))

    # ── buffers ────────────────────────────────────────────────────────────

    def _ensure_setup(self) -> None:
        """First-reset binding and allocation: every sensor's target is the wired
        object root pose, and every finger's map has one shape."""
        if self._setup_done:
            return
        for sensor in self._sensors:
            self._bind_target(sensor)
        shapes = [
            (finger, sensor.map_height, sensor.map_width)
            for finger, sensor in zip(self.cfg.finger_order, self._sensors, strict=True)
        ]
        if len({(h, w) for _, h, w in shapes}) != 1:
            raise RuntimeError(f"Sharpa TacMap finger map shapes must match, got {shapes}.")
        n, f, h, w = self.info.num_envs, len(shapes), shapes[0][1], shapes[0][2]
        device = self.info.device
        self.sharpa_tactile_deform_raw = torch.zeros(n, f, h, w, device=device, dtype=torch.uint8)
        self.sharpa_tactile_deform_max = torch.zeros(n, f, device=device)
        self.sharpa_tactile_deform_mean = torch.zeros(n, f, device=device)
        self.sharpa_tactile_contact = torch.zeros(n, f, device=device)
        self._blur = _rig_blur(self.cfg.blur, self.cfg.resolution_step, device)
        self._setup_done = True

    # ── stages ─────────────────────────────────────────────────────────────

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Publish the current reading for every env, then zero the reset rows.
        A completed reset cancels the tick's pending refresh for the whole node
        (``refresh_after_reset`` is off), so the read keeps every untouched env
        on its post-step maps; the reset rows are zeroed because their read
        ray-casts from the pre-reset fingertip poses (declared in the module
        docstring)."""
        self._ensure_setup()
        self._sim_io.read_sim(self)
        ids = slice(None) if env_ids is None else env_ids
        for channel in _CHANNELS:
            getattr(self, channel)[ids] = 0

    def refresh(self) -> None:
        self._ensure_setup()
        self._sim_io.read_sim(self)

    def _read_channels(self) -> None:
        """One read of every sensor into the published channels."""
        n = self.info.num_envs
        deform = torch.stack(
            [
                sensor.data.output["distance_along_normal"].reshape(
                    n, sensor.map_height, sensor.map_width
                )
                for sensor in self._sensors
            ],
            dim=1,
        )
        # The summaries are aux labels of this step's contact; the policy's blurred maps leave
        # the delay ring later, so TactilePreprocNode's output cannot stand in for them.
        deform_f = blur_maps(deform, self._blur).float()
        deform_max_raw = deform_f.amax(dim=(2, 3))
        self.sharpa_tactile_deform_raw = deform
        self.sharpa_tactile_deform_max = deform_max_raw / 255.0
        self.sharpa_tactile_deform_mean = deform_f.mean(dim=(2, 3)) / 255.0
        self.sharpa_tactile_contact = (
            deform_max_raw >= float(self.cfg.contact_threshold_uint8)
        ).float()


@dataclass(kw_only=True)
class SharpaTactileSourceNodeCfg(NodeCfg):
    class_type = SharpaTactileSourceNode
    finger_bodies: dict[str, str]  # the cell's tactile.finger_bodies
    finger_order: tuple[str, ...]  # the cell's tactile.finger_order
    blur: bool  # the cell's tactile.blur
    max_distance: float
    cpd_max_dist: float
    correction_scale: float
    pts_offsets: float
    offset_pos: tuple[float, float, float]
    offset_rot_xyzw: tuple[float, float, float, float]
    pattern_resolution: float
    pattern_size: tuple[float, float]
    robot_prim_name: str  # the articulation's entity_name
    resolution_step: int  # map stride
    target_mesh_prim_expr: str  # the object's mesh prim regex
    contact_threshold_uint8: float  # byte max that counts as contact

    @classmethod
    def for_rig(
        cls,
        rig: TactileRigCfg,
        *,
        robot_prim_name: str,
        resolution_step: int,
        target_mesh_prim_expr: str,
        contact_threshold_uint8: float,
    ) -> Self:
        """The source of a cell's tactile rig: the rig's bodies, finger order and sensor
        model, with what the task states."""
        return cls(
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
            robot_prim_name=robot_prim_name,
            resolution_step=resolution_step,
            target_mesh_prim_expr=target_mesh_prim_expr,
            contact_threshold_uint8=contact_threshold_uint8,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        order = tuple(self.finger_order)
        if not order or len(set(order)) != len(order):
            raise ValueError(f"{name}.finger_order must name each finger once; got {order}")
        if set(order) != set(self.finger_bodies):
            raise ValueError(
                f"{name}: finger_order and finger_bodies name different fingers — "
                f"without a body: {sorted(set(order) - set(self.finger_bodies))}, "
                f"not in the order: {sorted(set(self.finger_bodies) - set(order))}"
            )
        unmapped = [finger for finger in order if finger not in _MAP_FILES]
        if unmapped:
            raise ValueError(
                f"{name}.finger_order: no TacMap map for finger(s) {unmapped}; the maps cover {sorted(_MAP_FILES)}"
            )
        step = self.resolution_step
        if isinstance(step, bool) or not isinstance(step, int) or step <= 0:
            raise ValueError(f"{name}.resolution_step must be a positive int; got {step!r}")
        _check_env_path(name, "target_mesh_prim_expr", self.target_mesh_prim_expr)
        for field in ("pts_offsets", "offset_pos", "offset_rot_xyzw"):
            _check_finite(self, field, positive=False)
        for field in (
            "max_distance",
            "cpd_max_dist",
            "correction_scale",
            "pattern_resolution",
            "pattern_size",
        ):
            _check_finite(self, field, positive=True)
        check_unit_quat(self, "offset_rot_xyzw")


# --- anchors and preprocessing ---


class TactileAnchorNode(ComputeNode):
    """FK poses in rig finger order → xyz (N, F, 3) and xyz ++ rot6d (N, F, 9).

    Pass ``FKBodyPoseNode.pos`` and ``quat`` with that node's
    ``link_names`` set to the rig's ``anchor_link_names``. Positions retain
    FK's robot-base frame in metres; quaternions are xyzw. FK refuses an unknown
    link at construction. Input dimensions are checked
    at first compute, when the wired tensors are available.
    """

    def __init__(self, cfg: TactileAnchorNodeCfg, *, pos: Ref, quat: Ref) -> None:
        self.pos = pos
        self.quat = quat
        self.sharpa_tactile_anchor_xyz = OutTensor()
        self.sharpa_tactile_anchor_pose6d = OutTensor()

    def compute(self) -> None:
        pos, quat = self.pos, self.quat
        n, f = self.info.num_envs, len(self.cfg.finger_order)
        if pos.shape != (n, f, 3) or quat.shape != (n, f, 4):
            raise ValueError(
                f"TactileAnchorNode: poses must match finger_order ({f} fingers): "
                f"expected {(n, f, 3)} and {(n, f, 4)}, got {tuple(pos.shape)} and {tuple(quat.shape)}"
            )
        self.sharpa_tactile_anchor_xyz = pos
        self.sharpa_tactile_anchor_pose6d = torch.cat((pos, quat_xyzw_to_rot6d(quat)), dim=-1)


@dataclass(kw_only=True)
class TactileAnchorNodeCfg(NodeCfg):
    class_type = TactileAnchorNode
    finger_order: tuple[str, ...]  # the cell's tactile.finger_order

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.finger_order or len(set(self.finger_order)) != len(self.finger_order):
            raise ValueError("TactileAnchorNodeCfg.finger_order must name each finger once")


class TactilePreprocNode(ComputeNode):
    """TacMap uint8 (N, F, H, W) → the sensor's blur when ``blur`` → float32 [0, 1], with the
    same shape.

    The Gaussian kernel for ``resolution_step`` is built on this node's device.
    A wrong shape or dtype is refused at first compute; this node has no simulator
    dependency and runs identically in the deployed graph.
    """

    def __init__(self, cfg: TactilePreprocNodeCfg, *, deform_raw: Ref) -> None:
        self.deform_raw = deform_raw
        self.sharpa_tactile_deform = OutTensor()
        self._blur = _rig_blur(cfg.blur, cfg.resolution_step, self.info.device)

    def compute(self) -> None:
        raw = self.deform_raw
        if raw.ndim != 4 or raw.dtype != torch.uint8:
            raise ValueError(
                f"TactilePreprocNode: expected (N, fingers, H, W) uint8 TacMap bytes, "
                f"got shape {tuple(raw.shape)} and dtype {raw.dtype}"
            )
        self.sharpa_tactile_deform = blur_maps(raw, self._blur).float() / 255.0


@dataclass(kw_only=True)
class TactilePreprocNodeCfg(NodeCfg):
    class_type = TactilePreprocNode
    blur: bool  # the source's blur (the cell's tactile.blur)
    resolution_step: int  # the source's map stride, which sizes the kernel

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.resolution_step <= 0:
            raise ValueError(
                f"{type(self).__name__}.resolution_step must be a positive int; got {self.resolution_step!r}"
            )
