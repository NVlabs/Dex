"""Fabric integration nodes for the program graph.

``FabricNode`` is THE integrator — a progressive node whose ``step()`` runs
one GlobalFabric eval+integrate (the physics stays monolithic; this is not
the admittance split). The joint targets live downstream in the stateless
``FabricTargetsNode``.

- ``table_transforms`` / ``env_origins`` are RESET-stage inputs (read once,
  when the adapter is created on first reset). Declaring them compute-stage
  causes phantom recomputes; here the stage typing falls out of where the
  read happens.
- ``arm_speed_scale`` / ``hand_speed_scale`` are reset-stage inputs: ADR
  updates them before fabric reset, and deployment freezes them per run.
  The adapter receives a scalar cap as a host float held until the next reset,
  and a per-env ``(N,)`` cap as the device buffer itself, which it pushes every
  eager tick (a carry restores that buffer in place).
- ``self._fabric`` may be injected before the first reset (a plain
  attribute), which is how the CPU tests exercise the state plumbing
  without fabrics-sim; ``_create_fabric`` otherwise builds the
  GlobalFabricAdapter on first reset, when the world inputs are readable.
- Timing is the GlobalFabric curve clock
  (``dextrah.fabric.timing``): each policy period advances
  ``time_dilation`` periods of curve time in ``decimation`` integrations of
  ``dt`` <= ``max_step_dt``; ``global_fabric_timing`` derives the five fields
  from the policy period, and the dilation, not the count, scales the
  velocity caps and the velocity targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.fabric.timing import (
    GLOBAL_FABRIC_DT_S,
    GLOBAL_FABRIC_TIME_DILATION,
    derive_fabric_timing,
    positive_finite,
    validate_fabric_timing,
)
from dextrah.fabric.world import CameraCollisionSpecs
from dextrah.program.bases import (
    ComputeNode,
    ProgressiveComputeNode,
)

# ── host-owned fabric-adapter cache ─────────────────────────────────────
# The adapter (warp streams, newton robot model, captured CUDA graph) is
# env-spec-determined for a fixed robot/world — behavior swaps should HIT.
# Keyed on the RESOLVED ctor inputs (post-defaults);
# stage tensors (table pose, env origins) enter by content fingerprint.
# pop-on-hit: an adapter is owned by exactly one live graph at a time;
# detach() parks it back. Size stays ~1 per env-spec in practice.
_ADAPTER_CACHE: dict[str, "GlobalFabricAdapter"] = {}


def _is_scalar_cap(name: str, value: torch.Tensor, num_envs: int) -> bool:
    """Whether a speed cap is a scalar (else it is one value per env); any other shape raises."""
    if value.numel() == 1 and value.ndim <= 1:
        return True
    if tuple(value.shape) != (num_envs,):
        raise ValueError(
            f"FabricNode: {name} must be a scalar or one value per env ({num_envs},), got {tuple(value.shape)}"
        )
    return False


def _tensor_fingerprint(t: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


if TYPE_CHECKING:
    from dextrah.fabric.adapter import GlobalFabricAdapter, HandPCAConfig
    from dextrah.fabric.world import FabricCollisionDebugState, FabricWorld
    from dextrah.robots.base import RobotProfile


def global_fabric_timing(policy_period: float) -> dict[str, float | int]:
    """The five ``FabricNodeCfg`` timing fields, one derived fact.

    Args:
        policy_period: seconds between policy actions (``sim.dt * decimation``).

    Returns:
        ``dt`` (s) and ``decimation`` (integrations per policy period), derived
        so that ``decimation * dt`` covers ``time_dilation * policy_period`` of
        curve time in steps of at most ``max_step_dt`` (s); ``time_dilation``
        and ``max_step_dt`` are the shared GlobalFabric constants, and
        ``integration_period`` is ``policy_period``. 1/60 s gives 2 steps of
        1/60 s, 1/30 s gives 4 and 1/15 s gives 8.
    """
    timing = derive_fabric_timing(policy_period, GLOBAL_FABRIC_TIME_DILATION, GLOBAL_FABRIC_DT_S)
    return dict(
        dt=timing.dt,
        decimation=timing.steps,
        time_dilation=GLOBAL_FABRIC_TIME_DILATION,
        integration_period=policy_period,
        max_step_dt=GLOBAL_FABRIC_DT_S,
    )


def build_fabric_world_dict(
    cfg: FabricNodeCfg,
    profile: RobotProfile,
    table_transforms: torch.Tensor,
    env_origins: torch.Tensor,
) -> FabricWorld:
    """The collision world the fabric enforces, from a cfg carrying
    ``world_name`` / ``table_height_delta`` / ``camera_collisions``
    (``FabricNodeCfg``) and the reset-stage table
    poses. The shared path applies make_kuka_walls_one_sided
    (+ camera collision config), and a private copy drifts (two-sided walls
    produce systematically different repulsion, fabric_qdd)."""
    from dextrah.fabric.world import build_fabric_world

    return build_fabric_world(
        world_name=cfg.world_name,
        table_transforms=table_transforms,
        env_origins=env_origins,
        robot_base_pos=tuple(profile.cfg.robot_base_pos),
        table_height_delta=cfg.table_height_delta,
        # repulsion geometry around the camera mounts when the task
        # carries a rig (None otherwise)
        camera_collisions=cfg.camera_collisions,
    )


class FabricNode(ProgressiveComputeNode):
    def __init__(
        self,
        cfg: FabricNodeCfg,
        *,
        arm_targets: list[Ref],
        hand_targets: list[Ref],
        damping: Ref,
        arm_speed_scale: Ref,
        hand_speed_scale: Ref,
        seed_from: Ref,
        table_transforms: Ref,
        env_origins: Ref,
        arm_home_targets: list[Ref] | None = None,
    ) -> None:
        self.arm_targets = arm_targets  # lists, one per arm
        self.hand_targets = hand_targets
        # cspace HOME targets (return-to-ready): when wired, the tick fills
        # the arm cspace attractor targets EVERY step alongside the pose
        # targets — both copies live in the recording; the fabric's toggle
        # tensors select which attractor acts (set_arm_action_mode)
        self.arm_home_targets = arm_home_targets
        self.damping = damping
        self.arm_speed_scale = arm_speed_scale
        self.hand_speed_scale = hand_speed_scale
        self.seed_from = seed_from  # reset-stage: seeds fabric_q
        self.table_transforms = table_transforms  # reset-stage: world dict
        self.env_origins = env_origins
        num_envs = self.info.num_envs
        num_joints = self.profile.num_joints
        self.fabric_q = OutTensor(shape=(num_envs, num_joints))
        self.fabric_qd = OutTensor(shape=(num_envs, num_joints))
        self.fabric_qdd = OutTensor(shape=(num_envs, num_joints))
        self._fabric = None  # adapter; injectable for tests
        self._adapter_key = None  # cache key; None until reset() resolves one

    def set_arm_action_mode(self, mode: str) -> None:
        """Deploy-side mode-transition hook: flip the arm attractors
        between pose control and cspace (return-to-ready). Host-side
        toggle writes — replay-visible, never inside the tick."""
        if self._fabric is None:
            raise RuntimeError("fabric adapter not built yet")
        self._fabric.set_arm_action_mode(mode)

    @property
    def fabric_adapter(self) -> GlobalFabricAdapter:
        """The fabric adapter the first reset builds, for a viewer or probe that reads it.

        It exposes the collision world as `world_model` and the collision debug getters. The node
        still owns the adapter's reset and step.

        Raises:
            RuntimeError: If the first reset has not built the adapter yet.
        """
        if self._fabric is None:
            raise RuntimeError("fabric adapter not built yet")
        return self._fabric

    # ── adapter construction (first reset) ──────────────────────────────

    def _build_world_dict(self) -> FabricWorld:
        return build_fabric_world_dict(
            self.cfg, self.profile, self.table_transforms, self.env_origins
        )

    def _build_hand_pca_configs(self) -> dict[str, HandPCAConfig] | None:
        if self.cfg.hand_pca_eigenvectors is None:
            return None
        import importlib.resources

        import yaml

        from dextrah.fabric.adapter import HandPCAConfig

        device = self.info.device
        eigenvectors = torch.tensor(
            self.cfg.hand_pca_eigenvectors, device=device, dtype=torch.float32
        )
        offset = torch.zeros(eigenvectors.shape[1], device=device)
        for idx, val in self.cfg.hand_pca_offset or []:
            offset[idx] = val
        config_path = (
            importlib.resources.files("fabrics_sim")
            / "robot_configs"
            / (self.cfg.robot_config + ".yaml")
        )
        with open(str(config_path), "r") as f:
            robot_yaml = yaml.safe_load(f)
        hand_names = [
            bp["name"] for bp in robot_yaml["robot"]["body_parts"] if bp["type"] == "hand"
        ]
        return {
            name: HandPCAConfig(eigenvectors=eigenvectors, offset=offset) for name in hand_names
        }

    def _create_fabric(self) -> GlobalFabricAdapter:
        from dextrah.fabric.build import build_global_fabric_adapter

        return build_global_fabric_adapter(
            robot_config=self.cfg.robot_config,
            num_envs=self.info.num_envs,
            action_mode=self.profile.cfg.action_mode,
            dt=self.cfg.dt,
            decimation=self.cfg.decimation,
            world_dict=self._build_world_dict(),
            device=self.info.device,
            eager=self.cfg.eager,
            inverse_impl=self.cfg.inverse_impl,
            hand_pca_configs=self._build_hand_pca_configs(),
            time_dilation=self.cfg.time_dilation,
        )

    # ── collision-debug view (Viser) ─────────────────────────────────────

    def collision_debug_state(
        self,
        obstacle_transforms: dict[str, torch.Tensor],
    ) -> FabricCollisionDebugState:
        """Collision state from the most recent fabric evaluation.

        Args:
            obstacle_transforms: live camera-mount transforms keyed by
                collision object name (the camera node produces them; this
                node only consumes the derived collision specs), empty for
                camera-less tasks.
        """
        if self._fabric is None:
            raise RuntimeError(
                "collision state requested before the first reset built the fabric adapter"
            )
        positions, signed_distances = self._fabric.get_collision_debug_state()
        return {
            "sphere_positions": positions,
            "sphere_radii": self._fabric.get_collision_sphere_radii(),
            "signed_distances": signed_distances,
            "engage_depth": self._fabric.get_collision_engage_depth(),
            "obstacle_transforms": dict(sorted(obstacle_transforms.items())),
        }

    def _adapter_cache_key(self) -> str:
        """Everything _create_fabric consumes, resolved. Reads the
        reset-stage world inputs, so call only where they are readable
        (first reset — same place the adapter is built)."""
        import hashlib
        import json

        cfg = self.cfg
        payload = {
            "robot_config": cfg.robot_config,
            "dt": cfg.dt,
            "decimation": cfg.decimation,
            "time_dilation": cfg.time_dilation,
            "world_name": cfg.world_name,
            "table_height_delta": cfg.table_height_delta,
            "hand_pca_eigenvectors": cfg.hand_pca_eigenvectors,
            "hand_pca_offset": cfg.hand_pca_offset,
            "camera_collisions": cfg.camera_collisions,
            "eager": cfg.eager,
            "inverse_impl": cfg.inverse_impl,
            "action_mode": self.profile.cfg.action_mode,
            "robot_height": self.profile.cfg.robot_base_pos[2],
            "num_envs": self.info.num_envs,
            "device": str(self.info.device),
            "table_transforms": _tensor_fingerprint(self.table_transforms),
            "env_origins": _tensor_fingerprint(self.env_origins),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=repr).encode()
        ).hexdigest()

    # ── lifecycle ────────────────────────────────────────────────────────

    def detach(self) -> None:
        """Swap-out hook (Program.detach): park the fabric adapter in the
        host cache under its resolved-cfg key — the next same-key bind
        reuses it (warp streams, newton model, captured CUDA graph all
        survive; adapter.reset() reseeds state on rebind). An adapter that
        was injected for tests (no key) is simply dropped."""
        key = self._adapter_key
        if self._fabric is not None and key is not None:
            _ADAPTER_CACHE[key] = self._fabric
        self._fabric = None

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self._fabric is None:
            self._adapter_key = self._adapter_cache_key()
            cached = _ADAPTER_CACHE.pop(self._adapter_key, None)
            if cached is not None:
                self._fabric = cached
                print(f"[FabricNode] adapter cache HIT {self._adapter_key[:12]}", flush=True)
            else:
                self._fabric = self._create_fabric()
        # ADR changes the caps during reset. Convert a scalar for the host-only
        # adapter API here so step() never synchronizes it; a per-env vector
        # stays the device buffer the adapter pushes.
        num_envs = self.info.num_envs
        self._fabric.default_arm_speed_scale = (
            float(self.arm_speed_scale)
            if _is_scalar_cap("arm_speed_scale", self.arm_speed_scale, num_envs)
            else self.arm_speed_scale
        )
        self._fabric.default_hand_speed_scale = (
            float(self.hand_speed_scale)
            if _is_scalar_cap("hand_speed_scale", self.hand_speed_scale, num_envs)
            else self.hand_speed_scale
        )
        if env_ids is None:
            env_ids = slice(None)
        seed = self.seed_from
        self.fabric_q[env_ids] = seed[env_ids]
        self.fabric_qd[env_ids] = 0.0
        self.fabric_qdd[env_ids] = 0.0
        self._fabric.reset(seed, env_ids)

    # ── swap-continuity carry: the controller integration state ──────────
    # Without this a hot push routes through reset(None): fabric_q snaps
    # from the commanded trajectory to the MEASURED seed (a jump of the
    # tracking error) with zero velocity feed-forward — a real physical
    # transient (~7 steps of arm sag; held objects dip, marginal grasps
    # drop). Measured across live swaps: lift_reward −15% with ep_len
    # flat = this transient, not measurement. The integration
    # state lives in the node's tensors (the adapter is called with
    # explicit q/qd every step); set_state restores them and re-seeds
    # the adapter's internal buffers at the carried q.

    _CARRY = ("fabric_q", "fabric_qd", "fabric_qdd")

    def get_state(self) -> dict[str, torch.Tensor] | None:
        if self._fabric is None:
            return None  # never ran: nothing to carry
        return {name: getattr(self, name).detach().cpu().clone() for name in self._CARRY}

    def set_state(self, blob: dict[str, torch.Tensor]) -> None:
        missing = set(self._CARRY) - blob.keys()
        if missing:
            raise ValueError(
                f"FabricNode.set_state: the carried state is missing {sorted(missing)}"
            )
        for name in self._CARRY:
            expected = getattr(self, name).shape
            if blob[name].shape != expected:
                raise ValueError(
                    f"FabricNode.set_state: {name} has shape {tuple(blob[name].shape)}, "
                    f"expected {tuple(expected)}"
                )
        device = self.info.device
        for name in self._CARRY:
            getattr(self, name)[:] = blob[name].to(device)
        # reset(None) already built the adapter (the adopt-or-reset stage
        # runs first); re-seed its internal buffers at the carried q
        self._fabric.reset(self.fabric_q, slice(None))

    def step(self) -> None:
        q = self.fabric_q  # own pre-step reads
        qd = self.fabric_qd
        fabric = self._fabric
        fabric.default_damping_gain = self.damping
        home = list(self.arm_home_targets) if self.arm_home_targets is not None else None
        q_new, qd_new = fabric(
            q, qd, list(self.arm_targets), list(self.hand_targets), arm_home_targets=home
        )
        self.fabric_q = q_new
        self.fabric_qd = qd_new
        self.fabric_qdd = fabric.qdd


@dataclass(kw_only=True)
class FabricNodeCfg(NodeCfg):
    class_type = FabricNode
    robot_config: str  # e.g. "kuka_allegro"
    # the curve clock (global_fabric_timing): decimation integrations of dt
    # advance time_dilation * integration_period (the policy period)
    dt: float  # seconds advanced by one fabric integration
    decimation: int  # fabric integrations per policy step
    time_dilation: float  # fabric curve time advanced per second of control time
    integration_period: float  # seconds between policy updates, before time dilation
    max_step_dt: float  # upper bound in seconds for a fabric integration
    world_name: str  # e.g. "kuka_allegro_boxes"
    table_height_delta: float = 0.0  # metres subtracted from the collision table z (base frame)
    hand_pca_eigenvectors: list[list[float]] | None = (
        None  # PCA basis (coefficients, hand joints); None: hand targets are joint positions
    )
    hand_pca_offset: list[tuple[int, float]] | None = (
        None  # sparse (joint index, radians) offsets for the PCA basis
    )
    camera_collisions: CameraCollisionSpecs | None  # resolved obstacles; explicit None adds none
    eager: bool  # run the adapter's per-substep loop raw instead
    # of replaying its private CUDA graph — required
    # under an enclosing whole-region CUDA graph; same kernels, no
    # replay
    inverse_impl: str = "ldu"  # mass-matrix inverse (adapter default; newer
    # fabrics-sim branches name it "ldlt")

    def __post_init__(self) -> None:
        super().__post_init__()
        # a count or dt the curve clock does not derive (a count-only override) fails here
        validate_fabric_timing(
            dt=self.dt,
            steps=self.decimation,
            period=self.integration_period,
            time_dilation=self.time_dilation,
            max_step_dt=self.max_step_dt,
        )


class FabricTargetsNode(ComputeNode):
    """joint_pos_target = fabric_q; joint_vel_target = fabric_qd · time_dilation
    · velocity_target_factor. cfg.time_dilation must match the paired
    FabricNode's."""

    def __init__(
        self, cfg: FabricTargetsNodeCfg, *, fabric_q: Ref, fabric_qd: Ref, vel_factor: Ref
    ) -> None:
        self.fabric_q = fabric_q
        self.fabric_qd = fabric_qd
        self.vel_factor = vel_factor
        self.joint_pos_target = OutTensor()
        self.joint_vel_target = OutTensor()

    def compute(self) -> None:
        self.joint_pos_target = self.fabric_q
        self.joint_vel_target = self.fabric_qd * self.cfg.time_dilation * self.vel_factor


@dataclass(kw_only=True)
class FabricTargetsNodeCfg(NodeCfg):
    class_type = FabricTargetsNode
    time_dilation: float  # must equal the paired FabricNode's

    def __post_init__(self) -> None:
        super().__post_init__()
        # a NaN, infinite or non-positive scale would reach joint_vel_target every tick
        positive_finite(self.time_dilation, "FabricTargetsNodeCfg.time_dilation")
