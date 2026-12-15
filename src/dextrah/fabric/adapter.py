"""Adapter bridging dextrah's FabricNode interface with fabrics-sim's GlobalFabric.

GlobalFabric is a config-driven, robot-agnostic fabric controller. This adapter:
- Translates dextrah's per-arm/per-hand target convention to GlobalFabric's dict-based targets
- Maps dextrah action modes to GlobalFabric action modes
- Handles PCA expansion for hands that use PCA control (e.g. Allegro)
- Integrates the fabric (__call__), replaying a private CUDA graph or launching eagerly
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from dextrah.fabric.timing import GLOBAL_FABRIC_DT_S, positive_finite

# Dextrah action_mode → GlobalFabric action_mode mapping
_ACTION_MODE_MAP = {
    "cspace": "cspace_pos",
    "pose": "arm_pose_other_cspace_pos",
    "pose_pca": "arm_pose_other_cspace_pos",  # PCA expanded to cspace before fabric
}


@dataclass
class HandPCAConfig:
    """PCA configuration for a hand body part.

    When provided, the adapter expands PCA coefficients to joint angles
    before passing to GlobalFabric.
    """

    eigenvectors: torch.Tensor  # (num_pca, num_hand_joints)
    offset: torch.Tensor  # (num_hand_joints,) — e.g. thumb abduction bias


class GlobalFabricAdapter:
    """Adapts GlobalFabric to FabricNode's callable interface.

    The FabricNode expects a callable with signature:
        fabric(q, qd, arm_targets, hand_targets) -> (q_new, qd_new)

    Usage:
        adapter = GlobalFabricAdapter(robot_config="kuka_allegro", ...)
        q_new, qd_new = adapter(q, qd, arm_targets, hand_targets)
    """

    def __init__(
        self,
        robot_config: str,
        num_envs: int,
        action_mode: str,
        dt: float,
        decimation: int = 2,
        world_dict: Optional[dict] = None,
        device: str = "cuda",
        inverse_impl: str = "ldu",
        eager: bool = False,
        hand_pca_configs: Optional[Dict[str, HandPCAConfig]] = None,
        *,
        capture_stream: torch.cuda.Stream | None = None,
        time_dilation: float | None = None,
    ):
        """Create the fabric adapter.

        Args:
            robot_config: Robot config name (e.g. "kuka_allegro", "rizon4s_sharpa").
                Maps to {robot_config}.yaml in fabrics-sim robot_configs/.
            num_envs: Number of parallel environments.
            action_mode: Dextrah action mode ("cspace", "pose", "pose_pca").
            dt: Fabric evaluation timestep.
            decimation: Number of fabric integration steps per control step.
            time_dilation: Curve seconds per physical second; divides velocity caps.
                None preserves the historical decimation-based cap convention.
            world_dict: World geometry for collision avoidance.
            device: Torch device.
            inverse_impl: Captured-path metric inverse implementation passed to
                GlobalFabric ("ldu", "cholesky", or "gauss_jordan").
            eager: Run ``__call__`` as an eager per-substep loop instead
                of replaying the adapter's private CUDA graph — a graph
                cannot be replayed while an enclosing capture is recording,
                so a caller capturing a whole control tick needs the same
                kernels launched eagerly (they are ``graph_capturable`` —
                capture-state-independent).
            hand_pca_configs: Optional dict mapping hand body part name to PCA config.
                When provided for a hand, that hand's targets are PCA coefficients
                that get expanded to joint angles before passing to GlobalFabric.
            capture_stream: Optional non-default stream for the private
                graph. Omission keeps an independent stream. Callers sharing one
                must order graph replays because BLAS workspace can be shared.
        """
        from fabrics_sim.fabrics.global_fabric import GlobalFabric
        from fabrics_sim.utils.utils import initialize_warp
        from fabrics_sim.utils.warp_compat import HAS_NEWTON
        from fabrics_sim.worlds.world_mesh_model import WorldMeshesModel

        if capture_stream is not None and eager:
            raise ValueError("capture_stream requires the private graph; eager has none")

        if time_dilation is not None:
            positive_finite(time_dilation, "time_dilation")
            if positive_finite(dt, "Fabric timestep") > GLOBAL_FABRIC_DT_S:
                raise ValueError("Fabric timestep must not exceed 1/60 s")
        self.num_envs = num_envs
        self.dt = dt
        self.device = device
        self.decimation = decimation
        device_obj = torch.device(device)
        if device_obj.type != "cuda":
            raise ValueError(
                "GlobalFabricAdapter requires a CUDA device "
                "— the integration kernels are captured (by the adapter's "
                "private graph or an enclosing whole-tick capture); got "
                f"{device!r}."
            )
        self.eager = eager
        self._action_mode = action_mode
        self._hand_pca_configs = hand_pca_configs or {}

        # Map dextrah action mode to GlobalFabric mode
        if action_mode not in _ACTION_MODE_MAP:
            raise ValueError(
                f"Unknown action_mode: {action_mode!r}. "
                f"Expected one of {list(_ACTION_MODE_MAP.keys())}."
            )
        self._fabric_action_mode = _ACTION_MODE_MAP[action_mode]

        # Initialize warp
        warp_cache_dir = str(device_obj.index) if device_obj.index is not None else "0"
        initialize_warp(warp_cache_dir)

        # Create world model for collision avoidance
        max_objects_per_env = 20
        if world_dict is None:
            world_dict = {}
        self.world_model = WorldMeshesModel(
            batch_size=num_envs,
            max_objects_per_env=max_objects_per_env,
            device=device,
            world_dict=world_dict,
        )
        (
            object_ids,
            object_indicator,
            object_transforms,
            object_velocities,
        ) = self.world_model.get_object_ids()
        self._object_ids = object_ids
        self._object_indicator = object_indicator
        self._object_transforms = object_transforms
        self._object_velocities = object_velocities

        robot_config_filename = robot_config + ".yaml"
        self.fabric = GlobalFabric(
            robot_config_filename,
            num_envs,
            device,
            dt,
            graph_capturable=True,
            inverse_impl=inverse_impl,
            # This model supplies metadata; avoidance uses separate world/task maps.
            include_collisions=not HAS_NEWTON,
        )
        self.num_joints = self.fabric.num_joints

        # Set the action mode on the fabric
        self.fabric.set_action_mode(self._fabric_action_mode)

        # Scale caps once at setup, independently of numerical integration count.
        # None retains historical count scaling; explicit k also supports k<1.
        cap_scale = decimation if time_dilation is None else time_dilation
        if (time_dilation is None and decimation > 1) or (
            time_dilation is not None and cap_scale != 1
        ):
            self.fabric.rescale_velocity_max(cap_scale)

        # set_speed_scale names its targets rather than defaulting to every
        # attractor, so one call cannot flatten per-attractor deratings by
        # accident. Arm and hand anneal on separate ADR schedules: an arm
        # part owns its cspace and palm attractors (joint-space and Cartesian
        # caps on the same arm's motion); a part typed "hand" owns its cspace
        # attractor. Other non-arm parts (base, leg, head) are deliberately
        # unclaimed — if one is speed-controlled, the guard below raises so
        # which schedule owns it is an explicit decision, not a silent lump
        # into "hand". The sets are construction-time config and do not
        # change. An empty set means an ADR schedule the caller pushes would
        # silently cap nothing.
        speed_controlled = set(self.fabric.speed_controlled_taskmaps())
        self._arm_speed_scale_taskmaps = []
        for bp in self.fabric.arm_parts:
            for taskmap in (bp["name"] + "_cspace", bp["name"] + "_palm"):
                if taskmap in speed_controlled:
                    self._arm_speed_scale_taskmaps.append(taskmap)
        self._hand_speed_scale_taskmaps = []
        for bp in self.fabric.cspace_parts:
            if bp["type"] != "hand":
                continue
            taskmap = bp["name"] + "_cspace"
            if taskmap in speed_controlled:
                self._hand_speed_scale_taskmaps.append(taskmap)
        if not self._arm_speed_scale_taskmaps or not self._hand_speed_scale_taskmaps:
            raise ValueError(
                f"GlobalFabricAdapter: {robot_config!r} needs at least one "
                f"speed-controlled arm attractor and one hand attractor "
                f"(got arm={self._arm_speed_scale_taskmaps}, "
                f"hand={self._hand_speed_scale_taskmaps})."
            )
        grouped = set(self._arm_speed_scale_taskmaps) | set(self._hand_speed_scale_taskmaps)
        if grouped != speed_controlled:
            raise ValueError(
                f"GlobalFabricAdapter: speed-controlled taskmaps "
                f"{sorted(speed_controlled - grouped)} belong to neither an "
                f"arm nor a hand body part; extend the arm/hand speed-scale "
                f"grouping to cover them."
            )

        # State tensors (synced from FabricNode before each call)
        self.q = torch.zeros(num_envs, self.num_joints, device=device)
        self.qd = torch.zeros(num_envs, self.num_joints, device=device)
        self.qdd = torch.zeros(num_envs, self.num_joints, device=device)

        # Pre-allocate target tensors matching GlobalFabric's expected structure.
        # These are filled in _sync_commands() and referenced by the targets dict.
        self._arm_targets = {}
        for bp in self.fabric.arm_parts:
            name = bp["name"]
            self._arm_targets[name + "_cspace"] = self.fabric.default_config[
                :, bp["joint_indices"]
            ].clone()
            self._arm_targets[name + "_pose"] = torch.zeros(num_envs, 6, device=device)

        self._hand_targets = {}
        for bp in self.fabric.cspace_parts:
            name = bp["name"]
            self._hand_targets[name + "_cspace"] = self.fabric.default_config[
                :, bp["joint_indices"]
            ].clone()

        # Full torque target (zeroed — not used in current dextrah modes)
        self._torque_target = torch.zeros(num_envs, self.num_joints, device=device)

        # Build targets dict (references to pre-allocated tensors)
        self.targets: Dict[str, torch.Tensor] = {}
        self.targets.update(self._arm_targets)
        self.targets.update(self._hand_targets)
        self.targets["torque"] = self._torque_target

        # Sphere repulsion weights (all active by default)
        self._sphere_weights = self.fabric.create_sphere_repulsion_weights()

        # Per-env fabric scalar buffer. Values are written each tick by
        # _sync_commands from self.default_damping_gain, which the caller
        # (FabricNode) sets from ADR-driven graph state before each __call__.
        # Initial contents here are placeholder — overwritten before the
        # first fabric step.
        self._damping_gain = torch.ones(num_envs, 1, device=device)

        # Build graph inputs dict for CUDA graph capture
        self._graph_inputs = {
            "targets": self.targets,
            "common_inputs": {
                "batched_cspace_position": self.q.detach(),
                "batched_cspace_velocity": self.qd.detach(),
                "object_ids": self._object_ids,
                "object_indicator": self._object_indicator,
                "object_transforms": self._object_transforms,
                "object_velocities": self._object_velocities,
                "sphere_repulsion_weights": self._sphere_weights,
                "cspace_damping_gain": self._damping_gain,
            },
        }

        # Body part name lists for mapping arm_targets/hand_targets by index
        self._arm_part_names = [bp["name"] for bp in self.fabric.arm_parts]
        self._cspace_part_names = [bp["name"] for bp in self.fabric.cspace_parts]

        # Private CUDA graph state; eager mode captures nothing — the
        # caller's enclosing capture records the kernels.
        self.g = None
        self.q_new = None
        self.qd_new = None
        self.qdd_new = None
        from fabrics_sim.integrator.integrators import DisplacementIntegrator

        self.integrator = DisplacementIntegrator(self.fabric)
        if not self.eager:
            from fabrics_sim.utils.utils import capture_fabric

            self.g, self.q_new, self.qd_new, self.qdd_new = capture_fabric(
                self.fabric,
                self.q,
                self.qd,
                self.qdd,
                dt,
                self.integrator,
                self._graph_inputs,
                device,
                capture_stream=capture_stream,
            )

        # Default fabric parameters — set each tick by the caller (FabricNode)
        # from ADR graph state. None until written; .fill_(None) raises if the
        # adapter is __call__-ed before defaults have been provided.
        self.default_damping_gain: float | torch.Tensor | None = None
        # Speed scales: None until the first _sync_commands pushes the ADR
        # values into the fabric via set_speed_scale, so each schedule owns
        # its whole derating factor from the first step (replacing any YAML
        # default).
        self.default_arm_speed_scale: float | torch.Tensor | None = None
        self.default_hand_speed_scale: float | torch.Tensor | None = None
        self._current_arm_speed_scale: float | None = None
        self._current_hand_speed_scale: float | None = None

    def set_world_repulsion_scale(self, scale: torch.Tensor) -> None:
        """Scale every sphere's world (environment-collision) repulsion per environment.

        Writes the fabric's per-sphere weights in place; they are a captured
        graph input, so the next step picks the values up. 0 removes the world
        term, 1 restores full strength. Self-collision is unaffected.

        Args:
            scale: (num_envs, 1) or (num_envs,) tensor in [0, 1].
        """
        self._sphere_weights.copy_(scale.reshape(-1, 1).expand_as(self._sphere_weights))

    def get_collision_sphere_radii(self) -> torch.Tensor:
        """Return collision-sphere radii on the adapter device."""
        return torch.as_tensor(self.fabric.get_sphere_radii(), device=self.device)

    def get_collision_engage_depth(self) -> float:
        """Return the signed-distance threshold where collision repulsion engages."""
        return float(self.fabric.base_fabric_repulsion.allocated_data["engage_depth"])

    def get_collision_debug_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current collision-sphere positions and signed distances.

        Returns:
            Batched sphere positions and their signed obstacle distances.

        Raises:
            RuntimeError: If Fabric has not evaluated collision state yet.
        """
        sphere_positions = self.fabric.get_taskmap_position("body_points")
        signed_distances = self.fabric.base_fabric_repulsion.signed_distance
        if sphere_positions is None or signed_distances is None:
            raise RuntimeError("Collision debug state requested before Fabric evaluation")
        return sphere_positions, signed_distances

    def _expand_pca(self, hand_name: str, pca_coeffs: torch.Tensor) -> torch.Tensor:
        """Expand PCA coefficients to joint angles.

        Args:
            hand_name: Name of the hand body part (e.g. "right_hand").
            pca_coeffs: (batch, num_pca) PCA coefficients.

        Returns:
            (batch, num_hand_joints) joint angle targets.
        """
        cfg = self._hand_pca_configs[hand_name]
        return cfg.offset + pca_coeffs @ cfg.eigenvectors

    def _push_speed_scale(self, value, taskmaps, current: float | None) -> float | None:
        """Push one speed-scale command into the fabric's attractor caps.

        A PER-ENV vector (an ``(N,)`` tensor; the six-family start-wide
        randomization) is pushed every eager tick: the fabric
        copies it into its fixed-address ``(B, 1)`` buffers in place, and
        ``validate=False`` skips the range-check host sync (the sampler owns
        the range). A scalar keeps the dedupe-by-value path. Returns the new
        dedupe key (``None`` for vectors: no scalar identity to compare)."""
        if isinstance(value, torch.Tensor) and value.numel() > 1:
            if value.ndim != 1 and not (value.ndim == 2 and value.shape[1] == 1):
                raise ValueError(
                    f"speed scale vector must be (N,) or (N, 1), got {tuple(value.shape)}"
                )
            # requires fabrics-sim's Attractor/BaseFabric.set_speed_scale with
            # the validate kwarg and per-env tensor scales accepted before the
            # first force eval (fabrics-sim >= ac82599; the older signature
            # set_speed_scale(scale, taskmap_names) raises TypeError here on
            # the first eager tick of every new id).
            # No fallback on purpose: an older pin must fail here, loudly,
            # not run range-checked per tick
            self.fabric.set_speed_scale(value.reshape(-1), taskmaps, validate=False)
            return None
        # a 1-env vector (N = 1) takes the scalar path: one host sync, same result
        new = float(value)
        if new != current:
            self.fabric.set_speed_scale(new, taskmaps)
        return new

    def _sync_commands(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        arm_targets: List[torch.Tensor],
        hand_targets: List[torch.Tensor],
        arm_home_targets: Optional[List[torch.Tensor]] = None,
    ) -> None:
        """Sync state and command targets into internal buffers."""
        if (
            self.default_damping_gain is None
            or self.default_arm_speed_scale is None
            or self.default_hand_speed_scale is None
        ):
            raise RuntimeError(
                "GlobalFabricAdapter.__call__ invoked before FabricNode wrote "
                "default_damping_gain / default_arm_speed_scale / "
                "default_hand_speed_scale. Caller must set all three before "
                "the first fabric step "
                f"(got damping_gain={self.default_damping_gain}, "
                f"arm_speed_scale={self.default_arm_speed_scale}, "
                f"hand_speed_scale={self.default_hand_speed_scale})."
            )
        self.q.copy_(q)
        self.qd.copy_(qd)
        if isinstance(self.default_damping_gain, torch.Tensor):
            # ADR publishes a same-device scalar tensor. Use the underlying
            # device-side copy explicitly so capture semantics stay obvious.
            self._damping_gain.copy_(self.default_damping_gain)
        else:
            # A Python float is already host-resident and safe to record.
            self._damping_gain.fill_(self.default_damping_gain)

        # Push the ADR speed scales into the fabric's per-attractor velocity
        # caps. set_speed_scale is absolute — it replaces the YAML default and
        # leaves the construction-time dilation rescale untouched — and it
        # writes fixed-address tensors in-place (outside the CUDA graph), so
        # the next graph replay picks up the updated values.
        #
        # Skip the device-to-host float conversions while an enclosing
        # whole-tick CUDA graph is being recorded: synchronizing a captured
        # stream is illegal. Deployment speed scales are fixed pins, so the
        # eager warm-up passes apply them before capture. Training still runs
        # this block outside the adapter's private CUDA graph, preserving ADR
        # updates there.
        if not torch.cuda.is_current_stream_capturing():
            self._current_arm_speed_scale = self._push_speed_scale(
                self.default_arm_speed_scale,
                self._arm_speed_scale_taskmaps,
                self._current_arm_speed_scale,
            )
            self._current_hand_speed_scale = self._push_speed_scale(
                self.default_hand_speed_scale,
                self._hand_speed_scale_taskmaps,
                self._current_hand_speed_scale,
            )

        # Map arm targets by index to named body parts. In the pose action
        # modes BOTH arm target tensors are filled every tick: the pose
        # target from the commanded pose, the cspace target from the HOME
        # target (ready configuration). Under whole-tick CUDA capture the
        # Python branch bakes one copy into the recording, so mode
        # switching must live in DATA, not structure — the fabric's toggle
        # tensors (replay-visible by design) select which attractor acts,
        # and both targets are always fresh. set_arm_action_mode() flips
        # the toggles host-side between replays (the return-to-ready /
        # untwist path from deploy).
        for i, name in enumerate(self._arm_part_names):
            if self._fabric_action_mode in (
                "arm_pose_other_cspace_pos",
                "arm_pose_other_torque",
            ):
                self._arm_targets[name + "_pose"].copy_(arm_targets[i])
                if arm_home_targets is not None:
                    self._arm_targets[name + "_cspace"].copy_(arm_home_targets[i])
            else:
                self._arm_targets[name + "_cspace"].copy_(arm_targets[i])

        # Map hand targets by index to named body parts
        for i, name in enumerate(self._cspace_part_names):
            if i < len(hand_targets):
                if name in self._hand_pca_configs and self._action_mode == "pose_pca":
                    # PCA hand: expand coefficients to joint angles
                    expanded = self._expand_pca(name, hand_targets[i])
                    self._hand_targets[name + "_cspace"].copy_(expanded)
                else:
                    # Direct cspace hand targets
                    self._hand_targets[name + "_cspace"].copy_(hand_targets[i])

    def set_arm_action_mode(self, mode: str) -> None:
        """Flip the arm attractors between pose and cspace control.

        Host-side toggle-tensor writes (the fabric's own documented
        contract: call OUTSIDE the cuda graph; fixed-address tensors are
        replay-visible) — NO recapture needed. "pose" restores the
        action-space control; "cspace" drives the arm (and everything
        else) toward the cspace targets — with the dual-copy in
        _sync_commands keeping the arm cspace target at the HOME
        configuration, this is the whole-robot return-to-ready.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "set_arm_action_mode inside a stream capture — call it "
                "from mode-transition hooks, never the tick"
            )
        if mode == "pose":
            self.fabric.set_action_mode(self._fabric_action_mode)
        elif mode == "cspace":
            self.fabric.set_action_mode("cspace_pos")
        else:
            raise ValueError(f"unknown arm action mode {mode!r}")

    def __call__(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        arm_targets: List[torch.Tensor],
        hand_targets: List[torch.Tensor],
        *,
        arm_home_targets: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run fabric dynamics step.

        Args:
            q: Current joint positions (batch, num_joints).
            qd: Current joint velocities (batch, num_joints).
            arm_targets: Per-arm control targets. In pose mode, each is (batch, 6)
                [XYZ + EulerZYX]. In cspace mode, (batch, num_arm_joints).
            hand_targets: Per-hand control targets. PCA coefficients (batch, num_pca)
                if hand_pca_configs provided, else joint angles (batch, num_hand_joints).

        Returns:
            (q_new, qd_new) — new joint positions and velocities.
        """
        self._sync_commands(q, qd, arm_targets, hand_targets, arm_home_targets)

        if self.eager:
            # Launch eagerly so an enclosing whole-tick CUDA graph can record
            # the same substep kernels.
            for _ in range(self.decimation):
                self.fabric.set_features(self.targets, **self._graph_inputs["common_inputs"])
                q_new, qd_new, qdd_new = self.integrator.step(
                    self.q.detach(), self.qd.detach(), self.qdd.detach(), self.dt
                )
                self.q.copy_(q_new)
                self.qd.copy_(qd_new)
                self.qdd.copy_(qdd_new)
        else:
            for _ in range(self.decimation):
                self.g.replay()
                self.q.copy_(self.q_new)
                self.qd.copy_(self.qd_new)
                self.qdd.copy_(self.qdd_new)

        return self.q.clone(), self.qd.clone()

    def reset(self, init_q: torch.Tensor, env_ids=None):
        """Reset fabric state for specified environments.

        Args:
            init_q: Initial joint positions (batch, num_joints).
            env_ids: Environment indices to reset, or None for all.
        """
        if env_ids is None:
            self.q.copy_(init_q)
            self.qd.zero_()
            self.qdd.zero_()
        else:
            self.q[env_ids] = init_q[env_ids]
            self.qd[env_ids] = 0.0
            self.qdd[env_ids] = 0.0
