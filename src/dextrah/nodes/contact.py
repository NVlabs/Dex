"""Contact sensing, contact observations and contact penalties.

- ``ContactSensorSourceNode`` — the Isaac Lab contact sensors of one robot cell:
  one filtered sensor per finger body against
  the manipulated object, the optional object-target sensor measured on the
  fixture and NEGATED (the contract is force-on-object,
  Newton's third law — kinematic fixtures cannot be filter targets) and the
  optional receptacle-side unwanted-contact sensors whose scalar is a SUM OF
  MAGNITUDES across bodies and filters so opposing pushes cannot cancel.
  ``reset(env_ids)`` publishes the current reading for every env and zeros
  the channels of the reset envs; ``refresh()`` re-reads the force matrices.
  ``finger_bodies`` is the cell's ``contacts.bodies`` (``RobotCellCfg``); the
  target path for an insertion fixture is ``fixture_contact_path(entity_name,
  board_prim_name)`` — ``dextrah.nodes.fixture.board_prim_regex``, the one regex
  ``FixtureSourceNode`` binds its board to, imported rather than respelled.

Construction and reset contracts:

- unconditional thresholds, scales, paths and names are required dataclass
  fields with no default; a field required only under a condition is refused in
  ``__post_init__`` (the receptacle fields
  ``receptacle_contact_filter_paths`` and ``expected_receptacle_filter_count``
  by explicit raises when the receptacle is on, the shaped penalty knobs by
  ``require_cfg``). The required fields include
  ``expected_manipulated_object_filter_count``:
  every task states how many filtered bodies its object regex resolves to per
  env and the first reset refuses a sensor that resolved differently. The
  receptacle side has the same guard, ``expected_receptacle_filter_count``
  (required when the receptacle is on): its
  scalar sums magnitudes over every resolved whitelist prim, so a regex that
  resolves to a different body set moves the number, not the shape. The same
  reset requires every finger and target sensor's own prim path to resolve to
  one body per env, so several bodies' forces cannot be summed as one finger's;
  the receptacle sensors' body axis stays free.
- every contact path must start with ``/World/envs/env_.*/`` and is refused at
  construction otherwise: a path without the per-env regex binds one prim or
  every env's at once and the force matrix comes back the wrong shape.
- the receptacle filter paths are required when the receptacle is on, and a
  receptacle with no path to measure is refused.
- ``target_object_contact_paths`` with several fixture instances is the seam
  for the insertion family and is refused here (needs the ``target_instance``
  read, not built); a single entry is the single target, and its force is
  published as ``object_target_contact_force``
  and ``object_target_contact_scalar``, no per-instance stack.
- ``reset(env_ids)`` publishes the current reading for every env and then
  zeros every published channel for the reset envs. The channels are this
  node's own state and a completed ``reset()`` cancels its pending
  ``refresh()`` (``refresh_after_reset`` is off), so a reset step on which
  nothing pulled the channels between the tick and the reset would otherwise
  serve the previous cycle's forces to every untouched env; the read is their
  post-step reading. The reset envs are zeroed rather than read: the backend
  contact sensor's reset (PhysX and Newton alike; the exported Isaac Lab
  ``ContactSensor`` is a factory whose own base ``reset`` only marks envs
  outdated) zeros its force buffers but marks the envs outdated, so the next
  ``data`` read refills them from the solver's last report, which no physics
  step has renewed since the reset. Zeroing prevents the first post-reset
  observation from carrying the end of the previous episode.
- Unfiltered finger contact is ``gripper.FingerContactSourceNode``, the
  parallel-gripper source of the net force on each finger, not this node.
- ``expand_body_pattern`` (the ``(A|B)`` alternation expander the sensor keys
  are built from) lives in ``dextrah.sensors.contact``.
- ``ContactForcesObsNode`` packs in the cell's explicit ``finger_order`` and
  refuses a wiring that is not exactly that set.
- ``ContactPenaltyNode.penalty`` is POSITIVE: ``RewardAggregatorNode``
  subtracts its ``penalties``. It shapes by default (``use_shaped=True``);
  with shaping on, ``rich_region_size`` and ``reduction_scalar`` are required.
- ``ContactBinaryNode`` takes its width from the input (``(N,)`` becomes
  ``(N, 1)``).
- every compute node refuses a misshaped input in words (a ``(1, …)`` or
  ``(N, 1)`` tensor that would broadcast silently; an ``adr_level`` that is not
  a device scalar) instead of letting broadcasting produce a wrong reward.

Quaternions do not appear here; forces are world-frame vectors (N, 3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref, TensorRef

from dextrah.nodes.scene.sim_io import backend_sim, resolve_sim_io
from dextrah.physics.backend import PhysicsBackend
from dextrah.physics.reads import isaaclab_array_to_torch
from dextrah.program.bases import ComputeNode, IdempotentPrivilegedNode, require_cfg
from dextrah.sensors.contact import expand_body_pattern

from .fixture import board_prim_regex

if TYPE_CHECKING:
    from isaaclab.sensors import ContactSensor
    from isaaclab.utils.warp import ProxyArray

    from dextrah.envs.dex_program_env import DexProgramEnv

ENV_PREFIX = "/World/envs/env_.*/"
# measured on the fixture, reported as force on the manipulated object
_TARGET_FORCE_SIGN = -1.0


def fixture_contact_path(entity_name: str, board_prim_name: str) -> str:
    """The contact-sensor path of an insertion fixture: the one regex
    ``FixtureSourceNode.setup_scene`` binds its board to
    (``fixture.board_prim_regex``)."""
    return board_prim_regex(entity_name, board_prim_name)


def _check_contact_path(cfg_name: str, field: str, path: str) -> None:
    if not path.startswith(ENV_PREFIX):
        raise ValueError(
            f"{cfg_name}.{field}: contact paths are per env and must start with {ENV_PREFIX!r}; got {path!r}"
        )


def _check_contact_paths(cfg_name: str, field: str, paths: tuple[str, ...] | None) -> None:
    if paths is None:
        return
    if len(paths) == 0:
        raise ValueError(f"{cfg_name}.{field} is empty; give at least one path or None")
    for path in paths:
        _check_contact_path(cfg_name, field, path)


class ContactSensorSim(Protocol):
    """The simulator side of ``ContactSensorSourceNode``: ``read_sim`` at reset
    (before the node zeroes the reset rows) and at refresh. It serves the node
    it is given."""

    def read_sim(self, node: ContactSensorSourceNode) -> None:
        """One read of every sensor into the node's published channels."""


class IsaacContactSensor:
    """Newton's total contact forces, including tangential friction."""

    force_field = "force_matrix_w"

    def force_matrix(self, sensor: ContactSensor) -> ProxyArray | None:
        """Read the filtered world-frame force matrix, shaped (N, B, M, 3)."""
        return sensor.data.force_matrix_w

    def read_sim(self, node: ContactSensorSourceNode) -> None:
        node._read_channels()


class PhysxContactSensor(IsaacContactSensor):
    """Normal-only forces: PhysX task observations and rewards are calibrated to these."""

    force_field = "normal_force_matrix_w"

    def force_matrix(self, sensor: ContactSensor) -> ProxyArray | None:
        return sensor.data.normal_force_matrix_w


CONTACT_SENSOR_SIMS = {
    PhysicsBackend.PHYSX: PhysxContactSensor,
    PhysicsBackend.NEWTON: IsaacContactSensor,
}


class ContactSensorSourceNode(IdempotentPrivilegedNode):
    """Per-finger, object-target and receptacle contact forces from Isaac Lab
    contact sensors.

    ``setup_scene`` builds filtered sensors; ``refresh`` reads them; ``reset``
    publishes the current reading and zeros the channels of the reset envs.
    The sensor read goes through ``sim_io`` (a ``ContactSensorSim``; None =
    the backend's implementation from ``CONTACT_SENSOR_SIMS``).

    Outputs: ``fingertip_contact_forces`` (N, F) force magnitudes in
    ``finger_bodies`` order; ``num_fingers_in_contact`` (N,) count above
    ``contact_force_threshold`` and its (N, 1) twin
    ``num_fingers_in_contact_obs``; ``contact_force_<finger>`` (N, 3) per
    finger; ``object_target_contact_force`` (N, 3) and
    ``object_target_contact_scalar`` (N,) — zero without a target path; with
    the receptacle on, ``receptacle_unwanted_contact_force`` (N, 3) net,
    ``receptacle_unwanted_contact_scalar`` (N,) sum of magnitudes and its
    (N, 1) twin ``receptacle_unwanted_contact_obs``.
    """

    post_clone_setup = False  # sensors bind regex paths; views resolve at sim.reset

    def __init__(
        self,
        cfg: ContactSensorSourceNodeCfg,
        env: DexProgramEnv,
        *,
        sim_io: ContactSensorSim | None = None,
    ) -> None:
        self._sim_io = resolve_sim_io(
            type(self).__name__, sim_io, ContactSensorSim, CONTACT_SENSOR_SIMS, env
        )
        target_paths = cfg.target_paths()
        self._target_path: str | None = target_paths[0] if target_paths else None
        self._receptacle_paths: tuple[str, ...] = (
            tuple(cfg.receptacle_contact_paths or target_paths)
            if cfg.compute_receptacle_unwanted_contact
            else ()
        )

        self.env = env
        self.fingertip_contact_forces = OutTensor()
        self.num_fingers_in_contact = OutTensor()
        self.num_fingers_in_contact_obs = OutTensor()
        for finger in cfg.finger_bodies:
            setattr(self, f"contact_force_{finger}", OutTensor())
        self.object_target_contact_scalar = OutTensor()
        self.object_target_contact_force = OutTensor()
        if cfg.compute_receptacle_unwanted_contact:
            self.receptacle_unwanted_contact_force = OutTensor()
            self.receptacle_unwanted_contact_scalar = OutTensor()
            self.receptacle_unwanted_contact_obs = OutTensor()
        self._finger_sensors: dict[str, list[Any]] = {}
        self._target_sensor: Any = None
        self._receptacle_sensors: list[Any] = []
        self._setup_done = False

    # ── scene ──────────────────────────────────────────────────────────────

    def setup_scene(self) -> None:
        """Create the contact sensors (pre-clone; Isaac Lab expands the env regex)."""
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        cfg = self.cfg
        sensors = self.env.scene.sensors

        def make(key: str, prim_path: str, filter_paths: tuple[str, ...]) -> Any:
            sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path=prim_path,
                    update_period=0.0,
                    history_length=1,
                    debug_vis=False,
                    filter_prim_paths_expr=list(filter_paths),
                )
            )
            sensors[key] = sensor
            return sensor

        object_filter = (cfg.manipulated_object_contact_path,)
        for finger, body in cfg.finger_bodies.items():
            self._finger_sensors[finger] = [
                make(
                    f"contact_{finger}_{index}",
                    f"{ENV_PREFIX}{cfg.robot_prim_name}/{concrete}",
                    object_filter,
                )
                for index, concrete in enumerate(expand_body_pattern(body))
            ]
        if self._target_path is not None:
            self._target_sensor = make("contact_target", self._target_path, object_filter)
        self._receptacle_sensors = [
            make(
                f"contact_receptacle_unwanted_{index}",
                path,
                tuple(cfg.receptacle_contact_filter_paths),
            )
            for index, path in enumerate(self._receptacle_paths)
        ]

    # ── buffers ────────────────────────────────────────────────────────────

    @cached_property
    def _backend(self) -> IsaacContactSensor:
        """Real sensor fields follow the env backend; replay replaces only read_sim."""
        return backend_sim(type(self).__name__, ContactSensorSim, CONTACT_SENSOR_SIMS, self.env)

    def _force_matrix(self, sensor: Any, label: str) -> torch.Tensor:
        """The filtered contact forces of one sensor as ``(N, B, M, 3)``; a
        matrix of another batch size would broadcast silently, so it is refused."""
        force_matrix = self._backend.force_matrix(sensor)
        if force_matrix is None:
            raise RuntimeError(
                f"Contact sensor {label!r} has no filtered force matrix. "
                "A non-empty filter_prim_paths_expr is required."
            )
        forces = isaaclab_array_to_torch(
            force_matrix, name=f"contact sensor {label!r} {self._backend.force_field}"
        )
        num_envs = self.info.num_envs
        if (
            forces.ndim != 4
            or forces.shape[0] != num_envs
            or forces.shape[-1] != 3
            or 0 in forces.shape
        ):
            raise RuntimeError(
                f"Contact sensor {label!r} returned {self._backend.force_field} with shape "
                f"{tuple(forces.shape)}; expected (N, B, M, 3) for {num_envs} envs "
                "with no empty axis."
            )
        return forces

    def _filtered_sensors(self) -> list[tuple[str, Any]]:
        labelled = [
            (f"finger:{finger}:{index}", sensor)
            for finger, group in self._finger_sensors.items()
            for index, sensor in enumerate(group)
        ]
        if self._target_sensor is not None:
            labelled.append(("object-target", self._target_sensor))
        return labelled

    def _ensure_setup(self) -> None:
        """First-reset allocation and the one-time shape invariants: every
        object-filtered sensor (fingers, target) resolved ONE body per env — its
        force is read as that body's — and ``expected_manipulated_object_filter_count``
        filtered bodies; every receptacle sensor ``expected_receptacle_filter_count``
        filtered bodies, its body axis free (the scalar sums over every body)."""
        if self._setup_done:
            return
        cfg = self.cfg
        checks = [
            (
                label,
                sensor,
                True,
                cfg.expected_manipulated_object_filter_count,
                cfg.manipulated_object_contact_path,
            )
            for label, sensor in self._filtered_sensors()
        ]
        checks += [
            (
                f"receptacle:{index}",
                sensor,
                False,
                cfg.expected_receptacle_filter_count,
                cfg.receptacle_contact_filter_paths,
            )
            for index, sensor in enumerate(self._receptacle_sensors)
        ]
        for label, sensor, one_body, expected, paths in checks:
            shape = self._force_matrix(sensor, label).shape
            if one_body and shape[1] != 1:
                raise RuntimeError(
                    f"Contact sensor {label!r}: {sensor.cfg.prim_path!r} resolved to "
                    f"{shape[1]} bodies per environment, expected 1; their forces would be "
                    "summed as one body's. Give one rigid body per pattern."
                )
            if shape[2] != expected:
                raise RuntimeError(
                    f"Contact sensor {label!r}: expected {expected} filtered bodies per "
                    f"environment, found {shape[2]}. Check {paths!r}."
                )
        num_envs = self.info.num_envs
        device = self.info.device
        shapes: dict[str, tuple[int, ...]] = {
            "fingertip_contact_forces": (num_envs, len(cfg.finger_bodies)),
            "num_fingers_in_contact": (num_envs,),
            "num_fingers_in_contact_obs": (num_envs, 1),
            **{f"contact_force_{finger}": (num_envs, 3) for finger in cfg.finger_bodies},
            "object_target_contact_scalar": (num_envs,),
            "object_target_contact_force": (num_envs, 3),
        }
        if cfg.compute_receptacle_unwanted_contact:
            shapes.update(
                receptacle_unwanted_contact_force=(num_envs, 3),
                receptacle_unwanted_contact_scalar=(num_envs,),
                receptacle_unwanted_contact_obs=(num_envs, 1),
            )
        for name, shape in shapes.items():
            setattr(self, name, torch.zeros(shape, device=device))
        self._channels = tuple(shapes)
        self._setup_done = True

    # ── stages ─────────────────────────────────────────────────────────────

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Publish the current reading for every env, then zero the reset rows.
        A tick arms this node's refresh and a completed reset cancels it for the
        whole node (``refresh_after_reset`` is off), so a reset step on which
        nothing pulled the channels first would otherwise serve the previous
        cycle's forces to every untouched env; the read is their post-step
        reading. The reset rows are zeroed rather than read: the backend contact
        sensor's reset (PhysX and Newton alike) zeros its force buffers but marks
        the envs outdated, so the next ``data`` read refills them from the
        solver's last report. Zeroing prevents the first post-reset observation
        from carrying forces from the previous episode."""
        self._ensure_setup()
        self._sim_io.read_sim(self)
        ids = slice(None) if env_ids is None else env_ids
        for name in self._channels:
            getattr(self, name)[ids] = 0.0

    def refresh(self) -> None:
        self._ensure_setup()
        self._sim_io.read_sim(self)

    def _read_channels(self) -> None:
        """One read of every sensor into the published channels —
        ``IsaacContactSensor.read_sim``."""
        num_envs = self.info.num_envs
        device = self.info.device
        threshold = self.cfg.contact_force_threshold

        magnitudes = []
        for finger, sensors in self._finger_sensors.items():
            force = torch.zeros(num_envs, 3, device=device)
            for index, sensor in enumerate(sensors):
                force += self._force_matrix(sensor, f"finger:{finger}:{index}").sum(dim=(1, 2))
            setattr(self, f"contact_force_{finger}", force)
            magnitudes.append(torch.norm(force, dim=-1))
        forces = torch.stack(magnitudes, dim=-1)
        self.fingertip_contact_forces = forces
        count = (forces > threshold).float().sum(dim=-1)
        self.num_fingers_in_contact = count
        self.num_fingers_in_contact_obs = count.unsqueeze(-1)

        if self._target_sensor is not None:
            target = self._force_matrix(self._target_sensor, "object-target").sum(dim=(1, 2))
            target = target * _TARGET_FORCE_SIGN
            self.object_target_contact_force = target
            self.object_target_contact_scalar = torch.norm(target, dim=-1)

        if self._receptacle_sensors:
            scalar = torch.zeros(num_envs, device=device)
            net = torch.zeros(num_envs, 3, device=device)
            for index, sensor in enumerate(self._receptacle_sensors):
                matrix = self._force_matrix(sensor, f"receptacle:{index}")
                # magnitudes summed before the reduction: opposing contacts cannot cancel
                scalar += torch.norm(matrix, dim=-1).sum(dim=(1, 2))
                net += matrix.sum(dim=(1, 2))
            self.receptacle_unwanted_contact_force = net
            self.receptacle_unwanted_contact_scalar = scalar
            self.receptacle_unwanted_contact_obs = scalar.unsqueeze(-1)


@dataclass(kw_only=True)
class ContactSensorSourceNodeCfg(NodeCfg):
    class_type = ContactSensorSourceNode
    finger_bodies: dict[str, str]  # the cell's contacts.bodies
    robot_prim_name: str  # the articulation's entity_name
    manipulated_object_contact_path: str  # the object source's prim regex
    target_object_contact_path: str | None = (
        None  # no target sensor unless either target path field is set
    )
    target_object_contact_paths: tuple[str, ...] | None = (
        None  # alternative to the single target path
    )
    contact_force_threshold: float  # N, the in-contact count
    compute_receptacle_unwanted_contact: bool = (
        False  # add fixture contact sensors for the unwanted-contact cost
    )
    receptacle_contact_paths: tuple[str, ...] | None = None  # None → the target path
    receptacle_contact_filter_paths: tuple[str, ...] | None = (
        None  # required when the receptacle is on
    )
    expected_manipulated_object_filter_count: int  # filtered bodies per env on every object sensor
    expected_receptacle_filter_count: int | None = (
        None  # required when the receptacle is on — per receptacle sensor
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        name = type(self).__name__
        if len(self.finger_bodies) == 0:
            raise ValueError(f"{name}.finger_bodies is empty; give the cell's contact bodies")
        for finger, body in self.finger_bodies.items():
            if not finger or not body:
                raise ValueError(
                    f"{name}.finger_bodies: finger {finger!r} has body {body!r}; every "
                    "finger needs a name and a body name"
                )
        _check_contact_path(
            name, "manipulated_object_contact_path", self.manipulated_object_contact_path
        )
        if self.target_object_contact_path is not None:
            _check_contact_path(name, "target_object_contact_path", self.target_object_contact_path)
        _check_contact_paths(name, "target_object_contact_paths", self.target_object_contact_paths)
        _check_contact_paths(name, "receptacle_contact_paths", self.receptacle_contact_paths)
        _check_contact_paths(
            name, "receptacle_contact_filter_paths", self.receptacle_contact_filter_paths
        )

        if self.target_object_contact_path and self.target_object_contact_paths:
            raise ValueError(
                f"{name}: give target_object_contact_path OR target_object_contact_paths, not both"
            )
        target_paths = self.target_paths()
        if len(target_paths) > 1:
            raise ValueError(
                f"{name}: {len(target_paths)} target_object_contact_paths need the "
                "target_instance input ((N,) long, which instance each env's penalty reads); "
                "the multi-instance read is the insertion family's seam and is not built here"
            )

        if self.compute_receptacle_unwanted_contact:
            if not self.receptacle_contact_filter_paths:
                raise ValueError(
                    f"{name}.receptacle_contact_filter_paths is required when "
                    "compute_receptacle_unwanted_contact is on (the bodies whose contact "
                    "with the receptacle counts)"
                )
            if not (self.receptacle_contact_paths or target_paths):
                raise ValueError(
                    f"{name}: compute_receptacle_unwanted_contact is on but there is no "
                    "receptacle_contact_paths and no target path to measure"
                )
            if self.expected_receptacle_filter_count is None:
                raise ValueError(
                    f"{name}.expected_receptacle_filter_count is required when "
                    "compute_receptacle_unwanted_contact is on: how many bodies the receptacle "
                    "whitelist resolves to per env — the scalar sums over every one of them"
                )
        elif (
            self.receptacle_contact_filter_paths is not None
            or self.receptacle_contact_paths is not None
            or self.expected_receptacle_filter_count is not None
        ):
            raise ValueError(
                f"{name}: receptacle paths or filter count were given but "
                "compute_receptacle_unwanted_contact is off; they would reach nothing"
            )

    def target_paths(self) -> tuple[str, ...]:
        """The fixture paths whose contact counts as object-target contact."""
        if self.target_object_contact_paths:
            return tuple(self.target_object_contact_paths)
        return (self.target_object_contact_path,) if self.target_object_contact_path else ()


# --- observations and penalties ---------------------------------------------


class ContactForcesObsNode(ComputeNode):
    """Pack world-frame finger forces (N, 3) in the cell's observation order.

    The output ``contact_forces_obs`` is (N, 3 * len(finger_order)); keyword
    order does not determine the layout. Every named finger must be wired.
    """

    def __init__(self, cfg: ContactForcesObsNodeCfg, **contact_force: Ref) -> None:
        order = cfg.finger_order
        if set(contact_force) != set(order):
            raise ValueError(
                f"finger_order wiring mismatch: missing {sorted(set(order) - set(contact_force))}, "
                f"unexpected {sorted(set(contact_force) - set(order))}"
            )
        self.forces = [contact_force[finger] for finger in order]
        self.contact_forces_obs = OutTensor()

    def compute(self) -> None:
        forces = self.forces
        for finger, force in zip(self.cfg.finger_order, forces, strict=True):
            if force.shape != (self.info.num_envs, 3):
                raise ValueError(
                    f"contact force {finger!r} must have shape (N, 3), got {force.shape}"
                )
        self.contact_forces_obs = torch.cat(forces, dim=-1)


@dataclass(kw_only=True)
class ContactForcesObsNodeCfg(NodeCfg):
    class_type = ContactForcesObsNode
    finger_order: tuple[str, ...]  # the cell's contacts.order

    def __post_init__(self) -> None:
        super().__post_init__()
        order = self.finger_order
        if not order or any(not isinstance(f, str) or not f for f in order):
            raise ValueError("finger_order must contain nonempty finger names")
        if len(set(order)) != len(order):
            raise ValueError("finger_order must contain unique finger names")


class ContactPenaltyNode(ComputeNode):
    """Positive object-target contact cost, reduced inside the goal's XY region.

    ``contact_force`` and ``penalty`` are (N,); positions are (N, 3) in the
    same frame. The positive sign composes with RewardAggregatorNode's
    ``penalties`` subtraction. The strict XY boundary ignores height.
    Shaping is enabled by default; its region size and reduction are required.
    """

    def __init__(
        self, cfg: ContactPenaltyNodeCfg, *, contact_force: Ref, object_pos: Ref, goal_pos: Ref
    ) -> None:
        self.contact_force = contact_force
        self.object_pos = object_pos
        self.goal_pos = goal_pos
        self.penalty = OutTensor()

    def compute(self) -> None:
        penalty = self.contact_force
        obj_pos, goal_pos = self.object_pos, self.goal_pos
        if penalty.shape != (self.info.num_envs,):
            raise ValueError(f"contact_force must have shape (N,), got {penalty.shape}")
        if obj_pos.shape != (self.info.num_envs, 3) or goal_pos.shape != obj_pos.shape:
            raise ValueError("object_pos and goal_pos must have shape (N, 3)")
        if self.cfg.use_shaped:
            centered = (
                torch.norm(obj_pos[:, :2] - goal_pos[:, :2], dim=-1) < self.cfg.rich_region_size
            )
            penalty = torch.where(centered, penalty * self.cfg.reduction_scalar, penalty)
        self.penalty = penalty * self.cfg.scale


@dataclass(kw_only=True)
class ContactPenaltyNodeCfg(NodeCfg):
    class_type = ContactPenaltyNode
    scale: float  # reward-unit cost per newton after spatial shaping
    use_shaped: bool = True  # reduce contact cost inside the goal's XY region
    rich_region_size: float | None = None  # required when shaped, metres
    reduction_scalar: float | None = None  # required when shaped

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.use_shaped:
            require_cfg(self, "rich_region_size", "reduction_scalar")


class ContactForcePenaltyNode(ComputeNode):
    """Squared force excess, aggregated across fingers and ramped with ADR.

    ``forces`` are (N, 3) vectors or (N,) magnitudes in newtons; ``adr_level``
    is a device scalar. Outputs (N,): ``raw`` before scaling, ``effective_scale``,
    ``uncapped``, ``penalty`` capped in reward units, and float ``cap_active``.
    """

    def __init__(
        self, cfg: ContactForcePenaltyNodeCfg, *, adr_level: Ref, forces: Sequence[Ref]
    ) -> None:
        if not forces:
            raise ValueError("forces must contain at least one reference")
        keys = [
            (force.node, force.attr) if isinstance(force, TensorRef) else force for force in forces
        ]
        if len(set(keys)) != len(keys):
            raise ValueError("forces must contain unique references")
        self.adr_level = adr_level
        self.forces = list(forces)
        self.penalty = OutTensor()
        self.raw = OutTensor()
        self.effective_scale = OutTensor()
        self.uncapped = OutTensor()
        self.cap_active = OutTensor()

    def compute(self) -> None:
        cfg = self.cfg
        costs = []
        expected_shape = (
            (self.info.num_envs, 3) if cfg.force_input_kind == "vector" else (self.info.num_envs,)
        )
        for force in self.forces:
            if force.shape != expected_shape:
                raise ValueError(f"forces must have shape {expected_shape}, got {force.shape}")
            if cfg.force_input_kind == "vector":
                magnitude = torch.linalg.vector_norm(force, dim=-1)
            elif cfg.force_input_kind == "magnitude":
                magnitude = force.abs()
            else:
                raise ValueError(f"unsupported force_input_kind {cfg.force_input_kind!r}")
            costs.append(torch.clamp_min(magnitude - cfg.force_threshold, 0.0).square())
        stacked = torch.stack(costs, dim=-1)
        if cfg.aggregation == "max":
            raw = stacked.max(dim=-1).values
        elif cfg.aggregation == "sum":
            raw = stacked.sum(dim=-1)
        elif cfg.aggregation == "mean":
            raw = stacked.mean(dim=-1)
        else:
            raise ValueError(f"unsupported aggregation {cfg.aggregation!r}")
        level = self.adr_level
        if level.shape != ():
            raise ValueError(f"adr_level must be a scalar, got {level.shape}")
        progress = torch.clamp(
            (level.float() - cfg.adr_start) / (cfg.adr_end - cfg.adr_start), 0.0, 1.0
        )
        scale = progress * cfg.final_scale
        uncapped = raw * scale
        self.raw = raw
        self.effective_scale = scale.expand_as(raw)
        self.uncapped = uncapped
        if cfg.max_penalty is None:
            self.penalty = uncapped
            self.cap_active = torch.zeros_like(uncapped)
        else:
            self.penalty = torch.clamp_max(uncapped, cfg.max_penalty)
            self.cap_active = (uncapped > cfg.max_penalty).float()


def fingertip_force_penalty_extras(
    penalty: ContactForcePenaltyNode,
    num_fingers_in_contact: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Reduce penalty outputs and contact counts to shared scalar diagnostics.

    Fixed keys keep insertion and reposing logs comparable.

    Args:
        penalty: Node holding the per-environment force-penalty outputs.
        num_fingers_in_contact: Counts (N,) from the same sensor rig as the
            penalty's force inputs.

    Returns:
        Shared diagnostic keys mapped to device-scalar mean values.
    """
    return {
        "fingertip_force_penalty": penalty.penalty.mean(),
        "fingertip_peak_force_sq": penalty.raw.mean(),
        "fingertip_force_penalty_scale": penalty.effective_scale.mean(),
        "fingertip_force_penalty_uncapped": penalty.uncapped.mean(),
        "fingertip_force_penalty_cap_active": penalty.cap_active.mean(),
        "num_fingers_in_contact": num_fingers_in_contact.float().mean(),
    }


@dataclass(kw_only=True)
class ContactForcePenaltyNodeCfg(NodeCfg):
    class_type = ContactForcePenaltyNode
    force_input_kind: str  # vector or magnitude
    aggregation: str  # max, sum or mean
    force_threshold: float  # newtons
    final_scale: float  # reward-unit cost per squared newton at the ramp's end
    adr_start: float  # ADR level where the force-cost ramp starts at zero
    adr_end: float  # ADR level where the force-cost ramp reaches final_scale
    max_penalty: float | None = None  # None leaves the reward-unit cost uncapped

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.force_input_kind not in ("vector", "magnitude"):
            raise ValueError("force_input_kind must be 'vector' or 'magnitude'")
        if self.aggregation not in ("max", "sum", "mean"):
            raise ValueError("aggregation must be 'max', 'sum', or 'mean'")
        for field in ("force_threshold", "final_scale", "adr_start"):
            if getattr(self, field) < 0.0:
                raise ValueError(f"{field} must be non-negative")
        if self.adr_end <= self.adr_start:
            raise ValueError("adr_end must be greater than adr_start")
        if self.max_penalty is not None and self.max_penalty <= 0.0:
            raise ValueError("max_penalty must be positive when configured")


class ContactBinaryNode(ComputeNode):
    """Threshold force magnitudes into float contact labels (N, F).

    A (N,) input becomes (N, 1); the output width follows the input.
    """

    def __init__(self, cfg: ContactBinaryNodeCfg, *, forces: Ref) -> None:
        self.forces = forces
        self.contact_binary = OutTensor()

    def compute(self) -> None:
        forces = self.forces
        if forces.ndim not in (1, 2) or forces.shape[0] != self.info.num_envs:
            raise ValueError(f"forces must have shape (N,) or (N, F), got {forces.shape}")
        if forces.ndim == 1:
            forces = forces.unsqueeze(-1)
        self.contact_binary = (forces > self.cfg.threshold).float()


@dataclass(kw_only=True)
class ContactBinaryNodeCfg(NodeCfg):
    class_type = ContactBinaryNode
    threshold: float  # newtons


class FingertipPosContactFlatNode(ComputeNode):
    """Interleave each fingertip XYZ position with its selected contact label.

    Positions (N, 3F) or (N, F, 3), contact labels (N, C), output
    ``fingertip_pos_contact_flat`` (N, 4F). Selection order is explicit;
    KA FMB uses (0, 1, 3, 4) to omit its palm contact column.
    """

    def __init__(
        self, cfg: FingertipPosContactFlatNodeCfg, *, fingertip_pos: Ref, contact: Ref
    ) -> None:
        self._indices = torch.tensor(cfg.contact_indices, device=self.info.device, dtype=torch.long)
        self.fingertip_pos = fingertip_pos
        self.contact = contact
        self.fingertip_pos_contact_flat = OutTensor()

    def compute(self) -> None:
        n, fingers = self.info.num_envs, self.cfg.num_fingertips
        pos, contact = self.fingertip_pos, self.contact
        if pos.shape not in ((n, fingers * 3), (n, fingers, 3)):
            raise ValueError(
                f"fingertip_pos must contain {fingers} XYZ points per env, got {pos.shape}"
            )
        if contact.ndim != 2 or contact.shape[0] != n:
            raise ValueError(f"contact must have shape (N, C), got {contact.shape}")
        if max(self.cfg.contact_indices) >= contact.shape[1]:
            raise ValueError("contact_indices exceed the contact input width")
        selected = contact.index_select(-1, self._indices).unsqueeze(-1)
        self.fingertip_pos_contact_flat = torch.cat(
            (pos.reshape(n, fingers, 3), selected), dim=-1
        ).reshape(n, -1)


@dataclass(kw_only=True)
class FingertipPosContactFlatNodeCfg(NodeCfg):
    class_type = FingertipPosContactFlatNode
    num_fingertips: int  # F in the interleaved (N, 4F) position/contact output
    contact_indices: tuple[int, ...]  # columns in the contact input

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_fingertips <= 0:
            raise ValueError("num_fingertips must be positive")
        if len(self.contact_indices) != self.num_fingertips:
            raise ValueError("contact_indices must have one entry per fingertip")
        if any(i < 0 for i in self.contact_indices):
            raise ValueError("contact_indices must contain non-negative integers")


class HandAuxNode(ComputeNode):
    """Slice palm and fingertip positions from palm-first flat FK (N, >=3+3F).

    Outputs are ``palm_pos`` (N, 3) and ``fingertip_pos_flat`` (N, 3F),
    in the input FK frame. The caller supplies palm-first FK ordering.
    """

    def __init__(self, cfg: HandAuxNodeCfg, *, fk_pos: Ref) -> None:
        self.fk_pos = fk_pos
        self.palm_pos = OutTensor()
        self.fingertip_pos_flat = OutTensor()

    def compute(self) -> None:
        fk = self.fk_pos
        end = 3 + self.cfg.num_fingertips * 3
        if fk.ndim != 2 or fk.shape[0] != self.info.num_envs or fk.shape[1] < end:
            raise ValueError(f"fk_pos must have shape (N, >= {end}), got {fk.shape}")
        self.palm_pos = fk[:, :3]
        self.fingertip_pos_flat = fk[:, 3:end]


@dataclass(kw_only=True)
class HandAuxNodeCfg(NodeCfg):
    class_type = HandAuxNode
    num_fingertips: int  # XYZ triples to slice after the palm in the FK input

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_fingertips <= 0:
            raise ValueError("num_fingertips must be positive")
