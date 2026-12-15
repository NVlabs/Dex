"""The contact sensor source: fingertip, object and receptacle contact forces."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.nodes.contact import CONTACT_SENSOR_SIMS, ContactSensorSim, IsaacContactSensor
from dextrah.program.bases import IdempotentPrivilegedNode

from .sim_io import backend_sim, live_scene_entity

if TYPE_CHECKING:
    from dextrah.envs.dex_program_env import DexProgramEnv


# ── contact sensing (reposing) ───────────────────────────────────────────────


class ContactSensorSourceNode(IdempotentPrivilegedNode):
    """Fingertip/object contact forces: per-finger Isaac Lab ContactSensors filtered by
    the manipulated object, an optional whole-object sensor, an optional
    object-target sensor (force negated — measured on the target, the
    contract is force-on-manipulated-object), and optional
    receptacle-side unwanted-contact sensors (sum-of-magnitudes scalar so
    opposing pushes cannot cancel). Sensors self-zero on reset; refresh()
    re-reads the filtered force matrices each tick."""

    post_clone_setup = False  # sensors bind regex paths; views resolve at sim.reset

    def __init__(
        self,
        cfg: ContactSensorSourceNodeCfg,
        env: DexProgramEnv,
        *,
        target_instance: Ref | None = None,
    ) -> None:
        self.env = env
        # object-target contact: one sensor per target (fixture) instance.
        # ``target_object_contact_path`` = the single-instance form;
        # ``target_object_contact_paths`` = one path per instance, the
        # force reported is the instance ``target_instance`` (N,) names
        # per env (the destination receptacle) — a penalty gated on the
        # destination seat must read the destination's contact, not
        # instance 0's
        self._target_paths: list[str] = (
            list(cfg.target_object_contact_paths)
            if cfg.target_object_contact_paths
            else ([cfg.target_object_contact_path] if cfg.target_object_contact_path else [])
        )
        if len(self._target_paths) > 1 and target_instance is None:
            raise ValueError(
                f"ContactSensorSourceNode: {len(self._target_paths)} target "
                f"contact paths need the target_instance input ((N,) long, "
                f"which instance each env's penalty reads)"
            )
        if len(self._target_paths) <= 1 and target_instance is not None:
            raise ValueError(
                "ContactSensorSourceNode: target_instance is only meaningful "
                "with more than one target_object_contact_paths entry"
            )
        self._target_instance = target_instance
        self._target_instance_checked = False
        self.fingertip_contact_forces = OutTensor()
        self.num_fingers_in_contact = OutTensor()
        # (N, 1)-shaped variant for the observation concat, which joins
        # same-rank tensors
        self.num_fingers_in_contact_obs = OutTensor()
        for name in cfg.finger_bodies:
            setattr(self, f"contact_force_{name}", OutTensor())
        # the selected (destination) instance's force-on-object (N, 3) and
        # magnitude (N,), plus every instance's force (N, K, 3)
        self.object_target_contact_scalar = OutTensor()
        self.object_target_contact_force = OutTensor()
        self.object_target_contact_force_all = OutTensor()
        if cfg.compute_receptacle_unwanted_contact:
            self.receptacle_unwanted_contact_force = OutTensor()
            self.receptacle_unwanted_contact_scalar = OutTensor()
            self.receptacle_unwanted_contact_obs = OutTensor()
        self._target_sensor_force_sign = 1.0
        self._target_sensors: list[Any] = []
        self._setup_done = False

    @staticmethod
    def _target_sensor_key(k: int) -> str:
        return "contact_target" if k == 0 else f"contact_target_{k}"

    @cached_property
    def _backend(self) -> IsaacContactSensor:
        return backend_sim(type(self).__name__, ContactSensorSim, CONTACT_SENSOR_SIMS, self.env)

    def _filtered_force_matrix(self, sensor: Any, label: str) -> torch.Tensor:
        """Return filtered contact forces as an ``(N, B, M, 3)`` tensor."""
        force_matrix = self._backend.force_matrix(sensor)
        force_matrix_t = None if force_matrix is None else force_matrix.torch
        if force_matrix_t is None or 0 in force_matrix_t.shape:
            raise RuntimeError(
                f"Contact sensor {label!r} has no filtered force matrix. "
                "A non-empty filter_prim_paths_expr is required."
            )
        if force_matrix_t.ndim != 4 or force_matrix_t.shape[-1] != 3:
            raise RuntimeError(
                f"Contact sensor {label!r} returned {self._backend.force_field} with "
                f"shape {tuple(force_matrix_t.shape)}; expected (N, B, M, 3)."
            )
        return force_matrix_t

    def setup_scene(self) -> None:
        """Create the fingertip, object and target contact sensors in the scene."""
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        from dextrah.sensors.contact import expand_body_pattern

        env = self.env
        cfg = self.cfg

        self._finger_sensors: dict[str, list[Any]] = {}
        for finger_name, body_name in cfg.finger_bodies.items():
            sensors = []
            for body_idx, concrete_body_name in enumerate(expand_body_pattern(body_name)):
                sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path=(
                            f"/World/envs/env_.*/{cfg.robot_prim_name}/{concrete_body_name}"
                        ),
                        update_period=0.0,
                        history_length=1,
                        debug_vis=False,
                        filter_prim_paths_expr=[cfg.manipulated_object_contact_path],
                    )
                )
                sensors.append(sensor)
                env.scene.sensors[f"contact_{finger_name}_{body_idx}"] = sensor
            self._finger_sensors[finger_name] = sensors

        if cfg.manipulated_object_contact_path and cfg.create_manipulated_object_sensor:
            self._object_sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path=cfg.manipulated_object_contact_path,
                    update_period=0.0,
                    history_length=1,
                )
            )
            env.scene.sensors["contact_object"] = self._object_sensor
        else:
            self._object_sensor = None

        # IL3/PhysX: a filtered sensor needs each filter expression to
        # resolve to exactly one body per env — kinematic receptacles
        # cannot be filter targets, so measure on the target filtered
        # by the object and negate (Newton's 3rd law). One sensor per
        # target instance.
        self._target_sensors = []
        for k, path in enumerate(self._target_paths):
            sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path=path,
                    update_period=0.0,
                    history_length=1,
                    filter_prim_paths_expr=[cfg.manipulated_object_contact_path],
                )
            )
            self._target_sensors.append(sensor)
            env.scene.sensors[self._target_sensor_key(k)] = sensor
        if self._target_sensors:
            self._target_sensor_force_sign = -1.0

        receptacle_contact_paths = cfg.receptacle_contact_paths
        if receptacle_contact_paths is None and self._target_paths:
            receptacle_contact_paths = list(self._target_paths)
        if cfg.compute_receptacle_unwanted_contact and receptacle_contact_paths:
            filter_paths = cfg.receptacle_contact_filter_paths
            if filter_paths is None:
                filter_paths = [cfg.robot_contact_filter_path, cfg.manipulated_object_contact_path]
            self._receptacle_sensors = []
            for sensor_idx, path in enumerate(receptacle_contact_paths):
                sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path=path,
                        update_period=0.0,
                        history_length=1,
                        filter_prim_paths_expr=list(filter_paths),
                    )
                )
                self._receptacle_sensors.append(sensor)
                env.scene.sensors[f"contact_receptacle_unwanted_{sensor_idx}"] = sensor
        else:
            self._receptacle_sensors = []

    def bind_scene(self) -> None:
        """Swap path: re-acquire the host-owned contact sensors from the
        live scene by the deterministic registry names setup_scene() used;
        a miss rejects loudly — nothing is authored here. Sensor filters
        are baked at creation, so a live sensor is only a valid binding if
        its prim path and filter match what THIS cfg would have created —
        verified per sensor, since a name-only match against a stage built
        for a different object layout would silently measure the wrong
        contacts."""
        from dextrah.sensors.contact import expand_body_pattern

        env = self.env
        cfg = self.cfg
        name = type(self).__name__

        def bound(key: str, prim_path: str, filter_paths: list[str] | None) -> Any:
            sensor = live_scene_entity(env, "sensors", key, name)
            live_path = sensor.cfg.prim_path
            live_filter = list(sensor.cfg.filter_prim_paths_expr or [])
            want_filter = list(filter_paths or [])
            if live_path != prim_path or live_filter != want_filter:
                raise RuntimeError(
                    f"{name}.bind_scene: live sensor '{key}' was created "
                    f"for prim_path={live_path!r} filter={live_filter!r} "
                    f"but this graph expects prim_path={prim_path!r} "
                    f"filter={want_filter!r} — the stage does not satisfy "
                    f"this graph; stage rebuild (worker restart) required"
                )
            return sensor

        self._finger_sensors = {}
        for finger_name, body_name in cfg.finger_bodies.items():
            self._finger_sensors[finger_name] = [
                bound(
                    f"contact_{finger_name}_{body_idx}",
                    (f"/World/envs/env_.*/{cfg.robot_prim_name}/{concrete_body_name}"),
                    [cfg.manipulated_object_contact_path],
                )
                for body_idx, concrete_body_name in enumerate(expand_body_pattern(body_name))
            ]

        if cfg.manipulated_object_contact_path and cfg.create_manipulated_object_sensor:
            self._object_sensor = bound("contact_object", cfg.manipulated_object_contact_path, None)
        else:
            self._object_sensor = None

        self._target_sensors = [
            bound(self._target_sensor_key(k), path, [cfg.manipulated_object_contact_path])
            for k, path in enumerate(self._target_paths)
        ]
        if self._target_sensors:
            self._target_sensor_force_sign = -1.0

        receptacle_contact_paths = cfg.receptacle_contact_paths
        if receptacle_contact_paths is None and self._target_paths:
            receptacle_contact_paths = list(self._target_paths)
        if cfg.compute_receptacle_unwanted_contact and receptacle_contact_paths:
            filter_paths = cfg.receptacle_contact_filter_paths
            if filter_paths is None:
                filter_paths = [cfg.robot_contact_filter_path, cfg.manipulated_object_contact_path]
            self._receptacle_sensors = [
                bound(f"contact_receptacle_unwanted_{sensor_idx}", path, list(filter_paths))
                for sensor_idx, path in enumerate(receptacle_contact_paths)
            ]
        else:
            self._receptacle_sensors = []

    def adopt(self) -> None:
        # reset() never writes sim (Isaac Lab contact sensors self-zero),
        # so the carry seed is the same buffer allocation; refresh()
        # re-reads live forces from the bound sensors on the next tick.
        self._ensure_setup()

    def _output_shapes(self) -> dict[str, tuple[int, ...]]:
        """Every published output with its shape: what refresh() writes
        and reset() zeroes per env."""
        N = self.env.num_envs
        shapes = {
            "fingertip_contact_forces": (N, len(self.cfg.finger_bodies)),
            "num_fingers_in_contact": (N,),
            "num_fingers_in_contact_obs": (N, 1),
            "object_target_contact_scalar": (N,),
            "object_target_contact_force": (N, 3),
            "object_target_contact_force_all": (N, max(len(self._target_paths), 1), 3),
        }
        for name in self.cfg.finger_bodies:
            shapes[f"contact_force_{name}"] = (N, 3)
        if self.cfg.compute_receptacle_unwanted_contact:
            shapes["receptacle_unwanted_contact_force"] = (N, 3)
            shapes["receptacle_unwanted_contact_scalar"] = (N,)
            shapes["receptacle_unwanted_contact_obs"] = (N, 1)
        return shapes

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        device = self.env.device
        for name, shape in self._output_shapes().items():
            setattr(self, name, torch.zeros(shape, device=device))
        self._setup_done = True

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        # Isaac Lab zeroes a reset env's sensors (no contact until its next
        # physics tick); the copies published here follow, or the first
        # observation of the new episode carries the ended episode's forces
        # until the next tick re-reads them
        self._ensure_setup()
        rows = slice(None) if env_ids is None else env_ids
        for name in self._output_shapes():
            getattr(self, name)[rows] = 0.0

    def refresh(self) -> None:
        self._ensure_setup()
        N = self.env.num_envs
        device = self.env.device
        threshold = self.cfg.contact_force_threshold

        fingertip = torch.zeros_like(self.fingertip_contact_forces)
        for i, (name, sensors) in enumerate(self._finger_sensors.items()):
            force_vec = torch.zeros(N, 3, device=device)
            for sensor_idx, sensor in enumerate(sensors):
                force_matrix = self._filtered_force_matrix(sensor, f"finger:{name}:{sensor_idx}")
                force_vec += force_matrix.sum(dim=(1, 2))
            setattr(self, f"contact_force_{name}", force_vec)
            fingertip[:, i] = torch.norm(force_vec, dim=-1)
        self.fingertip_contact_forces = fingertip

        in_contact = (fingertip > threshold).float().sum(dim=-1)
        self.num_fingers_in_contact = in_contact
        self.num_fingers_in_contact_obs = in_contact.unsqueeze(-1)

        if self._target_sensors:
            forces = torch.stack(
                [
                    self._filtered_force_matrix(sensor, f"object-target:{k}").sum(dim=(1, 2))
                    * self._target_sensor_force_sign
                    for k, sensor in enumerate(self._target_sensors)
                ],
                dim=1,
            )
            self.object_target_contact_force_all = forces  # (N, K, 3)
            if self._target_instance is not None:
                idx = self._target_instance.long()
                if idx.shape != (N,):
                    raise ValueError(
                        f"ContactSensorSourceNode: target_instance must be (N,)=({N},), got {tuple(idx.shape)}"
                    )
                K = forces.shape[1]
                # the index is a construction invariant of the fixture node: checked on the
                # first refresh (one device-to-host read), not once per tick
                if not self._target_instance_checked and bool((idx < 0).any() | (idx >= K).any()):
                    raise ValueError(
                        f"ContactSensorSourceNode: target_instance out of range [0, {K})"
                    )
                self._target_instance_checked = True
                target_force = forces[torch.arange(N, device=forces.device), idx]
            else:
                target_force = forces[:, 0]
            self.object_target_contact_force = target_force
            self.object_target_contact_scalar = torch.norm(target_force, dim=-1)

        if self._receptacle_sensors:
            unwanted_scalar = torch.zeros(N, device=device)
            unwanted_vec = torch.zeros(N, 3, device=device)
            for sensor_idx, sensor in enumerate(self._receptacle_sensors):
                force_matrix = self._filtered_force_matrix(sensor, f"receptacle:{sensor_idx}")
                # Sum magnitudes before reduction so opposing contacts
                # cannot cancel in the penalty scalar; the vector form is
                # net force, kept for diagnostics/aux heads.
                unwanted_scalar += torch.norm(force_matrix, dim=-1).sum(dim=(1, 2))
                unwanted_vec += force_matrix.sum(dim=(1, 2))
            self.receptacle_unwanted_contact_force = unwanted_vec
            self.receptacle_unwanted_contact_scalar = unwanted_scalar
            self.receptacle_unwanted_contact_obs = unwanted_scalar.unsqueeze(-1)


@dataclass(kw_only=True)
class ContactSensorSourceNodeCfg(NodeCfg):
    class_type = ContactSensorSourceNode
    # Articulation prim name under each env for finger sensor paths.
    robot_prim_name: str = "Robot"
    finger_bodies: dict[str, str]  # {finger_name: body_name}
    # Rigid-body prim expression for the manipulated object's contact sensor.
    manipulated_object_contact_path: str = "/World/envs/env_.*/object/.*"
    # Create the whole-object `contact_object` scene sensor (unfiltered).
    create_manipulated_object_sensor: bool = True
    # Single target-body expression; None leaves this target filter absent.
    target_object_contact_path: str | None = None
    # one path per target (fixture) instance; needs the target_instance input
    target_object_contact_paths: list[str] | None = None
    contact_force_threshold: float = 0.1  # N
    # Create fixture sensors for contacts outside the intended insertion pair.
    compute_receptacle_unwanted_contact: bool = False
    # Default robot filter of the receptacle unwanted-contact sensors.
    robot_contact_filter_path: str = "/World/envs/env_.*/Robot/.*"
    # Fixture-body expressions used by the unwanted-contact sensors.
    receptacle_contact_paths: list[str] | None = None
    # Contact filter expressions paired with the receptacle sensors.
    receptacle_contact_filter_paths: list[str] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.target_object_contact_path and self.target_object_contact_paths:
            raise ValueError(
                "ContactSensorSourceNode: give target_object_contact_path OR target_object_contact_paths, not both"
            )
