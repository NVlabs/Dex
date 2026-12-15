"""The generic env-program driver.

A thin DirectRLEnv shell containing nothing task-specific: the cfg's
``build_program`` field names the builder; everything else is dispatch.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp
from isaaclab.envs import DirectRLEnv

if TYPE_CHECKING:
    from gymnasium import spaces
    from isaaclab.cloner import ClonePlan
    from isaaclab.envs.common import VecEnvStepReturn

    from dextrah.nodes.scene.adr_stepper import ADRStepperNode
    from dextrah.program.obs_layout import ObservationRecord

from dextrah.adr.state import validate_adr_state_payload
from dextrah.envs.program_env_cfg import program_physics_backend
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import CurriculumTrack
from dextrah.program.checks import check_reset_order
from dextrah.program.contract import ADRHandle
from dextrah.robots.base import RobotProfile, create_action_layout


def _batch_space(space: spaces.Space, num_envs: int) -> spaces.Space:
    """``gym.vector.utils.batch_space`` that keeps a Dict's declared key order (it sorts)."""
    from collections import OrderedDict

    from gymnasium import spaces
    from gymnasium.vector.utils import batch_space

    if isinstance(space, spaces.Dict):
        return spaces.Dict(
            OrderedDict((name, _batch_space(leaf, num_envs)) for name, leaf in space.spaces.items())
        )
    return batch_space(space, num_envs)


def prototypes_cloned_elsewhere(plan: ClonePlan, clone_template: str) -> list[str]:
    """The clone-plan sources authored under an env's root that the plan does not clone into
    that env.

    Args:
        plan: The published clone plan.
        clone_template: The env root path with ``{}`` for the env id.

    Returns:
        The misrouted source paths, in plan order. Sources outside every env root are skipped.
    """
    head, tail = clone_template.split("{}")
    env_root = re.compile(re.escape(head) + r"(\d+)" + re.escape(tail) + "/")
    # A source sits under one env root, so only that world's members are read: linear in the
    # env count. A batched world query over every prototype is quadratic when each env
    # authors its own source.
    topology = plan.topology
    layout = topology.world_prototype_layout
    members = topology.world_prototypes
    member_starts = topology.world_prototype_starts
    misrouted = []
    for prototype, cfg in enumerate(plan.asset_cfgs):
        # Sensor declarations have no spawner, and a spawner without an authored path is
        # placed by the plan in each world it lands in; neither is a source that can be
        # misrouted.
        spawn = getattr(cfg, "spawn", None)
        source = None if spawn is None else spawn.spawn_path
        if source is None:
            continue
        match = env_root.match(source)
        if match is None:
            continue
        env = int(match.group(1))
        if env >= len(layout):
            misrouted.append(source)
            continue
        # World prototype i occupies members[member_starts[i + 1] : member_starts[i + 2]]
        # (index 0 is the shared world).
        world = layout[env]
        if prototype not in members[member_starts[world + 1] : member_starts[world + 2]]:
            misrouted.append(source)
    return misrouted


class DexProgramEnv(DirectRLEnv):
    def __init__(self, cfg: Any, render_mode: str | None = None, **kwargs: Any) -> None:
        # Closed until DirectRLEnv.__init__ opens it (its own first lines do
        # the same): the program is built BEFORE super(), so close() on a
        # half-built env must read a plain attribute, never a default.
        self._is_closed = True
        self._policy_observation_requested = True
        self._camera_observation_requested = False
        self.requested_observation_keys: tuple[str, ...] = ()
        self.refresh_policy_observations = True
        self.refresh_camera_observations = True
        self._in_control_step = False
        profile = RobotProfile(cfg.profile_cfg)
        profile.load_urdf()
        self._action_layout = create_action_layout(profile)
        cfg.action_space = self._action_layout.total_dim
        self.profile = profile

        # BEFORE super(): DirectRLEnv.__init__ calls _setup_scene(), which
        # needs the program's scene nodes to exist.
        self.cfg = cfg
        # The simulator every source node's sim_io implements, read once from the
        # cfg's physics leaf (program_physics_backend).
        self.physics_backend = program_physics_backend(cfg)
        self.program = cfg.build_program(self)
        self._cycle_live = False
        # Newton's per-step CUDA-graph replay check (_require_cuda_graph); None on PhysX.
        self._newton_solver = (
            type(cfg.sim.physics.solver_cfg).__name__
            if self.physics_backend is PhysicsBackend.NEWTON
            else None
        )
        self._newton_steps_seen = 0

        super().__init__(cfg, render_mode, **kwargs)
        self._check_runtime_physics()

        # The dry cycle pulls every obs — including RTX sensors, whose
        # warp-side buffers are invalid until a render has run. The dry
        # cycle runs before any reset, so render here first.
        if self.sim.get_setting("/isaaclab/render/rtx_sensors"):
            self.sim.render()
        self._dry_cycle()
        self.observation_contract = self._observation_contract()
        self._configure_observation_cadence()

        self.cfg.observation_space = self._derive_observation_space()
        print("[DexProgramEnv] observation space: " + repr(self.cfg.observation_space))
        self._configure_gym_env_spaces()

    def _check_runtime_physics(self) -> None:
        """The physics guards that need the opened simulator. A refusal closes the env
        first: the refusal stays the raised error, a failed cleanup is a note on it, never
        its cause."""
        try:
            self._require_per_substep_loop()
            self._require_one_world_per_env()
        except Exception as construction_error:
            try:
                self.close()
            except Exception as close_error:
                construction_error.add_note(f"environment cleanup also failed: {close_error!r}")
            raise

    def _require_per_substep_loop(self) -> None:
        """Refuse a physics manager that folds the decimation into one ``step()`` (Newton
        does only on its native-actuator path, ``NewtonManager.handles_decimation``; KA and
        RS state implicit actuators): the program's ``expected_steps`` count one
        ``apply_action`` per physics substep, which that path does not run."""
        if self._physics_handles_decimation:
            raise RuntimeError(
                f"{type(self.cfg).__name__}: the physics manager folds "
                f"decimation={self.cfg.decimation} into one step() "
                "(DirectRLEnv._physics_handles_decimation), but the program expects one "
                "apply_action per physics substep (its expected_steps); the program env "
                "runs DirectRLEnv's per-substep loop only."
            )

    def _require_one_world_per_env(self) -> None:
        """Refuse a Newton model that did not build one physics world per env: every
        per-env row a source node reads or writes, and the pre-clone authoring routed
        env_K <- prototype K, assume it."""
        if self.physics_backend is not PhysicsBackend.NEWTON:
            return
        from isaaclab_newton.physics import NewtonManager

        world_count = int(NewtonManager.get_model().world_count)
        if world_count != self.num_envs:
            raise RuntimeError(
                f"Newton constructed {world_count} physics worlds for "
                f"{self.num_envs} environments. This indicates invalid "
                "scene replication topology."
            )

    def _dry_cycle(self) -> None:
        """One dry cycle, then the audit that needs its recorded reads.

        The cycle allocates every tensor, records per-entry reads, exercises
        the engine's audits and re-seeds (RNG-guarded). Its reset wave is the
        real one, scene sources included, so a reset read that re-derives
        onto owned state reset after it — directly from a refreshing source
        (the respawned object, re-read before its own reset) or through a
        chain (a stale metric behind a stateless node) — is refused here,
        before the first episode, not found after days of training. The CPU
        suite runs the same cycle on the fake env with the simulator sources
        cut (resets stubbed, outputs pinned) and audits one source's real
        reset — the articulation's, on a recorder — in its own gate; the
        other sources' real resets are audited on a Kit build only.
        """
        zeros = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)
        self.program.setup(
            warmup_args={"pre_physics_step": (zeros,)},
            warmup_repeats={"apply_action": self.cfg.decimation},
        )
        check_reset_order(self.program)
        print(self.program.graph.check_wiring())

    def _observation_contract(self) -> ObservationRecord | None:
        """The structural record of every role the dry cycle observed, which a checkpoint
        writer stamps and a behaviour swap must match; None in a deploy build, whose robot-side
        channels are inert: its host records the roles it serves itself."""
        if self.program.graph.is_deploy_build:
            return None
        return self.cfg.observation_contract(self.program, self.profile)

    def _derive_observation_space(self) -> spaces.Dict:
        from collections import OrderedDict

        from dex_tensors.engine import InertValue
        from gymnasium import spaces

        obs, _aux = self.program.warmup_returns["get_observations"]

        def box(value: torch.Tensor) -> spaces.Box:
            return spaces.Box(-np.inf, np.inf, shape=tuple(value.shape[1:]))

        # Role-keyed obs; the payload TYPE carries the mode — a dict of
        # named channels becomes a Dict space (insertion order IS the
        # network input layout the task pinned; OrderedDict because
        # gymnasium sorts plain-dict keys), a bare tensor a packed Box.
        # Deploy-sim builds: robot-side entries are dead sentinels (inert
        # regions) — the space is the live remainder, filtered per leaf.
        roles = OrderedDict()
        for role, payload in obs.items():
            if isinstance(payload, dict):
                roles[role] = spaces.Dict(
                    OrderedDict(
                        (key, box(value))
                        for key, value in payload.items()
                        if not isinstance(value, InertValue)
                    )
                )
            elif not isinstance(payload, InertValue):
                roles[role] = box(payload)
        return spaces.Dict(roles)

    def _configure_gym_env_spaces(self) -> None:
        """Publish the role Dict in Isaac Lab's own policy / critic convention.

        DirectRLEnv wraps the whole of ``cfg.observation_space`` under
        ``single_observation_space["policy"]`` — right for a flat policy
        space, one level too deep for the role Dict
        ``_derive_observation_space`` returns (policy / critic / teacher →
        channels): dex-rl reads ``single_observation_space`` first and
        flattens exactly one level. So the role Dict IS
        ``single_observation_space``. ``observation_space`` stays what
        DirectRLEnv published for it — the batched role tree, which dex-rl
        sizes every role from by channel name — and ``state_space`` batches
        the critic role; both in declared channel order (gymnasium's
        ``batch_space`` sorts a Dict's keys). The action spaces, the zero
        action tensor and the placeholder call ``DirectRLEnv.__init__``
        makes before the program's warmup (``cfg.observation_space = 0``)
        stay DirectRLEnv's.
        """
        from gymnasium import spaces

        super()._configure_gym_env_spaces()
        roles = self.cfg.observation_space
        if not isinstance(roles, spaces.Dict):
            return
        if "policy" not in roles.spaces:
            raise ValueError(
                f"the program declares no 'policy' observation role; roles: {list(roles.spaces)}"
            )
        self.single_observation_space = roles
        self.observation_space = _batch_space(roles, self.num_envs)
        self.state_space = (
            _batch_space(roles["critic"], self.num_envs) if "critic" in roles.spaces else None
        )

    def _setup_scene(self) -> None:
        from dextrah.nodes.scene.cloning import (
            clone_environments,
            filter_scene_collisions,
            prepare_scene_clone_roots,
        )

        pre_clone_ids: set[int] = set()

        def clone(pre: list[Any]) -> None:
            pre_clone_ids.update(id(node) for node in pre)
            clone_environments(self.scene, pre, self.num_envs)

        prepare_scene_clone_roots(self.scene, self.num_envs)
        nodes = self.program.setup_scene(self.scene, clone=clone)
        self._require_pre_clone_scene(nodes, pre_clone_ids)
        self._require_prototypes_cloned_home()
        filter_scene_collisions(self.scene, nodes)

    def _require_pre_clone_scene(self, nodes: list[Any], pre_clone_ids: set[int]) -> None:
        """Refuse a Newton scene with a node authored after cloning: the model is built
        from the clone plan and never sees such a prim. Every per-env source with a Newton
        implementation authors before cloning; the catalog fixture has none. This check is
        the backstop for ``validate_program_cfg``, which refuses a cfg declaring such nodes
        (``post_clone_scene_nodes``) before the env and its stage exist."""
        if self.physics_backend is not PhysicsBackend.NEWTON:
            return
        # Use the engine's actual partition passed to the clone callback.
        late = [type(node).__name__ for node in nodes if id(node) not in pre_clone_ids]
        if late:
            raise ValueError(
                f"Newton physics does not support scene nodes authored after cloning "
                f"({', '.join(late)}). Newton requires the pre-clone prototype path so its "
                "replication context can build one independent physics world per environment."
            )

    def _require_prototypes_cloned_home(self) -> None:
        """Refuse a Newton clone plan that does not clone each prototype into the env it was
        authored in. A per-world source (one scaled prototype per env) is that env's object
        only when the plan routes env_K <- prototype K; the round-robin assignment over the
        product of the groups' sources keeps that only while one group has more than one
        source."""
        if self.physics_backend is not PhysicsBackend.NEWTON:
            return
        from isaaclab.sim import SimulationContext

        plan = SimulationContext.instance().get_clone_plan()
        if plan is None:
            raise RuntimeError("Newton scene setup did not publish a clone plan")
        misrouted = prototypes_cloned_elsewhere(plan, self.scene.cloner_cfg.clone_template)
        if misrouted:
            raise RuntimeError(
                f"The clone plan does not clone {len(misrouted)} prototype(s) into the env "
                f"they were authored in (first: {misrouted[0]}): more than one clone group "
                "has several sources, and Newton needs one physics world per environment "
                "built from that env's own prototype."
            )

    def swap_program(self, program: Any) -> None:
        """Install a swapped-in program, including GraphHost's rollback path. The cycle
        boundary belongs to the outgoing program — its counters were
        settled by its last audit and the incoming program's setup() ends
        at a boundary — so the next step must open a FRESH cycle, not
        audit the new program for steps the old one ran."""
        self.program = program
        self._cycle_live = False
        self._configure_observation_cadence()

    def _configure_observation_cadence(self) -> None:
        from dextrah.nodes.delay import CameraDelayNode
        from dextrah.nodes.scene.camera import CameraSourceNode

        self._observation_refs = self.program.observation_refs()
        self._auxiliary_refs = self.program.auxiliary_refs()
        self._declared_observation_keys = {
            key
            for role, payload in self._observation_refs.items()
            for key in (payload if isinstance(payload, dict) else (role,))
        }
        self._cadence_obs = None
        self._pending_reset_renders = False
        self._cadence_cameras = tuple(
            node for node in self.program.graph.nodes.values() if isinstance(node, CameraSourceNode)
        )
        self._camera_history_refs = tuple(
            self.program.graph.ref(key)
            for name, node in self.program.graph.nodes.items()
            if self.cfg.policy_observations_at_decision_steps and isinstance(node, CameraDelayNode)
            for key in sorted(self.program.graph.reads(name))
        )
        self._camera_history_sources = {ref.node for ref in self._camera_history_refs}
        self.requested_observation_keys = ()

    def request_policy_observation(self, required: bool) -> None:
        """Request student inputs for the next reached control state.

        Use Python bools: tensor truth conversion may synchronize CUDA.
        Requests are inert when decision cadence is disabled; observations stay live.
        """
        if not isinstance(required, bool):
            raise TypeError("Policy observation requests must be bool")
        self._policy_observation_requested = required

    def request_observation_keys(self, keys: tuple[str, ...], *, camera: bool) -> None:
        """Request fresh declared teacher inputs independently of student inference.

        With cadence disabled, requests are inert and all observations stay live.
        """
        if not self._declared_observation_keys.issuperset(keys):
            raise ValueError(
                f"Undeclared selective observation keys: {sorted(set(keys) - self._declared_observation_keys)}"
            )
        self.requested_observation_keys = keys
        self.request_camera_observation(camera)

    def request_camera_observation(self, required: bool) -> None:
        """Request images for a teacher or video without refreshing student features.

        Inert when decision cadence is disabled; the ordinary camera schedule applies.
        """
        if not isinstance(required, bool):
            raise TypeError("Camera observation requests must be bool")
        self._camera_observation_requested = required

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Advance physics at control rate; gate student work by declared demand."""
        if not self.cfg.policy_observations_at_decision_steps:
            return super().step(action)
        self.refresh_policy_observations = self._policy_observation_requested
        self.refresh_camera_observations = (
            self.refresh_policy_observations or self._camera_observation_requested
        )
        self._policy_observation_requested = True
        self._camera_observation_requested = False
        self._in_control_step = True
        render_enabled = self.render_enabled
        self.render_enabled = render_enabled and (
            self.refresh_camera_observations or bool(self._camera_history_refs)
        )
        for camera in self._cadence_cameras:
            camera.set_image_capture(
                self.refresh_camera_observations or camera in self._camera_history_sources
            )
        try:
            return super().step(action)
        finally:
            self.render_enabled = render_enabled
            self._in_control_step = False
            self.requested_observation_keys = ()

    # ── the five hooks: pure dispatch ──────────────────────────────────

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self._cycle_live:
            self.program.assert_cycle_complete()
        self._cycle_live = True
        self.program.sync_multi_gpu()
        self.program.pre_physics_step(actions)

    def _apply_action(self) -> None:
        self.program.apply_action()  # sim_tick.step()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.program.get_dones()

    def _get_rewards(self) -> torch.Tensor:
        self._require_cuda_graph()
        reward, extras = self.program.get_rewards()
        self.extras.update(extras)
        return reward

    def _require_cuda_graph(self) -> None:
        """Under Newton, raise once the solver steps eagerly instead of replaying its
        captured CUDA graph, without adding an output. Once per env step, after its
        physics; no device synchronization."""
        if self._newton_solver is None:
            return
        # Keep the optional Newton runtime out of PhysX construction; Python caches
        # this module after the first Newton step.
        from dextrah.newton.capture import require_runtime_cuda_graph

        self._newton_steps_seen += 1
        require_runtime_cuda_graph(self._newton_solver, self._newton_steps_seen)

    def _get_observations(self) -> dict[str, Any]:
        """Return borrowed observation mappings and tensors, valid until the next step.

        Collectors must copy decision inputs before advancing the environment.
        """
        # Read after physics and resets, before the next cycle pushes the ring.
        # This captures only raw sources, leaving student preprocessing lazy.
        for ref in self._camera_history_refs:
            getattr(ref.node, ref.attr)
        if self._pending_reset_renders and self.refresh_camera_observations:
            if self.render_enabled and self.sim.is_rendering and self.has_rtx_sensors:
                for _ in range(self.cfg.num_rerenders_on_reset):
                    self.sim.render()
                self._pending_reset_renders = False
        if (
            not self.cfg.policy_observations_at_decision_steps
            or self.refresh_policy_observations
            or self._cadence_obs is None
        ):
            obs, aux_info = self.program.get_observations()
            # Borrow the mappings as well as their live tensors. Reusing them
            # avoids per-control copies; replay storage snapshots before stepping.
            self._cadence_obs = obs
        else:
            obs = self._cadence_obs
            for role, payload in self._observation_refs.items():
                if isinstance(payload, dict):
                    for key, ref in payload.items():
                        if role == "critic" or key in self.requested_observation_keys:
                            obs[role][key] = getattr(ref.node, ref.attr)
                elif role == "critic" or role in self.requested_observation_keys:
                    obs[role] = getattr(payload.node, payload.attr)
            aux_info = {
                key: getattr(ref.node, ref.attr) for key, ref in self._auxiliary_refs.items()
            }
        self.extras["aux_info"] = aux_info
        # Force async renderer/warp kernels to complete before env.step
        # returns — without this fence, camera-obs reads can race the
        # renderer (epoch-0 crash class).
        wp.synchronize()
        return obs

    def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
        # Even a synchronized in-step reset retains the executor's decision
        # phase; reset rows are masked until that boundary requests fresh inputs.
        explicit_reset = not self._in_control_step
        if explicit_reset:
            self.refresh_policy_observations = True
            self.refresh_camera_observations = True
            for camera in self._cadence_cameras:
                camera.set_image_capture(True)
        super()._reset_idx(env_ids)  # event manager first, as today
        self.program.reset(env_ids)
        if self.cfg.policy_observations_at_decision_steps:
            # Reset writes poses without a physics step. Teacher and critic
            # reads must see fresh kinematics even while student images wait.
            self.sim.forward()
            if self.cfg.num_rerenders_on_reset and self.has_rtx_sensors:
                self._pending_reset_renders = not self.refresh_camera_observations
            # DirectRLEnv.reset only renders when rerenders are configured.
            # An explicit reset still needs a fresh first decision image.
            if (
                explicit_reset
                and self.render_enabled
                and self.sim.is_rendering
                and self.cfg.num_rerenders_on_reset == 0
            ):
                self.sim.render()

    # ── lifecycle ────────────────────────────────────────────────────────

    def close(self) -> None:
        """Release the program's buffers, then DirectRLEnv's teardown.

        Native teardown knows nothing about ``self.program``, whose engine
        buffers (every node output and owned-state slot, every external's
        buffer) would otherwise outlive the env through gymnasium's wrapper
        chain. ``Program.release_buffers()`` drops those references and
        latches the graph released, so a later compute raises instead of
        re-allocating. Idempotent: a closed or never-opened env returns at
        the guard.
        """
        if self._is_closed:
            return
        self.program.release_buffers()
        super().close()

    # ── ADR curriculum persistence (checkpoint env_state hooks) ──────────

    def _adr_stepper(self) -> ADRStepperNode | None:
        return ADRHandle(self.program).stepper

    def _curriculum_tracks(self) -> dict[str, Any]:
        """The program's curriculum-track nodes (the ``CurriculumTrack`` marker), by node name."""
        return {
            name: node
            for name, node in self.program.graph.nodes.items()
            if isinstance(node, CurriculumTrack)
        }

    def get_adr_state(self) -> dict[str, Any]:
        """Serializable ADR curriculum state for the checkpoint's ``env_state``.

        Saves the stepper's last all-reduced cross-rank minimum. A rank can
        transiently sit one increment ahead of the slowest rank; restoring
        rank 0's local count would move that slower rank past an advancement
        gate it never passed. On one rank the minimum equals
        ``num_increments()``. A program with curriculum-track nodes adds their
        state blobs under ``tracks``.
        """
        stepper = self._adr_stepper()
        state: dict[str, Any] = {
            "adr_increment": 0 if stepper is None else stepper.global_min_increment()
        }
        tracks = {name: node.get_state() for name, node in self._curriculum_tracks().items()}
        if tracks:
            state["tracks"] = tracks
        return state

    def validate_adr_state(self, env_state: Mapping[str, Any]) -> dict[str, Any]:
        """Validate an ADR payload against this env without mutating it.

        Raises:
            TypeError: not a mapping, ``adr_increment`` not an int, or
                ``tracks`` not a mapping.
            ValueError: keys other than ``adr_increment`` and ``tracks``, a
                negative level, a nonzero level for a task without an ADR
                stepper, or a level above ``cfg.num_adr_increments``.
        """
        if not isinstance(env_state, Mapping):
            raise TypeError("ADR state must be a mapping")
        tracks = env_state.get("tracks")
        if tracks is not None and not isinstance(tracks, Mapping):
            raise TypeError("ADR state tracks must be a mapping of track blobs")
        validated: dict[str, Any] = validate_adr_state_payload(
            {key: value for key, value in env_state.items() if key != "tracks"}
        )
        if tracks is not None:
            validated["tracks"] = dict(tracks)
        adr_increment = validated["adr_increment"]
        stepper = self._adr_stepper()
        if stepper is None:
            if adr_increment != 0:
                raise ValueError(
                    f"ADR state adr_increment {adr_increment} cannot be restored: "
                    "the task declares no ADR stepper"
                )
            return validated
        # Probe lazy ADR setup now so an invalid ADR table fails here, not
        # after a partial restore.
        stepper.num_increments()
        if adr_increment > self.cfg.num_adr_increments:
            raise ValueError(
                f"ADR state adr_increment {adr_increment} exceeds the task's "
                f"num_adr_increments {self.cfg.num_adr_increments}"
            )
        return validated

    def set_adr_state(
        self, env_state: Mapping[str, Any] | None, *, allow_missing: bool = False
    ) -> None:
        """Restore ADR curriculum state captured by ``get_adr_state()``.

        Validates before it sets (``validate_adr_state``). A checkpoint
        without env_state (``None``) is refused on a task with a curriculum
        (an ADR stepper or curriculum-track nodes) unless the run opts in with
        ``allow_missing`` — the dex-rl host's ``--allow_missing_adr_state`` —
        which restarts the curriculum at ``cfg.starting_adr_increments`` with
        a loud print. A task without either has no curriculum to restore and
        accepts ``None`` or a zero level silently. Curriculum tracks restore
        before the stepper; a live track without a blob, or a blob without a
        live track, is printed as a warning (the dex-rl resume path carries
        the level alone).
        """
        stepper = self._adr_stepper()
        tracks = self._curriculum_tracks()
        if env_state is None:
            if stepper is None and not tracks:
                return
            if not allow_missing:
                raise ValueError(
                    "checkpoint carries no ADR env_state and the task runs an ADR "
                    "curriculum: resuming would restart it at "
                    f"starting_adr_increments={self.cfg.starting_adr_increments} "
                    "while the policy weights resume trained. Pass "
                    "--allow_missing_adr_state (set_adr_state(allow_missing=True)) "
                    "to accept that on purpose."
                )
            print(
                "[DexProgramEnv] WARNING: checkpoint carries no ADR env_state; "
                "allow_missing accepted — the curriculum restarts at "
                f"starting_adr_increments={self.cfg.starting_adr_increments} "
                "while the policy weights resume trained."
            )
            return
        validated = self.validate_adr_state(env_state)
        # curriculum tracks first (independent of the stepper's presence);
        # a live track missing from the blob restarts silently trained —
        # make that LOUD (pre-tracks checkpoints do this).
        blobs = validated.get("tracks", {})
        for name, node in tracks.items():
            if name in blobs:
                node.set_state(blobs[name])
                print(
                    f"[DexProgramEnv] curriculum track restored: {name} "
                    f"level {blobs[name].get('level')}"
                )
            else:
                print(
                    f"[DexProgramEnv] WARNING: checkpoint env_state has "
                    f"no blob for curriculum track '{name}' — that "
                    f"ladder restarts at starting_increments while the "
                    f"policy weights resume trained."
                )
        for name in blobs:
            if name not in tracks:
                print(
                    f"[DexProgramEnv] WARNING: env_state track blob "
                    f"'{name}' has no matching node in this graph — "
                    f"dropped."
                )
        if stepper is None:
            return
        adr_increment = validated["adr_increment"]
        stepper.set_num_increments(adr_increment)
        print(f"[DexProgramEnv] ADR curriculum restored from checkpoint: level {adr_increment}")
