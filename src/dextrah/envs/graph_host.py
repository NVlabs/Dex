"""GraphHost: a resident owner for one live env that accepts behavior swaps.

S2 of the swappable-program-graphs design (v0, in-house prototype): the env
is built once per env-spec and never torn down; behavior arrives as DATA (a
spec naming a registered builder plus config overrides) and is swapped onto
the live stage through the S1 bind_scene path. On a dex-scale worker the
host is stashed on the executor (``dex_worker.graph_host = host``) so it
survives across scripts — the executor clears script globals after every
run, but executor attributes persist (the ``set_interactive_scene`` seam).

Transport is intentionally not bound here: a worker script, an HTTP verb
(the eventual ``/behavior/swap``), or a probe all call ``swap()`` the same
way and get the same swap-event record back.

Engine dependency: the swap path drives the engine's swap surface —
``Program.bind_scene()``, ``Program.state_dict()`` / ``load_state_dict()``,
``Program.setup(..., seed="adopt" | "reset")`` and ``Program.detach()``, which
ship in the same checkout (``src/dex_tensors``).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from dextrah.checkout import checkout_root
from dextrah.compat.isaaclab_presets import PresetCfg
from dextrah.program.obs_layout import check_observation_contract, observation_catalog

if TYPE_CHECKING:
    from dextrah.program.obs_layout import ObservationRecord


class SwapRejected(RuntimeError):
    """A behavior spec the live stage cannot host — never author, never
    guess: the caller decides between stage rebuild and worker restart."""


def _require_live_observation_contract(
    live: ObservationRecord | None, incoming: ObservationRecord
) -> ObservationRecord:
    """Return ``incoming`` if it records exactly the live roles, each matching structurally.

    The env's spaces and every learner and checkpoint reading them were sealed from the live
    record at build; nothing re-derives them after a swap.

    Raises:
        SwapRejected: the live env records no contract (a deploy build) or the roles,
            channels, shapes, dtypes or coordinates differ.
    """
    if live is None:
        raise SwapRejected("the live env records no observation contract (a deploy build)")
    if incoming.keys() != live.keys():
        raise SwapRejected(
            f"observation roles differ from the live stage: live {sorted(live)}, "
            f"incoming {sorted(incoming)}"
        )
    try:
        check_observation_contract(
            incoming,
            observation_catalog(live),
            roles={role: role for role in live},
            source="the live stage",
        )
    except ValueError as error:
        raise SwapRejected(str(error)) from error
    return incoming


def _require_live_stage(name: str, incoming: Any, current: Any) -> None:
    if type(incoming) is not type(current) or (
        incoming is not None and incoming.to_dict() != current.to_dict()
    ):
        raise SwapRejected(
            f"{name} differs from live stage — env-spec change (T3); "
            "rebuild the stage to change simulator configuration"
        )


# ── world preservation around the adopt-seeded dry cycle ─────────────────
# Program.setup() runs ONE DRY CYCLE of the real entries between its two
# seeding passes (the engine allocates every tensor, attributes reads and
# audits the exactly-once contract on the real hook code). seed="adopt" makes
# the SEEDING passes read-only, but the entries between them are the training
# hooks and they write the sim: every task's pre_physics_step sets the
# articulation's joint targets (ArticulationSourceNode.set_joint_targets) and the lift
# task's apply_action sets the object's permanent wrench
# (PrimitiveObjectSourceNode / MeshObjectSourceNode.apply_wrench), decimation
# times. The engine cannot preserve a world it does not own, so its contract
# (dex-tensors Program.setup docstring) is that the HOST does: snapshot what
# the entries write before setup(seed="adopt"), restore it after, so the
# world is exactly where the outgoing program left it when the incoming one
# takes its first real step. Nothing else in the dry cycle reaches the sim:
# fabric.step / wrench.step / sim_tick.step / last_actions.step are node
# state, and no physics step runs inside setup().


def snapshot_sim_targets(env: Any) -> dict[str, Any]:
    """Copy the actuator target commands of every articulation and the
    permanent-wrench buffers of every rigid object and articulation in the
    env's scene. Pure reads (clones); the live buffers are untouched."""
    import torch
    import warp as wp

    snap: dict[str, Any] = {"targets": {}, "wrenches": {}}
    for name, art in _scene_registry(env, "articulations").items():
        tc = art.actuators.target_command
        snap["targets"][name] = {
            kind: _as_torch(getattr(tc, kind)).clone()
            for kind in ("position", "velocity", "effort")
        }
    for name, asset in {
        **_scene_registry(env, "rigid_objects"),
        **_scene_registry(env, "articulations"),
    }.items():
        # only wrench-capable assets carry one (Isaac Lab attribute by asset type)
        composer = getattr(asset, "permanent_wrench_composer", None)
        if composer is None:
            continue
        snap["wrenches"][name] = {buf: wp.clone(getattr(composer, buf)) for buf in _WRENCH_BUFFERS}
    del torch
    return snap


def setup_preserving_world(env: Any, program: Any, *, carry: bool, **setup_kwargs: Any) -> None:
    """Run ``program.setup(**setup_kwargs)`` without leaving the dry cycle's
    sim writes in the live world. On the carry path the world is snapshotted
    first and written back in a ``finally``: a setup that fails after the
    entries wrote joint targets or wrenches (CameraSourceNode.adopt raises
    on every stereo / pose-randomized rig, after the dry cycle) must not
    hand the outgoing program a world it did not leave — the rollback puts
    the old program back in control of exactly the targets it last set.
    The reset path respawns the world and preserves nothing."""
    preserved = snapshot_sim_targets(env) if carry else None
    try:
        program.setup(**setup_kwargs)
    finally:
        if preserved is not None:
            restore_sim_targets(env, preserved)


def restore_sim_targets(env: Any, snap: dict[str, Any]) -> None:
    """Write a ``snapshot_sim_targets`` snapshot back: targets through the
    actuator command setters (full_data: the whole buffer), wrench buffers by
    copy into the composer's own arrays (its dirty/active flags are left as
    the dry cycle set them — a recompose of restored data is a no-op)."""
    import warp as wp

    arts = _scene_registry(env, "articulations")
    for name, kinds in snap["targets"].items():
        tc = arts[name].actuators.target_command
        tc.set_position_index(value=kinds["position"], full_data=True)
        tc.set_velocity_index(value=kinds["velocity"], full_data=True)
        tc.set_effort_index(value=kinds["effort"], full_data=True)
    assets = {**_scene_registry(env, "rigid_objects"), **arts}
    for name, bufs in snap["wrenches"].items():
        composer = assets[name].permanent_wrench_composer
        for buf, saved in bufs.items():
            wp.copy(getattr(composer, buf), saved)


_WRENCH_BUFFERS = (
    "global_force_w",
    "global_torque_w",
    "global_force_at_com_w",
    "local_force_b",
    "local_torque_b",
)


def _scene_registry(env: Any, kind: str) -> dict[str, Any]:
    return dict(getattr(env.scene, kind))


def _as_torch(value: Any):
    # Isaac Lab's ProxyArray exposes .torch; a plain tensor is itself
    return value.torch if hasattr(value, "torch") else value


# ── task-id resolution ─────────────────────────────────────────────────────
# A swap spec names a gym task id; the host resolves it the one way every
# entry point does (register_task, then the registered env-cfg entry point).
# An id gym does not know is rejected loudly, never resolved dynamically.


def env_cfg_class(task_id: str) -> Callable[[], Any]:
    """The env-cfg factory gym registers for ``task_id``: ``register_task``
    imports the task's gym_setup, and the spec's ``env_cfg_entry_point`` is
    the zero-arg cfg constructor. The host swaps program envs only, so an
    unknown id, and an id whose cfg names no program, are a ``SwapRejected``
    naming the id and the program ids."""
    import gymnasium as gym

    from dextrah.envs import register_task

    try:
        register_task(task_id)
    except ValueError:
        raise SwapRejected(
            f"unknown task id '{task_id}' (program ids: {program_task_ids()}) "
            f"— worker restart required"
        ) from None
    cfg_cls = gym.spec(task_id).kwargs["env_cfg_entry_point"]
    if not names_a_program(cfg_cls):
        raise SwapRejected(
            f"task id '{task_id}' resolves to {cfg_cls.__name__}, which names no program "
            f"(no PROGRAM); the host swaps program envs only (program ids: "
            f"{program_task_ids()}) — worker restart required"
        )
    return cfg_cls


def names_a_program(cfg_cls: Any) -> bool:
    """Whether an env-cfg class declares the program it builds: a ``PROGRAM``
    field whose default is a non-empty string. The configclass keeps every
    field default in a factory, so the declaration is read from the field,
    not from a class attribute. A base that leaves ``PROGRAM`` empty does
    not."""
    if not dataclasses.is_dataclass(cfg_cls):
        return False
    for field in dataclasses.fields(cfg_cls):
        if field.name == "PROGRAM":
            default = (
                field.default
                if field.default is not dataclasses.MISSING
                else field.default_factory()
            )
            return isinstance(default, str) and default != ""
    return False


def program_task_ids() -> list[str]:
    """The gym task ids the host accepts: every registered id whose env cfg
    names a program, resolved the way :func:`env_cfg_class` resolves them."""
    import gymnasium as gym

    from dextrah.envs import list_tasks, register_task

    ids = []
    for task_id in sorted(list_tasks()):
        register_task(task_id)
        if names_a_program(gym.spec(task_id).kwargs["env_cfg_entry_point"]):
            ids.append(task_id)
    return ids


def program_provenance(host_key: str, cfg: Any) -> dict[str, str]:
    """The ledger's record of the program a swap builds for ``host_key``:
    the built cfg names its program (``cfg.PROGRAM``) and the registry says
    which module owns that name right now (the installed tree or a
    dexhot_<hash> snapshot). Host keys are gym task ids and the registry is
    keyed by program name, so the cfg is the only bridge between the two; a
    cfg naming a program the registry does not carry is refused, naming
    both."""
    from dextrah.program.registry import get_registration_info, registered_builders

    name = cfg.PROGRAM
    try:
        info = get_registration_info(name)
    except KeyError:
        raise SwapRejected(
            f"host builder {host_key!r} builds program {name!r}, which is "
            f"not a registered program builder (registered: "
            f"{sorted(registered_builders())})"
        ) from None
    return {"name": info.name, "module": info.module, "qualname": info.qualname}


def _apply_overrides(cfg: Any, overrides: dict[str, Any]) -> None:
    """Dotted-path writes into the cfg; a path that does not already exist
    is rejected (an override must tune a knob, never invent one)."""
    import copy

    for path, value in overrides.items():
        parts = path.split(".")
        target = cfg
        for part in parts[:-1]:
            if isinstance(target, dict):
                if part not in target:
                    raise SwapRejected(f"override '{path}': no key '{part}'")
                target = target[part]
            else:
                if not hasattr(target, part):
                    raise SwapRejected(f"override '{path}': no attribute '{part}'")
                if isinstance(getattr(target, part), dict):
                    setattr(target, part, copy.deepcopy(getattr(target, part)))
                target = getattr(target, part)
        leaf = parts[-1]
        if isinstance(target, dict):
            if leaf not in target:
                raise SwapRejected(f"override '{path}': no key '{leaf}'")
            target[leaf] = value
        else:
            if not hasattr(target, leaf):
                raise SwapRejected(f"override '{path}': no attribute '{leaf}'")
            setattr(target, leaf, value)


def spec_hash(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


class GraphHost:
    """Owns one live env and the currently bound program.

    ``swap(spec)`` is the whole surface. A spec is::

        {"builder": "Dextrah-KukaAllegro-Pose-Lift-Program",   # a registered gym task id
         "cfg": {"static_params_dict.reward_weights.hand_to_object_weight": 0.25},
         "max_tier": 1,                  # optional: reject above this tier
         "code": {"commit": "<sha>"},    # optional: hot code push — load
                                         # the commit's hot subtree as a
                                         # dexhot snapshot before rebuild
         "env_state": "carry"}           # "carry" (default): adopt-seed the
                                         # new graph from the LIVE world +
                                         # carry node state (ADR ladder...)
                                         # from the old graph; "reset":
                                         # full respawn; {node: blob}:
                                         # carry, then override those nodes'
                                         # blobs (the PBT case — e.g. set
                                         # adr_stepper to a checkpoint's
                                         # level)

    Returns the swap event: accept/reject, computed tier, per-leg timings
    (build / bind / setup / detach), spec_hash — the record that stamps
    into run records and wandb (the audit doctrine applied to behavior).
    """

    def __init__(
        self,
        env: Any,
        initial_spec: dict[str, Any] | None = None,
        code_checkout_dir: str | None = None,
    ):
        self.env = env
        self.current_spec = initial_spec or {}
        self.current_hash = spec_hash(self.current_spec)
        self.swap_events: list[dict[str, Any]] = []
        # Hot code push state. The base commit is stamped at BOOT — the
        # refusal diff for every push is measured against the commit this
        # process's cold world came from, and the first push must have a
        # sound base to diff against. active_code_commit tracks the
        # behavior layer currently registered (boot commit until a push
        # succeeds); a failed push rolls the registry back to the copy
        # captured before it, so the layer stays the one this records.
        if code_checkout_dir is None:
            code_checkout_dir = str(checkout_root())
        self.code_checkout_dir = code_checkout_dir
        try:
            from dextrah.program.snapshot import HOT_PREFIX, _git

            base = _git(code_checkout_dir, "rev-parse", "HEAD").strip()
            # A dirty hot zone makes the base stamp unsound twice over:
            # the refusal diff would measure against code the worker is
            # not actually running, and a failure-restore would "restore"
            # HEAD-as-snapshot, which differs from the dirty boot layer.
            # No base -> pushes refuse until the checkout is committed.
            dirty = _git(
                code_checkout_dir, "status", "--porcelain", "--", HOT_PREFIX.rstrip("/")
            ).strip()
            if dirty:
                print(
                    f"[GraphHost] hot zone dirty at boot in "
                    f"{code_checkout_dir} — code pushes disabled "
                    f"(commit the checkout and restart):\n{dirty[:500]}",
                    flush=True,
                )
                base = None
            self.code_base_commit = base
        except Exception:  # noqa: BLE001 (no git checkout: pushes refused)
            self.code_base_commit = None
        self.active_code_commit = self.code_base_commit

    def _live_builder(self) -> str:
        """The live program's builder id for a refusal, as far as this host knows it."""
        if "builder" in self.current_spec:
            return f"'{self.current_spec['builder']}'"
        return "the boot program (no initial spec)"

    # env-spec identity: the fields a behavior swap must never change.
    # Runs on the cfg AFTER the spec's overrides and BEFORE the host sizes
    # it to the live stage: a builder's class default for scene.num_envs is
    # a launch default, not a declaration, so only a spec that overrides
    # "scene.num_envs" explicitly is held to the live cohort size. (Sizing
    # first and comparing after would compare live against live.)
    def _env_spec_guard(self, cfg: Any, overrides: dict[str, Any]) -> None:
        from dextrah.envs.program_env_cfg import derive_physics

        live = self.env
        _require_live_stage("renderer_cfg", cfg.renderer_cfg, live.cfg.renderer_cfg)
        # The live leaf went through derive_physics, which replaces Newton's stock MJWarp
        # manager with the program's graph-safe one for the renderer just matched: compare
        # the incoming leaf as the build will derive it. Invalid cadence or spawn mode
        # can leave that leaf unchanged, so derivation refusals must reject the swap too.
        try:
            derive_physics(cfg)
        except ValueError as error:
            raise SwapRejected(f"physics configuration invalid for live stage: {error}") from error
        _require_live_stage("sim.physics", cfg.sim.physics, live.cfg.sim.physics)
        if cfg.spawns_objects_per_env() != live.cfg.spawns_objects_per_env():
            raise SwapRejected(
                "object spawn mode differs from live stage — env-spec change (T3); "
                "rebuild the stage to change object spawning"
            )
        declared = overrides.get("scene.num_envs")
        if declared is not None and int(declared) != int(live.num_envs):
            raise SwapRejected(
                f"num_envs {declared} != live {live.num_envs} — "
                f"env-spec change (T3); park-and-reuse / recycle domain"
            )
        live_cams = bool(live.cfg.cameras)
        spec_cams = bool(cfg.cameras)
        if live_cams != spec_cams:
            raise SwapRejected(
                "camera presence differs from live stage — env-spec change "
                "(T3); park-and-reuse / recycle domain"
            )

    def _restore_code_layer(
        self, code_report: Any, registry_before: Any, event: dict[str, Any]
    ) -> None:
        """A swap failed AFTER a code push registered the new layer: the
        env still runs the OLD graph, so the registry must go back to
        exactly the layer that graph came from — otherwise the next
        spec-only swap silently builds the failed code. ``registry_before``
        is the registry captured before the push; restoring it (installed
        base or live snapshot alike) also removes any builder name the
        rejected snapshot introduced, and cannot itself fail.
        """
        if code_report is None:
            return
        from dextrah.program.snapshot import rollback_push

        event["code_unloaded"] = rollback_push(registry_before, self.active_code_commit)
        event["code_restored"] = self.active_code_commit

    def swap(self, spec: dict[str, Any]) -> dict[str, Any]:
        event: dict[str, Any] = {
            "spec_hash": spec_hash(spec),
            "prev_hash": self.current_hash,
            "tier": 1,  # v0: every accepted swap is T1
            "status": "rejected",
            "legs_s": {},
        }
        t_total = time.monotonic()
        code_report = None
        registry_before = None
        try:
            if "builder" not in spec:
                raise SwapRejected("swap spec names no 'builder'")
            builder = env_cfg_class(spec["builder"])
            max_tier = spec.get(
                "max_tier", 1
            )  # a request may allow deeper tiers; 1 unless it says so
            if event["tier"] > max_tier:
                raise SwapRejected(
                    f"computed tier {event['tier']} exceeds requested max_tier {max_tier}"
                )

            # env-state mode: carry (default) adopt-seeds the new graph
            # from the live world and carries node state from the old one;
            # reset is a full respawn; a dict is carry plus
            # explicit per-node blob overrides (the PBT case).
            env_state = spec.get("env_state", "carry")
            state_overrides: dict[str, Any] = {}
            if isinstance(env_state, dict):
                state_overrides, env_state = env_state, "carry"
            if env_state not in ("carry", "reset"):
                raise SwapRejected(
                    f"env_state {env_state!r}: 'carry', 'reset', or a {{node: blob}} override dict"
                )

            # Code-push leg (hot code push): load the pushed commit's hot
            # subtree as a dexhot_<hash> snapshot BEFORE the rebuild — the
            # builders re-register, so the build below runs the new code.
            # Refusal (cold files changed / unknown commit) is a
            # SwapRejected: the old graph keeps running untouched.
            code = spec.get("code")
            if code:
                if self.code_base_commit is None:
                    raise SwapRejected(
                        "code push requested but no base commit was "
                        "stamped at boot (no git checkout, or hot zone "
                        "dirty at boot — see worker log) — relaunch"
                    )
                from dextrah.program.registry import snapshot_registry
                from dextrah.program.snapshot import SnapshotRefused, push_snapshot

                t0 = time.monotonic()
                # the push transaction spans the load AND the build below:
                # the registry as of here is what a failed build restores
                registry_before = snapshot_registry()
                try:
                    code_report = push_snapshot(
                        self.code_checkout_dir, code["commit"], self.code_base_commit
                    )
                except SnapshotRefused as e:
                    raise SwapRejected(str(e)) from e
                event["legs_s"]["code_push"] = round(time.monotonic() - t0, 3)
                event["code"] = code_report.as_event()

            # Revive leg: dex-scale workers stop the timeline AND null the
            # thread-local current-stage pointer between scripts. The USD
            # stage object itself survives (the env holds it) — re-point
            # the thread-local at it, then sim.reset() re-initializes the
            # PhysX views into the SAME stage (assets self-heal on play; no
            # re-authoring). Private-API touch is prototype-grade: the
            # production fix is the worker loop preserving the stage
            # context for resident envs. Caveat: runtime-written sim state
            # (e.g. the perturbed table pose) reverts to authored values
            # across a stop; the bind read-back keeps the world
            # self-consistent either way.
            t0 = time.monotonic()
            revived = False
            from isaaclab.sim.utils import stage as stage_utils

            if stage_utils.get_current_stage() is None:
                stage_utils._context.stage = self.env.scene.stage
                revived = True
            # Consult the TIMELINE, not SimulationContext.is_playing() —
            # workers pause the timeline directly, so the context's cached
            # flag goes stale (stale-True made env.step block forever in
            # wait_for_playing; measured on 9315). Paused (views preserved)
            # needs only play; stopped (views dead) needs the full reset —
            # a probe read on a live handle discriminates.
            import omni.timeline

            timeline = omni.timeline.get_timeline_interface()
            if not timeline.is_playing():
                timeline.play()
                views_ok = True
                for registry in (self.env.scene.rigid_objects, self.env.scene.articulations):
                    for asset in registry.values():
                        try:
                            _ = asset.data.root_pos_w
                        except Exception:  # noqa: BLE001
                            views_ok = False
                        break
                if not views_ok:
                    self.env.sim.reset()
                revived = True
            if revived:
                event["legs_s"]["revive"] = round(time.monotonic() - t0, 3)

            t0 = time.monotonic()
            cfg = builder()
            # A behavior swap reuses the existing simulator. Unselected presets
            # inherit its resolved settings; overrides must still match that stage.
            if isinstance(cfg.sim.physics, PresetCfg):
                cfg.sim.physics = copy.deepcopy(self.env.cfg.sim.physics)
            if isinstance(cfg.renderer_cfg, PresetCfg):
                cfg.renderer_cfg = copy.deepcopy(self.env.cfg.renderer_cfg)
            overrides = spec.get("cfg", {})  # cfg overrides are optional in a request
            _apply_overrides(cfg, overrides)
            self._env_spec_guard(cfg, overrides)
            cfg.scene.num_envs = self.env.num_envs
            # Provenance: which behavior layer this build resolves
            # (installed tree vs dexhot_<hash> — the ledger's answer to
            # "what was this run training on"), recorded before the build
            # so an unregistered program is a refusal, not a mid-build
            # KeyError.
            event["program_builder"] = program_provenance(spec["builder"], cfg)
            program = cfg.build_program(self.env)
            event["legs_s"]["build"] = round(time.monotonic() - t0, 3)

            t0 = time.monotonic()
            program.bind_scene()
            event["legs_s"]["bind"] = round(time.monotonic() - t0, 3)

            import torch

            old = self.env.program
            # Capture carried node state from the OUTGOING graph before the
            # incoming one goes live (buffers stay valid until detach).
            carried: dict[str, Any] = {}
            if env_state == "carry":
                carried = old.state_dict()
                # Partial overrides COMPOSE with carry: dict overrides
                # shallow-merge into the carried blob (override keys win)
                # instead of replacing it. A replace would silently drop
                # carried keys the override omits — e.g. an ADR override
                # of {"adr_increment": N} without "baseline" would leave
                # the fresh stepper's re-baselined (already-advanced)
                # ranges as the interpolation origin: double-advanced
                # randomization while wandb reports level N.
                for name, blob in state_overrides.items():
                    base = carried.get(name)
                    if isinstance(base, dict) and isinstance(blob, dict):
                        carried[name] = {**base, **blob}
                    else:
                        carried[name] = blob
            self.env.swap_program(program)
            t0 = time.monotonic()
            try:
                # action dim from the ENV's resolved cfg — a fresh builder
                # cfg's action_space is unresolved until env construction
                zeros = torch.zeros(
                    self.env.num_envs, self.env.cfg.action_space, device=self.env.device
                )
                # carry: the dry cycle's entries write joint targets and the
                # object wrench (see snapshot_sim_targets); hold the world
                # where the outgoing program left it across the dry cycle,
                # on success AND on a failed setup (the rollback below puts
                # the old program back: it must find its own targets).
                # reset respawns the world anyway — nothing to preserve.
                setup_preserving_world(
                    self.env,
                    program,
                    carry=(env_state == "carry"),
                    warmup_args={"pre_physics_step": (zeros,)},
                    warmup_repeats={"apply_action": cfg.decimation},
                    seed="adopt" if env_state == "carry" else "reset",
                )
                contract = _require_live_observation_contract(
                    self.env.observation_contract,
                    cfg.observation_contract(program, self.env.profile),
                )
            except Exception:
                self.env.swap_program(old)  # setup failed: old program
                # The failed program already ran bind_scene (and possibly
                # a first reset that built its fabric adapter on a cache
                # miss) — detach it so its FabricNode's warp streams /
                # captured CUDA graph are parked or freed rather than
                # leaked. Best-effort: rollback must not mask the
                # original setup failure.
                try:
                    program.detach()
                except Exception:  # noqa: BLE001
                    pass
                raise  # still owns the env
            event["legs_s"]["setup"] = round(time.monotonic() - t0, 3)

            if env_state == "carry":
                t0 = time.monotonic()
                try:
                    report = program.load_state_dict(carried)
                except Exception:
                    # A carried blob the new node can't apply is a failed
                    # swap, not a half-carried one: same rollback as a
                    # setup failure — the old program still owns the env.
                    event["legs_s"]["state"] = round(time.monotonic() - t0, 3)
                    self.env.swap_program(old)
                    try:
                        program.detach()
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                event["legs_s"]["state"] = round(time.monotonic() - t0, 3)
                event["env_state"] = {
                    "mode": "carry",
                    "applied": report["applied"],
                    "skipped": report["skipped"],
                    "overrides": sorted(state_overrides),
                }
            else:
                event["env_state"] = {"mode": "reset"}

            t0 = time.monotonic()
            old.detach()
            event["legs_s"]["detach"] = round(time.monotonic() - t0, 3)

            self.env.observation_contract = contract
            self.current_spec = spec
            self.current_hash = event["spec_hash"]
            event["status"] = "ok"
            event["env_reused"] = True
            if code_report is not None:
                # The pushed layer is now the live one: record it and drop
                # superseded dexhot modules from sys.modules (the old
                # graph is detached; nothing can run their code again).
                self.active_code_commit = code_report.commit
                from dextrah.program.snapshot import unload_superseded

                event["code"]["unloaded"] = unload_superseded(code_report.tag)
        except SwapRejected as e:
            event["reason"] = str(e)
            self._restore_code_layer(code_report, registry_before, event)
        except BaseException:
            self._restore_code_layer(code_report, registry_before, event)
            raise
        finally:
            event["legs_s"]["total"] = round(time.monotonic() - t_total, 3)
            self.swap_events.append(event)
            print(
                f"[GraphHost] swap {event['status']} "
                f"spec={event['spec_hash']} legs={event['legs_s']}"
                + (f" reason={event.get('reason')}" if event["status"] != "ok" else ""),
                flush=True,
            )
        return event
