"""The Kit-free program robot host: one deploy build of a plan's robot processes, ticked.

``ProgramRobotHost`` builds the task's own program once, with the union of the plan's
non-privileged processes as its members, so a cut between them (the fabric state into the
policy, the policy's targets into the fabric) is wiring, never a pin. Every other input port
gets a fixed buffer sized and typed by the plan (``ports.input_specs``): the device streams
the loop stages and the frozen ports (``scaffold.resolve_frozen_statics``) are pinned on their
refs, ports that read one ref share one buffer, and the policy's actions are staged in a
buffer of the plan's actions spec and handed to ``pre_physics_step``. Each ``Sourced`` port
gets an operator buffer seeded from the plan's ``default``.

Modes come from the ``Sourced`` ports: every source name is a mode, and a port a mode does not
name stays on its ``initial`` source. A mode that selects a port's wired source runs the
policy — the observations, the driver's forward, ``pre_physics_step`` (the action memory and
one fabric wave) — and resolves every plan output but a network input that reads a
stand-in's substitute, which stays as the decision read it (``decision_reads``). A mode on
operator sources pins the operator buffers on the ports' wired refs and steps only the graph's
fabric node, resolving the outputs of the processes that read the ``Sourced`` ports and each
stand-in's substitute. ``home`` (when the plan declares
``home_target``) is the cortex mode with the fabric's arm attractors on joint space; every
other mode keeps them on the commanded pose. Entering a policy mode starts an episode.
The host boots the source mode its caller names (``boot``): the launcher boots ``policy``. The
operator modes stay because the plan declares them (its schema and digest); no process in this
tree selects one.
``get_dones``, ``get_rewards`` and ``apply_action`` never run.

On a CUDA device each distinct compute is recorded once at construction and every tick
replays it; on the CPU the same compute runs eagerly. Each tick ends with a resolving read of
the outputs it computes; between ticks, ``output()`` reads the raw
buffers (``Program.buffer``) the tick left and compute nothing.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from dex_tensors.engine import DeployBuild, capture_tick, pin, touch, unpin

from dextrah.deployment.checkpoint_metadata import plan_declaration_digest
from dextrah.deployment.program.ports import input_specs, is_sourced, output_specs
from dextrah.deployment.program.scaffold import (
    check_plan_nominals,
    check_plan_tactile,
    nominal_speed_refusals,
    resolve_frozen_statics,
)
from dextrah.deployment.program.schema import (
    REEXPORT,
    load_plan,
    verify_commanded_inputs,
    verify_plan_digest,
)
from dextrah.program.contract import PORT, SOURCE, FabricHandle
from dextrah.program.deploy import wired_downstream
from dextrah.program.obs_layout import check_observation_contract, validate_observation_catalog

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from os import PathLike
    from types import SimpleNamespace

    from dex_tensors.engine import ExternalInput, Graph, TensorRef

    from dextrah.deployment.checkpoint_metadata import CheckpointMetadata
    from dextrah.deployment.policy_driver import DeploymentPolicyDriver
    from dextrah.deployment.program.ports import PortSpec

# the observation group the policy network reads
POLICY_GROUP = "policy"
# the mode that returns the arm to the plan's home target over the cortex sources
HOME = "home"
# the fabric's arm attractors: the commanded pose, or the joint-space home target
POSE = "pose"
CSPACE = "cspace"


class Feed(Protocol):
    """One device source of declared ports: a camera, a stereo pair, a tactile map.

    A poll delivers every port of the feed or none, under one wall stamp; the delivery
    count ``frames`` and the newest delivered stamp ``last_stamp_ns`` are the launcher's
    report.
    """

    ports: tuple[str, ...]
    frames: int

    @property
    def last_stamp_ns(self) -> int | None:
        """Wall stamp of the last delivered sample, or None before the first delivery."""
        ...

    def poll(self) -> tuple[dict[str, torch.Tensor], int] | None:
        """Each port's newest frame since the last poll and their wall stamp in ns, or None."""
        ...

    def close(self) -> None:
        """Release the feed's transport."""
        ...


class RobotHost(Protocol):
    """What ``robot_loop.run`` drives."""

    step_dt: float
    feeds: tuple[Feed, ...]
    inputs: Mapping[str, torch.Tensor]

    @property
    def mode(self) -> str: ...

    @property
    def reset_count(self) -> int: ...

    def set_mode(self, mode: str) -> None: ...

    def stage(self, port: str, value: torch.Tensor) -> None: ...

    def reset(self, env_ids: torch.Tensor | None = None) -> None: ...

    def tick(self) -> None: ...

    def joint_targets(self) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass(frozen=True)
class Mode:
    """One runtime mode: the source each ``Sourced`` port reads (port -> source name),
    whether the policy runs, and the fabric's arm attractor."""

    name: str
    sources: Mapping[str, str]
    runs_policy: bool
    arm_action_mode: str


class ProgramRobotHost:
    """A program task's robot side on one device, driven one control tick at a time.

    Attributes:
        plan: the validated deployment plan.
        program: the union deploy build.
        modes: every mode the plan declares, by name.
        driver: the policy driver.
        step_dt: the control period in seconds (the scaffold's).
        feeds: the caller's device sources, each named by its ports.
        inputs: externally driven buffers by port — the device streams (the joints and
            the feeds) and the policy actions. Frozen inputs are pinned by tensor ref in
            ``program``; their process-local port names need not be unique across processes.
        operator: each ``Sourced`` port's operator target, by port.
    """

    def __init__(
        self,
        plan_path: str | PathLike[str],
        env: SimpleNamespace,
        *,
        meta: CheckpointMetadata | None,
        sidecar: str | None,
        make_driver: Callable[[dict[str, torch.Tensor]], DeploymentPolicyDriver],
        feeds: Sequence[Feed],
        boot: str,
    ) -> None:
        """Build, check the plan against the running task, pin, record and boot.

        Args:
            plan_path: the run's ``deployment_plan.json``.
            env: the run's ``program_scaffold``; its device is the host's.
            meta: the run's checkpoint-metadata sidecar; missing structural metadata refuses.
            sidecar: the sidecar's path, named by the frozen-port refusals.
            make_driver: called once after program setup and checkpoint-contract validation
                with the policy observations.
            feeds: device sources whose ports, pairwise disjoint, are the plan's device inputs
                other than the joints.
            boot: the source mode the host comes up in, one of the plan's sources and never
                ``home``; the launcher passes ``SOURCE.POLICY``.

        Raises:
            PlanSchemaError: the plan fails the schema, or its commanded inputs or digest
                differ from the running declaration's.
            ValueError: checkpoint observation metadata is missing, malformed or differs
                from the completed policy contract; a nominal speed is outside its declared range or lacks bounds;
                the plan lacks a nominal the task declares, or its tactile record is
                not the task's (STALE PLAN); the program
                has no policy observation group of channels, or the plan cannot feed one of
                them; the plan has no joint input or joint target output; the feeds' ports
                miss, exceed or repeat the plan's device streams; two ports read one ref as different buffers; a
                device or operator port name has conflicting bindings across processes; a
                frozen value is not its port's buffer; a ``Sourced`` entry is not what
                ``Sourced`` declares or has no usable default, or the ports start under
                different sources; ``boot`` is no source mode of the plan.
            FrozenPortError: a frozen port neither the plan nor the sidecar pins.
        """
        source = f"sidecar {sidecar}"
        recorded = validate_observation_catalog(
            None if meta is None else meta.obs_contract, source=source
        )
        self.plan = load_plan(plan_path)
        refused = nominal_speed_refusals(self.plan)
        if refused:
            raise ValueError("[host] invalid nominal speed:\n  " + "\n  ".join(refused))
        procs = {
            name: proc for name, proc in self.plan["processes"].items() if not proc["privileged"]
        }
        members = {member for proc in procs.values() for member in proc["members"]}
        env.cfg.deploy_build = DeployBuild("+".join(procs), members)
        program = env.cfg.build_program(env)
        for name, proc in procs.items():
            check_plan_nominals(program.deployment_plan, proc["frozen_nominals"], name)
        check_plan_tactile(program.deployment_plan, self.plan)
        verify_commanded_inputs(self.plan, program.deployment_plan)
        verify_plan_digest(
            self.plan, plan_declaration_digest(program.graph, program.deployment_plan)
        )
        graph = program.graph
        self.program = program
        self.step_dt = env.step_dt
        self.feeds = tuple(feeds)

        observations = program.observation_refs()
        if not isinstance(observations.get(POLICY_GROUP), dict):
            raise ValueError(
                f"the program has no {POLICY_GROUP!r} observation group of channels (its "
                f"groups: {sorted(observations)}) — nothing feeds the policy network"
            )
        actors = [name for name, proc in procs.items() if PORT.POLICY_ACTIONS in proc["inputs"]]
        if len(actors) != 1:
            raise ValueError(
                f"the policy's actions port {PORT.POLICY_ACTIONS!r} must be an input of one "
                f"robot process; it is of {actors}"
            )
        # the training build's rule, on the plan: a channel's producer is a robot-side member,
        # or its ref is a declared input (a student's noisy joints are the q stream itself)
        declared = {
            entry
            for proc in procs.values()
            for entry in proc["inputs"].values()
            if not is_sourced(entry)
        }
        for channel, ref in observations[POLICY_GROUP].items():
            key = graph.ref_key(ref)
            if key.partition(".")[0] not in members and key not in declared:
                raise ValueError(
                    f"policy obs {channel!r} reads {key!r}, which no member of the robot "
                    f"processes {sorted(procs)} produces and none declares as an input — the "
                    f"plan cannot feed the network"
                )

        # Device ports are host-wide; frozen ports retain their process-local names.
        # Every alias of one tensor ref reuses its buffer, independent of port names.
        self.inputs: dict[str, torch.Tensor] = {}
        self.operator: dict[str, torch.Tensor] = {}
        self._streamed: dict[str, torch.Tensor] = {}  # device port -> its buffer
        streamed_refs: dict[str, str] = {}  # device port -> ref key
        shared: dict[str, tuple[str, PortSpec, bool, torch.Tensor]] = {}
        self._destinations: dict[str, TensorRef | ExternalInput] = {}  # Sourced port -> wired ref
        sourced: dict[str, dict[str, Any]] = {}  # Sourced port -> its plan entry
        self._sourced = sourced
        for name, proc in procs.items():
            specs = input_specs(self.plan, name)
            statics, _ = resolve_frozen_statics(proc, name, meta, sidecar, env.device)
            for port, entry in proc["inputs"].items():
                spec = specs[port]
                if is_sourced(entry):
                    if port in sourced or port in streamed_refs:
                        raise ValueError(
                            f"Sourced port {port!r} of process {name!r} repeats a host-wide "
                            "device or operator port"
                        )
                    sourced[port] = entry
                    self._destinations[port] = graph.ref(_wired_source(port, name, entry))
                    self.operator[port] = _operator_target(port, entry["default"], spec, env)
                    continue
                if entry.rpartition(".")[0] in members:
                    continue  # a cut between the robot processes: wired inside the union
                if port == PORT.POLICY_ACTIONS:
                    self._actions = torch.zeros(spec.shape, dtype=spec.dtype, device=env.device)
                    self.inputs[port] = self._actions
                    continue
                frozen = port in proc["frozen"]
                if entry in shared:
                    first, first_spec, first_frozen, buffer = shared[entry]
                    if (first_spec, first_frozen) != (spec, frozen):
                        raise ValueError(
                            f"ports {first!r} and {port!r} read one ref {entry!r} as "
                            f"{_kind(first_frozen)} {first_spec} and {_kind(frozen)} {spec}"
                        )
                else:
                    buffer = torch.zeros(spec.shape, dtype=spec.dtype, device=env.device)
                    pin(graph.ref(entry), buffer)
                    shared[entry] = (port, spec, frozen, buffer)
                if frozen:
                    _copy_frozen(buffer, port, name, statics[port])
                else:
                    if port in sourced:
                        raise ValueError(
                            f"device port {port!r} of process {name!r} repeats a host-wide "
                            "operator port"
                        )
                    if port in streamed_refs and streamed_refs[port] != entry:
                        raise ValueError(
                            f"device port {port!r} binds different refs {streamed_refs[port]!r} "
                            f"and {entry!r} in the robot processes"
                        )
                    self._streamed[port] = buffer
                    streamed_refs[port] = entry
                    self.inputs[port] = buffer

        self._outputs = {
            port: key for proc in procs.values() for port, key in proc["outputs"].items()
        }
        for port in (PORT.Q, PORT.QD):
            if port not in self._streamed:
                raise ValueError(
                    f"the plan's robot processes stream no device input {port!r} — the "
                    f"plant's joints have nowhere to land"
                )
        for port in (PORT.JOINT_POS_TARGET, PORT.JOINT_VEL_TARGET):
            if port not in self._outputs:
                raise ValueError(
                    f"the plan's robot processes declare no output {port!r} — the host has "
                    f"no joint target to write"
                )
        joint_refs = {streamed_refs[PORT.Q], streamed_refs[PORT.QD]}
        expected = [port for port, key in streamed_refs.items() if key not in joint_refs]
        declared = [port for feed in self.feeds for port in feed.ports]
        missing = [port for port in expected if port not in declared]
        extra = sorted({port for port in declared if port not in expected})
        overlapping = sorted({port for port in declared if declared.count(port) > 1})
        if missing or extra or overlapping:
            raise ValueError(
                f"the feeds are not the plan's device streams {expected}: missing {missing}, "
                f"extra {extra}, delivered by more than one feed {overlapping}"
            )

        self.modes = _modes(sourced, procs)
        sources = sorted(set(self.modes) - {HOME})
        if boot not in sources:
            raise ValueError(
                f"boot mode {boot!r} is none of the plan's source modes {sources}: the robot "
                f"process boots {SOURCE.POLICY!r}"
            )
        self._fabric = FabricHandle.resolve(program).node
        nodes = graph.nodes
        outputs = {key for proc in procs.values() for key in proc["outputs"].values()}
        # A control that reuses its decision's action resolves none of the network's inputs, as
        # a training env that observes at decision steps resolves none: an encoder among them
        # would otherwise run on every control. Only the acting process's own are left: what
        # another robot process puts out is resolved on every control, a channel or not.
        (actor,) = actors
        channels = {graph.ref_key(ref) for ref in observations[POLICY_GROUP].values()}
        elsewhere = {
            key for name, proc in procs.items() if name != actor for key in proc["outputs"].values()
        }
        network_inputs = channels.intersection(procs[actor]["outputs"].values()) - elsewhere
        control_outputs = _reads(nodes, outputs - network_inputs)
        decision_outputs = _reads(nodes, decision_reads(graph, outputs, network_inputs))
        # Outside the policy the sample still follows the frames, at the look the policy
        # left, for an operator's view of what the policy would see.
        substitutes = _reads(nodes, {scope.substitute_key for scope in graph.stand_ins()})
        fabric_outputs = _reads(
            nodes,
            {
                key
                for proc in procs.values()
                if any(map(is_sourced, proc["inputs"].values()))
                for key in proc["outputs"].values()
            },
        )
        # Every ref a member reads is touched at the top of each tick, so every member the
        # tick reaches recomputes: the eager tick never serves a memo, and a recording holds
        # every kernel — including those a reset or a mode entry invalidates between ticks.
        touched = [graph.ref(key) for key in sorted(set().union(*map(graph.reads, members)))]
        # the boot cycle audit and first episode start, on the policy path's wiring
        program.setup(
            warmup_args={"pre_physics_step": (self._actions,)},
            entries=["pre_physics_step", "get_observations"],
        )
        check_observation_contract(
            env.cfg.observation_contract(program, env.profile, roles=(POLICY_GROUP,)),
            recorded,
            roles={POLICY_GROUP: POLICY_GROUP},
            source=source,
        )
        self.driver = make_driver(self._policy_obs())
        self._chunk_step = 0
        self._reset_count = 0
        self._ticks: dict[tuple[bool, frozenset[str]], tuple[Callable[[], None], ...]] = {}
        for mode in self.modes.values():
            key = self._compute_key(mode)
            self._ticks[key] = (
                tuple(
                    self._policy_tick(
                        touched, decision_outputs if offset == 0 else control_outputs, offset
                    )
                    for offset in range(self.driver.action_chunk_size)
                )
                if mode.runs_policy
                else (self._operator_tick(touched, fabric_outputs + substitutes),)
            )
        # the outputs are the running code's buffers: they must be the ones the plan recorded
        for name in procs:
            for port, spec in output_specs(self.plan, name).items():
                buffer = program.buffer(procs[name]["outputs"][port])
                if tuple(buffer.shape) != spec.shape or buffer.dtype != spec.dtype:
                    raise ValueError(
                        f"output {port!r} of process {name!r} is shape {tuple(buffer.shape)} "
                        f"and dtype {buffer.dtype} in the running task; the plan recorded "
                        f"shape {spec.shape} and dtype {spec.dtype} — {REEXPORT}"
                    )
        self._pinned: set[str] = set()
        self._runs = self._ticks
        if torch.device(env.device).type == "cuda":
            self._runs = {}
            for mode in self.modes.values():
                key = self._compute_key(mode)
                if key in self._runs:
                    continue
                self._pin_sources(mode)
                if mode.runs_policy:
                    self.driver.validate_capture_state_storage(self._policy_obs())
                self._runs[key] = tuple(
                    capture_tick(tick, device=env.device).replay for tick in self._ticks[key]
                )
        self._apply_mode(self.modes[boot])
        # recording advanced the episode; every host comes up at an episode start
        self.reset()

    # ── the RobotHost surface ─────────────────────────────────────────────────────────

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def reset_count(self) -> int:
        """Number of successful host resets, including construction and mode entry."""
        return self._reset_count

    def set_mode(self, mode: str) -> None:
        """Select a declared mode before the next tick; entering a policy mode starts an
        episode at once, the fabric re-seeded from the joints staged now — under
        ``robot_loop.run``, call it from the ``commands`` callback, after the tick's stage.

        Raises:
            ValueError: the plan declares no such mode.
        """
        if mode not in self.modes:
            raise ValueError(
                f"mode {mode!r} is not declared by this plan; its modes are {sorted(self.modes)}"
            )
        entering_policy = self.modes[mode].runs_policy and mode != self._mode
        self._apply_mode(self.modes[mode])
        if entering_policy:
            self.reset()

    def stage(self, port: str, value: torch.Tensor) -> None:
        """Copy a frame or the joints into the port's fixed buffer.

        Raises:
            ValueError: the port is no device stream of the plan, or the value is not its
                buffer's shape and dtype.
        """
        buffer = self._streamed.get(port)
        if buffer is None:
            raise ValueError(
                f"port {port!r} is not a device stream of this plan; its streams are "
                f"{sorted(self._streamed)}"
            )
        if value.shape != buffer.shape or value.dtype != buffer.dtype:
            raise ValueError(
                f"port {port!r} staged with shape {tuple(value.shape)} and dtype {value.dtype}; "
                f"the plan declares shape {tuple(buffer.shape)} and dtype {buffer.dtype}"
            )
        buffer.copy_(value)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Episode start: the graph (the action memory zeroed, the fabric re-seeded from the
        staged joints), the driver's state and the action stage."""
        self.program.reset(env_ids)
        self.driver.reset(env_ids)
        self._actions.zero_()
        self._chunk_step = 0
        self._reset_count += 1

    def tick(self) -> None:
        """One control tick of the current mode: a replay on CUDA, the eager compute on CPU."""
        self._run()

    def joint_targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The plan's joint position and velocity target buffers."""
        return self.output(PORT.JOINT_POS_TARGET), self.output(PORT.JOINT_VEL_TARGET)

    def output(self, port: str) -> torch.Tensor:
        """The raw buffer of a robot process's output port, as the last tick left it: a
        policy observation's as the last decision left it, when a decision spans several ticks.

        Raises:
            ValueError: no robot process declares the port.
        """
        key = self._outputs.get(port)
        if key is None:
            raise ValueError(
                f"port {port!r} is no output of the plan's robot processes; their outputs "
                f"are {sorted(self._outputs)}"
            )
        return self.program.buffer(key)

    # ── modes and the tick bodies ────────────────────────────────────────────────────

    def _compute_key(self, mode: Mode) -> tuple[bool, frozenset[str]]:
        """What a mode computes: whether the policy runs, and the ports on operator buffers."""
        return mode.runs_policy, _operator_ports(self._sourced, mode.sources)

    def _pin_sources(self, mode: Mode) -> None:
        operator = self._compute_key(mode)[1]
        for port, ref in self._destinations.items():
            if port in operator and port not in self._pinned:
                pin(ref, self.operator[port])
                self._pinned.add(port)
            elif port not in operator and port in self._pinned:
                unpin(ref)
                self._pinned.discard(port)

    def _apply_mode(self, mode: Mode) -> None:
        self._pin_sources(mode)
        self._fabric.set_arm_action_mode(mode.arm_action_mode)
        self._phase_runs = self._runs[self._compute_key(mode)]
        self._run = self._phase_runs[0] if len(self._phase_runs) == 1 else self._run_chunk
        self._mode = mode.name

    def _run_chunk(self) -> None:
        self._phase_runs[self._chunk_step]()
        self._chunk_step = (self._chunk_step + 1) % len(self._phase_runs)

    def _policy_obs(self) -> dict[str, torch.Tensor]:
        return self.program.get_observations()[0][POLICY_GROUP]

    def _policy_tick(
        self,
        touched: list[Any],
        reads: list[tuple[Any, str]],
        chunk_step: int,
    ) -> Callable[[], None]:
        def tick() -> None:
            for ref in touched:
                touch(ref)
            observations = self._policy_obs() if chunk_step == 0 else {}
            self._actions.copy_(self.driver.forward(observations, chunk_step=chunk_step))
            self.program.pre_physics_step(self._actions)
            for node, attr in reads:
                getattr(node, attr)

        return tick

    def _operator_tick(
        self, touched: list[Any], reads: list[tuple[Any, str]]
    ) -> Callable[[], None]:
        def tick() -> None:
            for ref in touched:
                touch(ref)
            self._fabric.step()
            for node, attr in reads:
                getattr(node, attr)

        return tick


def _kind(frozen: bool) -> str:
    return "frozen" if frozen else "streamed"


def _wired_source(port: str, process: str, entry: Mapping[str, Any]) -> str:
    """A ``Sourced`` entry's wired ref key, once the entry holds what ``Sourced`` guarantees
    at declaration (the schema reads none of it): its three fields, sources named by
    strings, an ``initial`` among them and exactly one wired source (a ref key names its
    node: ``node.attr``).

    Raises:
        ValueError: naming the port, its process and the field that breaks.
    """
    where = f"Sourced port {port!r} of process {process!r}"
    missing = [field for field in ("sources", "initial", "default") if field not in entry]
    if missing:
        raise ValueError(f"{where} has no {missing} — {REEXPORT}")
    sources, initial = entry["sources"], entry["initial"]
    if not (isinstance(sources, dict) and all(isinstance(key, str) for key in sources.values())):
        raise ValueError(
            f"{where} has 'sources' {sources!r}, not a mapping of source names to ref keys "
            f"or topics — {REEXPORT}"
        )
    if not isinstance(initial, str) or initial not in sources:
        raise ValueError(
            f"{where} has 'initial' {initial!r}, none of its sources {sorted(sources)} — {REEXPORT}"
        )
    wired = [key for key in sources.values() if "." in key]
    if len(wired) != 1:
        raise ValueError(
            f"{where} has wired sources {wired} in 'sources'; it needs exactly one, its "
            f"destination — {REEXPORT}"
        )
    return wired[0]


def _operator_target(port: str, default: Any, spec: PortSpec, env: SimpleNamespace) -> torch.Tensor:
    """A ``Sourced`` port's operator buffer, holding the plan's bring-up target."""
    if default is None:
        raise ValueError(
            f"Sourced port {port!r} declares no default — its operator buffer would hold no "
            f"bring-up target"
        )
    target = torch.as_tensor(default, dtype=spec.dtype, device=env.device)
    if tuple(target.shape) != spec.shape:
        raise ValueError(
            f"Sourced port {port!r} has a default of shape {tuple(target.shape)}; the plan "
            f"declares shape {spec.shape}"
        )
    return target


def _copy_frozen(buffer: torch.Tensor, port: str, process: str, value: torch.Tensor) -> None:
    if value.shape != buffer.shape or value.dtype != buffer.dtype:
        raise ValueError(
            f"frozen port {port!r} of process {process!r} resolves to shape "
            f"{tuple(value.shape)} and dtype {value.dtype}; the plan declares shape "
            f"{tuple(buffer.shape)} and dtype {buffer.dtype}"
        )
    buffer.copy_(value)


def _modes(
    sourced: Mapping[str, Mapping[str, Any]], procs: Mapping[str, Mapping[str, Any]]
) -> dict[str, Mode]:
    """Every source name is a mode; ``home`` joins them when the plan declares a home target.
    A mode leaves a port whose sources do not name it on the port's ``initial`` source, the
    one source every port starts under.

    Raises:
        ValueError: the ports start under different sources (or there is none), or the plan
            declares a home target without the cortex sources home drives the hand through.
    """
    initials = {port: entry["initial"] for port, entry in sourced.items()}
    if len(set(initials.values())) != 1:
        raise ValueError(
            f"every Sourced port starts under one plan source; the plan's ports start under "
            f"{initials}"
        )
    modes = {}
    for name in sorted({source for entry in sourced.values() for source in entry["sources"]}):
        sources = {
            port: name if name in entry["sources"] else entry["initial"]
            for port, entry in sourced.items()
        }
        runs_policy = len(_operator_ports(sourced, sources)) < len(sources)
        modes[name] = Mode(name, sources, runs_policy, POSE)
    if any(PORT.HOME_TARGET in proc["inputs"] for proc in procs.values()):
        if SOURCE.CORTEX not in modes:
            raise ValueError(
                f"the plan declares {PORT.HOME_TARGET!r} but no {SOURCE.CORTEX!r} source for "
                f"the {HOME!r} mode to drive the hand through"
            )
        modes[HOME] = dataclasses.replace(modes[SOURCE.CORTEX], name=HOME, arm_action_mode=CSPACE)
    return modes


def _operator_ports(
    sourced: Mapping[str, Mapping[str, Any]], sources: Mapping[str, str]
) -> frozenset[str]:
    """The ports whose selected source is an operator topic, not the wired ref (a ref key
    names its node: ``node.attr``)."""
    return frozenset(
        port for port, source in sources.items() if "." not in sourced[port]["sources"][source]
    )


def decision_reads(graph: Graph, outputs: set[str], network_inputs: set[str]) -> set[str]:
    """The output ref keys a decision's tick resolves after its action.

    Every output, except a network input that reads a stand-in's substitute: the substitute
    samples a frame where the policy looks, and the action moves the look, so the sample and
    its readers would rerun on the frame the decision already used, for no action. The
    decision's resolve stands, as the network read it.
    """
    roots = [scope.substitute_key.rpartition(".")[0] for scope in graph.stand_ins()]
    sampled = wired_downstream(graph, roots)
    return outputs - {key for key in network_inputs if key.rpartition(".")[0] in sampled}


def _reads(nodes: Mapping[str, Any], keys: set[str]) -> list[tuple[Any, str]]:
    """Each output ref key as (node, attribute): a resolving read of the port."""
    return [(nodes[node], attr) for node, _, attr in (key.rpartition(".") for key in sorted(keys))]
