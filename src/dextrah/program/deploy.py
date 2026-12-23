"""The EXPLICIT deployment plan.

Each deployed subgraph process is declared with its NAME and its full
tensor INPUTS and OUTPUTS — handle refs captured inside the build block
(same currency as wiring, so typos are build errors and refactors follow
the graph). The string keys are the PORT NAMES the deployed artifact
exposes (SHM/ZMQ topics).

MEMBERSHIP IS DERIVED: a process's subgraph is the backward closure from
its declared outputs, terminating exactly at its declared inputs.
Validation makes underdeclaration LOUD — a closure that reaches a
privileged node or an undeclared external rejects the plan with the
offending path, so the silent-absorption failure mode becomes an error
message naming the tensor you forgot to list.

The plan now rides the Program natively (``g.program(deployment=...)``)
and name-form keys come from ``Graph.ref_key``. Region validation still
uses the engine's public introspection surface (``ref_key``/``reads``/
``readers_of``/``nodes``); regions are NAME-keyed sets.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from dex_tensors.engine import DeployBuild, ExternalInput, InertNode, Ref

from dextrah.sensors.camera import CameraRecord
from dextrah.sensors.tactile import TactileRecord

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Any

    from dex_tensors.engine import Graph, Program


class _NoDeploy:
    """The explicit "this task does not deploy" marker.

    A task class must either declare a deployment plan or set
    ``deployment_plan = NO_DEPLOY`` — silence (``None``) raises at training
    start (``declared_plan``). Teachers and pre/post-training stages
    legitimately may not deploy, but researchers do sometimes deploy
    teachers in sim, so the choice must be deliberate, not a default.

    Falsy on purpose: every "does this task carry a plan?" consumer
    (``LiftTask.program``, ``CheckpointMetadata.from_program``) already
    gates on truthiness, and NO_DEPLOY means exactly "no plan".
    """

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "NO_DEPLOY"


NO_DEPLOY = _NoDeploy()


def declared_plan(program: Program, task: str) -> list[Process | ComplementProcess] | None:
    """The task's deployment-plan declaration, enforced explicit.

    Args:
        program: the built Program (carries ``deployment_plan``).
        task: task id, for the error message.

    Returns:
        The declared plan processes, or None when the task is explicitly
        marked ``NO_DEPLOY``.

    Raises:
        ValueError: the task declared nothing — a silently plan-less task
            trains an undeployable checkpoint without anyone deciding that.
    """
    plan = program.deployment_plan
    if plan is NO_DEPLOY:
        return None
    if plan is None:
        raise ValueError(
            f"task {task!r} declares no deployment plan: declare one on the "
            f"task class or mark it explicitly with deployment_plan = "
            f"NO_DEPLOY (dextrah.program.deploy)"
        )
    return plan


class Sourced:
    """A multi-source input port: NAMED sources over one destination.

    ``sources`` maps a source name to either a wiring ref (a producer
    inside the graph — subscribed as a cut when that producer lands
    outside the hosting process, plain internal wiring when inside) or a
    STRING (an external topic name — the operator/cortex port, subscribed
    identically in every deployed shape). The source names are the
    selection vocabulary runtime modes bind to (the robot host's ``Mode.sources``), so the
    operator's interface is invariant to how the robotic system is
    partitioned.

    ``initial`` names the bring-up source (the fabric starts under
    cortex: verify there, then hand to the policy via the orchestrator).

    ``default`` (a plain serializable value) seeds the destination at
    reset, BEFORE any source has published — the process comes up ALONE
    (e.g. the fabric drives to the ready configuration on startup with no
    external publisher). Ports with a default never block the
    completeness gate.
    """

    def __init__(self, sources: dict[str, Ref | str], *, initial: str, default: Any = None) -> None:
        if initial not in sources:
            raise ValueError(f"initial {initial!r} not in sources {sorted(sources)}")
        wired = [n for n, s in sources.items() if not isinstance(s, str)]
        if len(wired) != 1:
            raise ValueError(
                f"exactly one wired source required (the destination); got {wired or 'none'}"
            )
        self.sources = dict(sources)
        self.initial = initial
        self.default = default

    @property
    def wired(self) -> Ref:
        """The single in-graph source ref — the port's destination."""
        return next(s for s in self.sources.values() if not isinstance(s, str))


def _port_refs(value: Ref | Sourced) -> list[Ref]:
    """The wiring refs a port value contributes to closure/cuts."""
    return [value.wired] if isinstance(value, Sourced) else [value]


class Frozen:
    """A frozen input port: a per-checkpoint constant, not a runtime stream.

    ``ref`` is the wiring ref (same currency as any input). ``nominal``
    (plain serializable value, single-env shaped — same contract as
    ``Sourced.default``) declares the deploy value IN THE PLAN: exported
    with the plan JSON, pinned by the launcher, and merely recorded (never
    pinned) by the sidecar. Use it for randomized world facts (table pose,
    env origins) where "the trained-against value" is a per-episode draw —
    the deploy value is a machine fact of the cell, versioned with the
    code (deploy config may override it for cell calibration). Without
    ``nominal`` the port keeps snapshot semantics: the sidecar captures
    the trained-against value at save time and the launcher pins that
    (right for ADR curriculum scalars and tiled per-run constants).

    ``training_range`` optionally records inclusive bounds for a nominal,
    taken from the producer's training config rather than sampled values.
    The speed guard checks plan nominals against these declared ranges;
    checkpoint-snapshot speeds and privileged processes are exempt. This
    catches exporter mistakes, not edits to both the nominal and its bounds.
    """

    def __init__(
        self, ref: Ref, *, nominal: Any = None, training_range: tuple[float, float] | None = None
    ) -> None:
        if training_range is not None:
            if nominal is None:
                raise ValueError("Frozen.training_range requires a nominal")
            if any(isinstance(v, bool) for v in training_range):
                raise ValueError("Frozen.training_range bounds must not be bool")
            training_range = tuple(float(v) for v in training_range)
            if (
                len(training_range) != 2
                or not all(math.isfinite(v) for v in training_range)
                or training_range[0] > training_range[1]
            ):
                raise ValueError("Frozen.training_range must be finite ordered (lo, hi) bounds")
        self.ref = ref
        self.nominal = nominal
        self.training_range = training_range


class CommandedRecord(TypedDict):
    choices: list[str]
    digest: int
    stated_as: str


def choices_digest(choices: Sequence[str]) -> int:
    """Identify an ordered set of choices in a signed int64, as dex-rl does."""
    digest = hashlib.sha256(json.dumps(tuple(choices)).encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


@dataclass(frozen=True)
class Commanded:
    """A scalar int64 input selected from ordered choices by the operator.

    Training keeps the ordinary ``ref`` wire. Deployment records the choices
    and their identity under the policy's environment-stated ``stated_as`` key.
    """

    ref: Ref
    choices: Sequence[str] = field(kw_only=True)
    stated_as: str = field(kw_only=True)

    def __post_init__(self) -> None:
        if (
            isinstance(self.choices, str)
            or not self.choices
            or any(not isinstance(c, str) or not c.strip() for c in self.choices)
            or len(set(self.choices)) != len(self.choices)
        ):
            raise ValueError("Commanded.choices must be distinct non-empty strings")
        if not isinstance(self.stated_as, str) or not self.stated_as.strip():
            raise ValueError("Commanded.stated_as must be a non-empty string")
        object.__setattr__(self, "choices", tuple(self.choices))

    def record(self) -> CommandedRecord:
        """Return the serializable declaration carried by the plan."""
        return {
            "choices": list(self.choices),
            "digest": choices_digest(self.choices),
            "stated_as": self.stated_as,
        }


class Process:
    """One deployed subgraph: a name and its exact tensor interface.

    ``privileged=True`` marks the SIM process — the training env split at
    the declared device boundary. Its region MAY absorb requires_env
    nodes (it deploys WITH a real Isaac env), and its declared inputs may
    be consumed by entry code rather than node wiring (the joint targets
    feed ``articulation.set_joint_targets(...)`` — an argument read the
    wiring closure cannot see), so the unread-input check is skipped.
    Robot processes keep both checks strict.

    ``extra_members`` names nodes the backward closure cannot reach —
    side-effect-only scene nodes (ground plane, lighting) that a sim
    process needs built even though nothing consumes their outputs
    (names, not refs — side-effect nodes have no output refs).

    ``observed`` names streamed input ports the policy network reads
    directly, as an observation channel, with no member node reading
    them; like frozen ports they are exempt from the unread-input check,
    and the plan export refuses one no 'policy' channel reads."""

    def __init__(
        self,
        name: str,
        *,
        inputs: dict[str, Ref | Sourced | Frozen | Commanded],
        outputs: dict[str, Ref],
        privileged: bool = False,
        extra_members: Sequence[str] = (),
        observed: Sequence[str] = (),
        camera_records: dict[str, CameraRecord] | None = None,
        camera_pairs: Sequence[tuple[str, str]] = (),
        tactile_record: TactileRecord | None = None,
    ) -> None:
        self.name = name
        self.inputs: dict[str, Ref | Sourced] = {}
        self.outputs = dict(outputs)  # port name -> handle ref
        self.privileged = privileged
        self.camera_records = {} if camera_records is None else dict(camera_records)
        self.camera_pairs = tuple(camera_pairs)
        self.tactile_record = tactile_record
        self.extra_members = tuple(extra_members)
        # frozen: input ports whose values are PER-CHECKPOINT CONSTANTS
        # (ADR-derived params, calibration, nominal pose) rather than
        # runtime streams. Declared, not inferred: the checkpoint-
        # metadata sidecar snapshots them at save time and the deploy
        # launcher pins them (no publisher needed on the real robot);
        # they never gate liveness. Frozen(...) inputs may also carry a
        # plan-versioned nominal.
        self.frozen_nominals = {}  # port -> declared nominal (plain value)
        self.frozen_ranges: dict[str, tuple[float, float]] = {}
        self.commanded: dict[str, CommandedRecord] = {}
        frozen: list[str] = []
        for port, value in inputs.items():
            if isinstance(value, Frozen):
                self.inputs[port] = value.ref
                frozen.append(port)
                if value.nominal is not None:
                    self.frozen_nominals[port] = value.nominal
                if value.training_range is not None:
                    self.frozen_ranges[port] = value.training_range
            elif isinstance(value, Commanded):
                self.inputs[port] = value.ref
                self.commanded[port] = value.record()
            else:
                self.inputs[port] = value
        self.frozen = tuple(sorted(set(frozen)))
        unknown = set(observed) - set(self.inputs)
        if unknown:
            raise ValueError(f"observed ports not in inputs: {sorted(unknown)}")
        if set(observed) & set(self.frozen):
            raise ValueError(
                f"observed ports are streams, not frozen: {sorted(set(observed) & set(self.frozen))}"
            )
        self.observed = tuple(sorted(set(observed)))


class ComplementProcess:
    """The SIM process, defined as EVERYTHING ELSE.

    The robot processes declare their exact boundaries; the sim is the
    complement — every node not claimed by a robot region (ground plane,
    lighting, the wrench, reward/termination chains, teacher packers, all
    of it) with nothing to remember to list. Its ports are derived from
    the same declarations, keyed by ref key (= the topic identity):

    - outputs = every robot-process INPUT whose producer is a node
      outside all robot regions (externals are driver ports, skipped);
    - inputs  = every robot-process OUTPUT (subscribed wholesale — an
      unconsumed pin is never read and costs nothing; this also covers
      entry-consumed cuts like the joint targets, which wiring can't see).

    ``extra_outputs`` adds driver-facing ports the robot side never
    declares (terminated/truncated for the env loop's reset machinery —
    published only if someone subscribes). Always privileged; validation
    skips the robot-side strictness checks. inputs/outputs are filled in
    by validate_deployment.
    """

    privileged = True
    extra_members = ()

    def __init__(self, name: str, *, extra_outputs: dict[str, Ref] | None = None) -> None:
        self.name = name
        self.inputs = {}
        self.outputs = dict(extra_outputs or {})
        # Same interface as Process; the sim complement freezes and observes nothing.
        self.frozen = ()
        self.observed = ()
        self.frozen_nominals = {}
        self.frozen_ranges: dict[str, tuple[float, float]] = {}
        self.commanded: dict[str, CommandedRecord] = {}
        self.camera_records: dict[str, CameraRecord] = {}
        self.camera_pairs: tuple[tuple[str, str], ...] = ()
        self.tactile_record: TactileRecord | None = None


def _node_class(node: Any) -> type:
    # A training build's only inert nodes are stand-in shells; a deploy build constructs the
    # cfg's class, whose kind the plan checks.
    return node.cfg.class_type if isinstance(node, InertNode) else type(node)


def wired_downstream(g: Graph, roots: Iterable[str]) -> set[str]:
    """The nodes named in ``roots`` and every node wired downstream of them (``Graph.reads``)."""
    readers: dict[str, set[str]] = {}
    for name in g.nodes:
        for k in g.reads(name):
            if "." in k:
                readers.setdefault(k.rpartition(".")[0], set()).add(name)
    closure: set[str] = set()
    frontier = list(roots)
    while frontier:
        name = frontier.pop()
        if name not in closure:
            closure.add(name)
            frontier.extend(readers.get(name, ()))
    return closure


def training_only(g: Graph) -> set[str]:
    """The nodes no deployed process runs: each stand-in's served node and every node wired
    downstream of it (``engine.stand_in``). The substitute's readers wire to the substitute,
    so they are not among them."""
    return wired_downstream(g, [scope.served.rpartition(".")[0] for scope in g.stand_ins()])


def validate_deployment(
    g: Graph, processes: Sequence[Process | ComplementProcess], verbose: bool = False
) -> dict[str, set[str]]:
    """Reconcile the explicit plan against the true graph. Derives each
    process's member nodes (backward closure from outputs, cut exactly at
    declared inputs), rejects underdeclaration, privileged absorption,
    a training-only node in any process, unread inputs and region overlap;
    returns {process name: node states}.
    """
    key = g.ref_key  # name-form: 'node.attr' for refs, bare name = external

    complements = [p for p in processes if isinstance(p, ComplementProcess)]
    if len(complements) > 1:
        raise RuntimeError("deployment plan invalid:\n  at most one ComplementProcess")
    explicit = [p for p in processes if not isinstance(p, ComplementProcess)]

    all_nodes = g.nodes  # {name: node}
    training = training_only(g)
    regions, problems = {}, []
    for proc in explicit:
        cuts = {key(r) for v in proc.inputs.values() for r in _port_refs(v)}
        used_cuts = set()
        region = set()  # node NAMES
        frontier = [g.owner_of(r) for r in proc.outputs.values()]
        # extra members join the CLOSURE, not just the region — their own
        # dependencies (the wrench's fk read) must be pulled in too
        frontier.extend(proc.extra_members)
        while frontier:
            name = frontier.pop()
            if name in region:
                continue
            region.add(name)
            if name in training:
                problems.append(
                    f"[{proc.name}] closure reaches '{name}', which runs only in training "
                    f"(a stand-in's served node or its reader) — read the stand-in's substitute"
                )
                continue
            if getattr(_node_class(all_nodes[name]), "requires_env", False) and not proc.privileged:
                problems.append(
                    f"[{proc.name}] closure absorbed privileged node '{name}' — declare an input to cut upstream of it"
                )
                continue
            # g.reads(): wiring bindings (lists flattened, Feedback edges
            # resolved) + refresh_on sources — refresh edges are real
            # dependencies (the camera refreshes on sim_tick)
            for k in g.reads(name):
                if k in cuts:
                    used_cuts.add(k)
                elif "." not in k:  # bare name = external input
                    problems.append(
                        f"[{proc.name}] {name} reads undeclared external '{k}' — add it to inputs"
                    )
                else:
                    frontier.append(k.rpartition(".")[0])
        if not proc.privileged:
            for port, value in proc.inputs.items():
                if port in proc.frozen or port in proc.observed:
                    # frozen and observed ports may feed the policy NETWORK
                    # directly (the trained goal, the fabric readback) —
                    # entry-code reads the wiring closure cannot see.
                    # export_deployment_plan checks an observed port against
                    # the policy observation's channels.
                    continue
                if all(key(r) not in used_cuts for r in _port_refs(value)):
                    problems.append(
                        f"[{proc.name}] declared input '{port}' is never read by the derived subgraph"
                    )
        regions[proc.name] = region

    if complements:
        comp = complements[0]
        claimed = set().union(*regions.values()) if regions else set()
        region = set(all_nodes) - claimed - training
        for proc in explicit:
            for port, value in proc.inputs.items():
                for ref in _port_refs(value):
                    if isinstance(ref, ExternalInput):
                        continue  # driver port, not a sim product
                    owner = g.owner_of(ref)
                    if owner in training:
                        problems.append(
                            f"[{proc.name}] input '{port}' reads '{key(ref)}', which runs only "
                            f"in training — read the stand-in's substitute"
                        )
                    elif owner not in claimed:
                        comp.outputs.setdefault(g.ref_key(ref), ref)
            for port, ref in proc.outputs.items():
                comp.inputs.setdefault(g.ref_key(ref), ref)
            for port in proc.commanded:
                (ref,) = _port_refs(proc.inputs[port])
                # the sim produces the ref when its node is in the complement's region; an
                # extra output is keyed by its caller's port name, so the key alone does not
                # say the sim streams this ref
                produced = not isinstance(ref, ExternalInput) and g.owner_of(ref) in region
                streamed = comp.outputs.get(key(ref))
                if not produced or streamed is None or key(streamed) != key(ref):
                    problems.append(
                        f"[{proc.name}] commanded port '{port}' reads '{key(ref)}', which the "
                        f"sim does not produce — the sim plant streams a commanded port and "
                        f"the real plant's operator takes its place"
                    )
        for port, ref in comp.outputs.items():
            if not isinstance(ref, ExternalInput) and g.owner_of(ref) in training:
                problems.append(
                    f"[{comp.name}] output '{port}' reads '{key(ref)}', which runs only in "
                    f"training — read the stand-in's substitute"
                )
        # the complement's cuts by the SAME rule a deploy build of it
        # applies (cut_reads): every robot-region product its members read
        # must be a declared output of the producing process, or no stream
        # and no seed can ever carry it. Loud here, at export, where the
        # plan is still fixable — not at the plant, after the run trained.
        exported = {key(r) for proc in explicit for r in proc.outputs.values()}
        owner_proc = {n: p.name for p in explicit for n in regions[p.name]}
        for cut in sorted(cut_reads(g, region)):
            if cut not in exported:
                problems.append(
                    f"[{comp.name}] members read '{cut}', produced by "
                    f"process '{owner_proc[cut.rpartition('.')[0]]}' but "
                    f"not declared among its outputs — declare it"
                )
        regions[comp.name] = region

    names = list(regions)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = regions[a] & regions[b]
            if shared:
                problems.append(f"regions '{a}'/'{b}' overlap: {shared}")

    if problems:
        raise RuntimeError("deployment plan invalid:\n  " + "\n  ".join(problems))

    if verbose:
        _print_plan(g, processes, regions)
    return regions


def export_deployment_plan(
    g: Graph,
    program: Program,
    processes: Sequence[Process | ComplementProcess],
    regions: dict[str, set[str]],
) -> dict[str, Any]:
    """The name-form deployment artifact.

    Everything ref-shaped is serialized by NAME (node names are the export
    currency — assignment-derived, stable),
    so the artifact is a plain picklable dict, independent of live graph
    objects. The deploy box re-executes the SAME task builder with
    ``engine.build(deploy=DeployBuild(process, members))`` and bridges
    names back to refs with ``graph.ref(key)`` for pin targets.

    Per process:
    - ``members``: the validated region, by node name — drives InertNode
      substitution in the deploy build.
    - ``inputs``/``outputs``: port name -> ``"node.attr"`` ref key (or a
      bare external name). Inputs are the pin cuts; outputs are what the
      runtime resolves after the entries (and publishes).
    - ``entries``: the Program entries whose slice is non-empty — an entry
      belongs to a process's tick iff it steps a member progressive node
      (``graph.entry_steps()``, recorded by the training dry cycle). The
      deploy tick = run these, in this order, then resolve the outputs;
      pure-read entries are equivalently replaced by the output resolution
      (memoization), which is what lets a distill task's mixed
      get_observations stay out of the deployed tick.
    - ``input_shapes``/``input_dtypes`` and ``output_shapes``/
      ``output_dtypes``: per port, the training buffer's per-env shape (the
      batch dim stripped) and its dtype as ``torch.dtype`` prints it. Deploy
      serves batch 1, so a port's stream must arrive as ``(1, *shape)``;
      recorded so the runtime and bridges size and enforce the TRAINED
      contract instead of trusting CLI flags (the real-robot native-res-frames
      bug: shape-agnostic adaptive pooling ran the policy blind, no error).
      A port produced in a stand-in scope (``engine.stand_in``) has no
      training buffer; its contract is its camera record's ``(height,
      width, 3)`` uint8 frame.
    - ``unbatched_ports``: the ports whose buffer is 0-d (a scalar shared by
      every env), recorded with shape ``[]`` and served as ``()``.

    Top level, ``plan_digest`` (``plan_declaration_digest``, the stamp each checkpoint
    sidecar carries) lets a loader refuse a plan of another declaration.
    The digest covers port names, frozen ref keys and commanded identities, not
    shapes or dtypes.

    ``camera_records`` hold the training-time calibration and ``camera_pairs``
    the rig's declared capture groups; ``tactile_record`` the TacMap stream's
    sensor facts, present iff a process declares one. Per-checkpoint frozen
    values (ADR snapshots) stay in the checkpoint-metadata sidecar.

    Requires ``program.setup()`` to have run (entry_steps attribution).

    Raises:
        RuntimeError: a declared frozen port is unresolvable, an observed port
            feeds no 'policy' observation channel, or any port has
            no buffer to read its shape and dtype from. Export time IS
            training start (the dex-rl host exports before the first step),
            so this is the fail-fast: a
            port that only surfaced at save time would be omitted from every
            sidecar and burn the full run, and a port without a recorded
            shape could not be sized at deploy.
    """
    from dextrah.deployment.checkpoint_metadata import plan_declaration_digest

    key = g.ref_key
    for proc in processes:
        for port in sorted(getattr(proc, "frozen", ()) or ()):
            ref = key(proc.inputs[port])
            try:
                g.buffer(ref)
            except Exception as e:
                raise RuntimeError(
                    f"frozen port {port!r} (ref {ref!r}) of process "
                    f"{proc.name!r} is unresolvable at plan export "
                    f"({type(e).__name__}: {e}) — every checkpoint of "
                    f"this run would ship a sidecar missing it"
                ) from e
    observed = [(proc, port) for proc in processes for port in proc.observed]
    if observed:
        # No member node reads an observed port, so the closure cannot tell a
        # dead one: the policy observation must read it as a channel.
        policy_obs = program.observation_refs()["policy"]
        if not isinstance(policy_obs, dict):
            raise RuntimeError(
                f"observed ports {[port for _, port in observed]} need a "
                f"channel dict 'policy' observation; it is a packed ref"
            )
        channels = {key(ref) for ref in policy_obs.values()}
        for proc, port in observed:
            if key(proc.inputs[port]) not in channels:
                raise RuntimeError(
                    f"observed port {port!r} (ref {key(proc.inputs[port])!r}) of "
                    f"process {proc.name!r} is read by no 'policy' observation "
                    f"channel"
                )

    def port(value):
        # Sourced ports serialize their full source map so the deploy
        # launcher can derive the runtime modes without the live objects.
        if isinstance(value, Sourced):
            return {
                "sources": {
                    n: (s if isinstance(s, str) else key(s)) for n, s in value.sources.items()
                },
                "initial": value.initial,
                "default": value.default,
            }
        return key(value)

    stand_in_members = {name for scope in g.stand_ins() for name in scope.members}
    substitutes = {scope.substitute_key for scope in g.stand_ins()}
    recorded = {
        key(_port_refs(proc.inputs[port])[0]): record
        for proc in processes
        for port, record in proc.camera_records.items()
    }

    def port_spec(process: str, port: str, ref: str) -> _PortSpec:
        # A stand-in member is never constructed in training, so it has no buffer: its port
        # is a camera's frame, recorded by the camera record of the port that reads it. The
        # substitute is the exception: its buffer in training is the served output's.
        if ref.rpartition(".")[0] not in stand_in_members or ref in substitutes:
            return _port_buffer_spec(g, process, port, ref)
        if ref not in recorded:
            raise RuntimeError(
                f"port {port!r} (ref {ref!r}) of process {process!r} is a stand-in "
                f"member's output, which training never computes; declare its camera "
                f"record on the process that reads it"
            )
        record = recorded[ref]
        return _PortSpec([record["height"], record["width"], 3], "torch.uint8", True)

    entry_steps = g.entry_steps()
    if not entry_steps:
        raise RuntimeError(
            "export_deployment_plan: no entry-step attribution recorded — "
            "run program.setup() (the dry cycle) before exporting"
        )
    plan = {
        "plan_digest": plan_declaration_digest(g, processes),
        "graph": g.name,
        "entry_order": list(program.entry_names),
        "processes": {},
        "camera_records": {},
        "camera_pairs": [],
    }
    for proc in processes:
        for port_name, record in proc.camera_records.items():
            if port_name in plan["camera_records"] and plan["camera_records"][port_name] != record:
                raise ValueError(f"camera port {port_name!r} has conflicting calibration records")
            plan["camera_records"][port_name] = record
        for pair in proc.camera_pairs:
            if list(pair) not in plan["camera_pairs"]:
                plan["camera_pairs"].append(list(pair))
        if proc.tactile_record is not None:
            if "tactile_record" in plan and plan["tactile_record"] != proc.tactile_record:
                raise ValueError("processes declare conflicting tactile records")
            plan["tactile_record"] = proc.tactile_record
        members = sorted(regions[proc.name])
        member_set = set(members)
        entries = [e for e in program.entry_names if entry_steps.get(e, set()) & member_set]
        inputs = {p: port_spec(proc.name, p, key(_port_refs(r)[0])) for p, r in proc.inputs.items()}
        outputs = {p: port_spec(proc.name, p, key(r)) for p, r in proc.outputs.items()}
        plan["processes"][proc.name] = {
            "members": members,
            "inputs": {p: port(r) for p, r in proc.inputs.items()},
            "outputs": {p: key(r) for p, r in proc.outputs.items()},
            "entries": entries,
            "frozen": sorted(proc.frozen),
            "frozen_nominals": dict(proc.frozen_nominals),
            "privileged": proc.privileged,
            "input_shapes": {p: spec.shape for p, spec in inputs.items()},
            "input_dtypes": {p: spec.dtype for p, spec in inputs.items()},
            "output_shapes": {p: spec.shape for p, spec in outputs.items()},
            "output_dtypes": {p: spec.dtype for p, spec in outputs.items()},
            "unbatched_ports": sorted(
                p for p, spec in (*inputs.items(), *outputs.items()) if not spec.batched
            ),
        }
        if proc.commanded:
            plan["processes"][proc.name]["commanded"] = proc.commanded
        if proc.frozen_ranges:
            plan["processes"][proc.name]["frozen_ranges"] = {
                port: list(bounds) for port, bounds in proc.frozen_ranges.items()
            }
    # Reuse the reader's validator so export cannot emit a plan deployment refuses.
    from dextrah.deployment.program.schema import validate_plan

    return validate_plan(plan, source=f"export of {g.name}")


class _PortSpec(NamedTuple):
    """A plan port's recorded contract: per-env shape, dtype as ``torch.dtype`` prints it,
    and whether it is batched (a 0-d buffer is a scalar shared by every env)."""

    shape: list[int]
    dtype: str
    batched: bool


def _port_buffer_spec(g: Graph, process: str, port: str, ref: str) -> _PortSpec:
    """The training buffer behind a plan port: its shape and dtype are the
    port's recorded contract, so an unreadable one fails the export."""
    try:
        buffer = g.buffer(ref)
    except Exception as e:
        raise RuntimeError(
            f"port {port!r} (ref {ref!r}) of process {process!r} has no "
            f"buffer at plan export ({type(e).__name__}: {e}) — the plan "
            f"records every port's shape and dtype; declare its producer's "
            f"OutTensor shape and dtype"
        ) from e
    return _PortSpec(list(buffer.shape[1:]), str(buffer.dtype), buffer.dim() != 0)


def cut_reads(g: Graph, members: Iterable[str]) -> set[str]:
    """The ref keys the ``members`` read from nodes outside the set: the
    process's pin cuts, derived from the wiring (``Graph.reads``) exactly
    as validate_deployment derives regions. Bare external names are left
    out — an external is a driver port, not another process's product."""
    member_set = set(members)
    cuts: set[str] = set()
    for name in member_set:
        for key in g.reads(name):
            if "." in key and key.rpartition(".")[0] not in member_set:
                cuts.add(key)
    return cuts


def deploy_build_for(plan: dict[str, Any], process: str) -> DeployBuild:
    """The ``engine.build(deploy=...)`` spec for one exported process."""
    return DeployBuild(process, plan["processes"][process]["members"])


def _print_plan(
    g: Graph, processes: Sequence[Process | ComplementProcess], regions: dict[str, set[str]]
) -> None:
    owner = {n: p for p, reg in regions.items() for n in reg}
    for proc in processes:
        print(
            f"[{proc.name}] {len(regions[proc.name])} nodes: "
            + ", ".join(sorted(regions[proc.name]))
        )
        for port, ref in proc.inputs.items():
            if isinstance(ref, ExternalInput):
                src = f"external '{ref.name}'"
            else:
                pname = g.owner_of(ref)
                src = (
                    f"process '{owner[pname]}'"
                    if pname in owner
                    else f"sim/device ({g.ref_key(ref)})"
                )
            print(f"    in  {port:<28} <- {src}")
        for port, ref in proc.outputs.items():
            pname = g.owner_of(ref)
            consumers = {
                owner.get(n) for n in g.readers_of(pname) if owner.get(n) != owner.get(pname)
            }
            consumers.discard(None)
            dest = (
                ", ".join(f"process '{c}'" for c in sorted(consumers))
                if consumers
                else "published (driver/sim write)"
            )
            print(f"    out {port:<28} -> {dest}")
