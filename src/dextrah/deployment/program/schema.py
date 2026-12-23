"""Load and validate a program deployment plan.

``deployment_plan.json`` is what ``export_deployment_plan`` wrote at training
start. A program host that loads its plan through this module serves it only
when it carries camera records and pairs, a tactile record when a robot process
inputs the TacMap port, a digest equal to the running task's declaration digest,
and a shape and dtype for every port of every process.
Anything else is refused at load, naming the missing field (or both digests)
and the one fix: re-export the plan from the recorded run. No field is ever
defaulted — a guessed shape or dtype would serve a stream the policy was never
trained on. The program robot host (``host.py``) loads its plan through it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import torch

from dextrah.deployment.sim_shm import TACTILE_MAP_DIM
from dextrah.program.contract import PORT, camera_stream
from dextrah.program.deploy import CommandedRecord, choices_digest
from dextrah.sensors.camera import CameraRecord, lens_from_record, require_lens_intrinsics
from dextrah.sensors.tactile import TACTILE_RECORD_VERSION, TactileRecord

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

    from dextrah.program.deploy import ComplementProcess, Process

REEXPORT = (
    "re-export the plan from the recorded run (a retrain, or the training "
    "entry's plan export); no default is substituted"
)

_PLAN_KEYS = ("plan_digest", "graph", "entry_order", "processes")
_PROCESS_KEYS = (
    "members",
    "inputs",
    "outputs",
    "entries",
    "frozen",
    "frozen_nominals",
    "privileged",
    "input_shapes",
    "input_dtypes",
    "output_shapes",
    "output_dtypes",
    "unbatched_ports",
)
# each per-port map and the port declaration it must cover exactly
_PORT_MAPS = (
    ("input_shapes", "inputs"),
    ("input_dtypes", "inputs"),
    ("output_shapes", "outputs"),
    ("output_dtypes", "outputs"),
)
# every per-process field the port checks read as a mapping
_PROCESS_MAPS = ("inputs", "outputs", *(field for field, _ in _PORT_MAPS))


class PlanSchemaError(ValueError):
    """A deployment plan this schema refuses to serve."""


def load_plan(path: str | PathLike[str]) -> dict[str, Any]:
    """Read and validate a plan file.

    Raises:
        PlanSchemaError: see ``validate_plan``.
    """
    with open(path) as f:
        plan = json.load(f)
    return validate_plan(plan, source=str(path))


def validate_plan(plan: dict[str, Any], *, source: str) -> dict[str, Any]:
    """Refuse a plan missing any field,
    any port's shape or dtype, or carrying a dtype torch does not name.

    Args:
        plan: the parsed plan.
        source: where it came from, for the messages.

    Returns:
        ``plan``, unchanged.

    Raises:
        PlanSchemaError: naming every missing field and port
            at once, each with the re-export requirement.
    """
    if not isinstance(plan, dict):
        raise PlanSchemaError(
            f"deployment plan {source} is a {type(plan).__name__}, not a mapping — {REEXPORT}"
        )
    problems = [f"no {k!r}" for k in _PLAN_KEYS if k not in plan]
    for key in ("camera_records", "camera_pairs"):
        if key not in plan:
            problems.append(f"no {key!r}: the plan predates camera records; export the run again")
    if "processes" in plan:
        if not isinstance(plan["processes"], dict):
            problems.append("'processes' is not a mapping")
        else:
            for name, proc in plan["processes"].items():
                if not isinstance(proc, dict):
                    problems.append(f"process {name!r} is a {type(proc).__name__}, not a mapping")
                    continue
                missing = [key for key in _PROCESS_KEYS if key not in proc]
                problems += [f"process {name!r} has no {key!r}" for key in missing]
                if missing:
                    continue
                malformed = [field for field in _PROCESS_MAPS if not isinstance(proc[field], dict)]
                problems += [
                    f"process {name!r} {field!r} is a {type(proc[field]).__name__}, not a mapping"
                    for field in malformed
                ]
                if type(proc["privileged"]) is not bool:
                    problems.append(f"process {name!r} 'privileged' must be a bool")
                if not malformed:
                    problems += _port_problems(name, proc)
                    problems += _commanded_problems(name, proc)
    if "camera_pairs" in plan and not isinstance(plan["camera_pairs"], list):
        problems.append("'camera_pairs' is not a list")
    if "camera_records" in plan:
        if not isinstance(plan["camera_records"], dict):
            problems.append("'camera_records' is not a mapping")
        else:
            for port, record in plan["camera_records"].items():
                if not isinstance(record, dict):
                    problems.append(f"camera_records {port!r} is not a mapping")
                    continue
                problems += [
                    f"camera_records {port!r} has no {key!r}"
                    for key in sorted(CameraRecord.__required_keys__ - record.keys())
                ]
    if "tactile_record" in plan:
        record = plan["tactile_record"]
        if not isinstance(record, dict):
            problems.append("'tactile_record' is not a mapping")
        else:
            # A missing (or null) version reads as None: such a record predates versioning.
            version = record["version"] if "version" in record else None
            if type(version) is not int or version != TACTILE_RECORD_VERSION:
                # No translation: an older port carried blurred maps, so its policy would blur twice.
                problem = (
                    f"tactile_record version {'missing' if version is None else repr(version)} is "
                    f"not {TACTILE_RECORD_VERSION}, the only version this build reads"
                )
                if version is None or (type(version) is int and version < TACTILE_RECORD_VERSION):
                    problem += "; the plan was exported by an older build: re-export it from the run's task"
                problems.append(problem)
            else:
                problems += [
                    f"tactile_record has no {key!r}"
                    for key in sorted(TactileRecord.__required_keys__ - record.keys())
                ]
    # Sensor checks index complete process and per-port maps only after shape validation.
    _raise_problems(source, problems)
    problems += _camera_problems(plan, plan["processes"])
    problems += _tactile_problems(plan, plan["processes"])
    _raise_problems(source, problems)
    return plan


def _raise_problems(source: str, problems: list[str]) -> None:
    if problems:
        raise PlanSchemaError(
            f"deployment plan {source} is incomplete — {REEXPORT}:\n  " + "\n  ".join(problems)
        )


def _commanded_problems(name: str, proc: dict[str, Any]) -> list[str]:
    if "commanded" not in proc:
        return []
    commanded = proc["commanded"]
    prefix = f"process {name!r} commanded"
    if not isinstance(commanded, dict) or not commanded:
        return [f"{prefix} must be a non-empty mapping"]
    problems = []
    statements: dict[str, int] = {}
    for port, record in commanded.items():
        label = f"{prefix} port {port!r}"
        if not isinstance(record, dict) or set(record) != {"choices", "digest", "stated_as"}:
            problems.append(f"{label} needs choices, digest and stated_as")
            continue
        choices, digest, stated_as = record["choices"], record["digest"], record["stated_as"]
        if not _distinct_names(choices) or any(not c.strip() for c in choices):
            problems.append(f"{label} choices must be distinct non-empty strings")
        elif type(digest) is not int or digest != choices_digest(choices):
            problems.append(f"{label} digest disagrees with choices")
        if not isinstance(stated_as, str) or not stated_as.strip():
            problems.append(f"{label} stated_as must be a non-empty string")
        elif stated_as in statements and statements[stated_as] != digest:
            problems.append(f"{label} conflicts with another statement of {stated_as!r}")
        else:
            statements[stated_as] = digest
        if port not in proc["inputs"]:
            problems.append(f"{label} is not an input")
        elif (
            proc["input_shapes"].get(port) != []
            or proc["input_dtypes"].get(port) != "torch.int64"
            or port in proc["unbatched_ports"]
            or port in proc["frozen"]
        ):
            problems.append(f"{label} must be a batched scalar torch.int64 stream")
    return problems


def commanded_inputs(plan: dict[str, Any]) -> dict[str, CommandedRecord]:
    """Robot commanded ports of a validated plan, with shared declarations checked."""
    commanded: dict[str, CommandedRecord] = {}
    for proc in plan["processes"].values():
        if proc["privileged"] or "commanded" not in proc:
            continue
        for port, record in proc["commanded"].items():
            if port in commanded and commanded[port] != record:
                raise PlanSchemaError(f"commanded port {port!r} has conflicting declarations")
            commanded[port] = record
    return commanded


def commanded_statements(plan: dict[str, Any]) -> dict[str, int]:
    """The plan's categorical identities, keyed as the policy expects them."""
    statements: dict[str, int] = {}
    for record in commanded_inputs(plan).values():
        key, value = record["stated_as"], record["digest"]
        if key in statements and statements[key] != value:
            raise PlanSchemaError(f"commanded statement {key!r} has conflicting digests")
        statements[key] = value
    return statements


def _camera_problems(plan: dict[str, Any], processes: dict[str, Any]) -> list[str]:
    """Check camera port coverage, sizes, dtypes and pair declarations."""
    records, pairs = plan["camera_records"], plan["camera_pairs"]
    ports: dict[str, list[str]] = {}
    for name, proc in processes.items():
        if proc["privileged"]:
            continue
        for port in proc["inputs"]:
            if camera_stream(port) is not None:
                ports.setdefault(port, []).append(name)
    problems = [
        f"camera_records has no record for port {p!r}"
        for p in sorted(ports.keys() - records.keys())
    ]
    problems += [
        f"camera_records names undeclared camera port {p!r}"
        for p in sorted(records.keys() - ports.keys())
    ]
    for port in ports.keys() & records.keys():
        record = records[port]
        try:
            require_lens_intrinsics(
                lens_from_record(record),
                record["intrinsic_matrix"],
                record["intrinsics_source_resolution"],
            )
        except ValueError as exc:
            problems.append(f"camera_records {port!r}: {exc}")
        if record["stream"] != camera_stream(port):
            problems.append(f"camera_records {port!r} stream disagrees with its port")
        for name in ports[port]:
            proc = processes[name]
            if proc["input_shapes"][port] != [record["height"], record["width"], 3]:
                problems.append(
                    f"camera_records {port!r} size disagrees with process {name!r} input shape"
                )
            if proc["input_dtypes"][port] != "torch.uint8":
                problems.append(f"camera port {port!r} must carry torch.uint8")
    paired = set()
    for pair in pairs:
        if not (
            isinstance(pair, list) and len(pair) == 2 and all(isinstance(p, str) for p in pair)
        ):
            problems.append(f"camera_pairs entry {pair!r} must name two ports")
            continue
        left, right = pair
        if left == right or left in paired or right in paired:
            problems.append(f"camera_pairs entry {pair!r} puts a stream in two pair slots")
        paired.update(pair)
        if any(p not in ports or p not in records for p in pair):
            problems.append(f"camera_pairs entry {pair!r} names an undeclared camera")
            continue
        if list(records).index(left) >= list(records).index(right):
            problems.append(f"camera_pairs entry {pair!r} must name the earlier camera first")
        a, b = records[left], records[right]
        if (a["height"], a["width"]) != (b["height"], b["width"]):
            problems.append(f"camera_pairs entry {pair!r} has unequal render sizes")
    return problems


def _tactile_problems(plan: dict[str, Any], processes: dict[str, Any]) -> list[str]:
    """Hold the TacMap port's recorded shape and dtype against the plan's tactile record.

    A plan whose robot processes never input the TacMap port needs no record (every
    non-tactile run stays deployable); one that does must carry it.
    """
    port = PORT.TACTILE_DEFORM_RAW
    readers = [
        name
        for name, proc in processes.items()
        if not proc["privileged"] and port in proc["inputs"]
    ]
    if "tactile_record" not in plan:
        return [f"no 'tactile_record': process {readers[0]!r} inputs {port!r}"] if readers else []
    record = plan["tactile_record"]
    if not readers:
        return [f"tactile_record names {record['port']!r}, which no robot process inputs"]
    if record["port"] != port:
        return [f"tactile_record port {record['port']!r} is not {port!r}"]
    fingers, driver, links, step = (
        record["finger_order"],
        record["driver_finger_order"],
        record["anchor_link_names"],
        record["resolution_step"],
    )
    problems = [
        f"tactile_record {key!r} must be a non-empty list of distinct names, got {names!r}"
        for key, names in (
            ("finger_order", fingers),
            ("driver_finger_order", driver),
            ("anchor_link_names", links),
        )
        if not _distinct_names(names)
    ]
    if not problems and len(fingers) != len(links):
        problems.append("tactile_record needs one anchor link per finger in finger_order")
    if not problems and set(driver) != set(fingers):
        problems.append(
            f"tactile_record driver_finger_order {driver!r} does not name the fingers of "
            f"finger_order {fingers!r}"
        )
    if type(record["blur"]) is not bool:
        problems.append("tactile_record 'blur' must be a bool")
    if type(step) is not int or step <= 0 or TACTILE_MAP_DIM % step != 0:
        problems.append(
            f"tactile_record resolution_step {step!r} is no integer stride of the "
            f"{TACTILE_MAP_DIM}-taxel grid"
        )
    elif _distinct_names(fingers):
        grid = TACTILE_MAP_DIM // step
        for name in readers:
            proc = processes[name]
            if proc["input_shapes"][port] != [len(fingers), grid, grid]:
                problems.append(
                    f"process {name!r} input shape {proc['input_shapes'][port]!r} for {port!r} is "
                    f"not the tactile_record's {[len(fingers), grid, grid]!r}"
                )
            if proc["input_dtypes"][port] != "torch.uint8":
                problems.append(f"tactile port {port!r} must carry torch.uint8")
    return problems


def _distinct_names(names: object) -> bool:
    """Whether ``names`` is a non-empty list of distinct strings."""
    return (
        isinstance(names, list)
        and bool(names)
        and all(isinstance(n, str) for n in names)
        and len(set(names)) == len(names)
    )


def verify_plan_digest(plan: dict[str, Any], running_digest: str) -> None:
    """Refuse a plan exported from another declaration than the running one.

    Args:
        plan: a validated plan.
        running_digest: ``plan_declaration_digest`` of the task about to
            serve it.

    Raises:
        PlanSchemaError: the two digests differ (a ``v1`` digest never
            equals a running ``v2`` one, so it is refused the same way).
    """
    recorded = plan["plan_digest"]
    if recorded != running_digest:
        raise PlanSchemaError(
            f"deployment plan digest {recorded!r} is not the running "
            f"declaration's {running_digest!r}: the run was trained against "
            f"another plan declaration than the code about to serve it — "
            f"{REEXPORT}"
        )


def verify_commanded_inputs(
    plan: dict[str, Any], declarations: Sequence[Process | ComplementProcess]
) -> None:
    """Refuse missing or altered choices, including a copied declaration digest."""
    expected = {proc.name: proc.commanded for proc in declarations if proc.commanded}
    recorded = {
        name: proc["commanded"] for name, proc in plan["processes"].items() if "commanded" in proc
    }
    if recorded != expected:
        raise PlanSchemaError(
            f"deployment plan commanded inputs differ from the running declaration — {REEXPORT}"
        )


def port_dtype(name: str) -> torch.dtype:
    """The ``torch.dtype`` a plan names, as ``str(dtype)`` printed it.

    Raises:
        PlanSchemaError: ``name`` is not exactly a dtype's printed form.
    """
    dtype = getattr(torch, name.removeprefix("torch."), None) if isinstance(name, str) else None
    if not isinstance(dtype, torch.dtype) or str(dtype) != name:
        raise PlanSchemaError(
            f"{name!r} is not a torch dtype as the plan export prints one "
            f"(e.g. 'torch.float32') — {REEXPORT}"
        )
    return dtype


def _port_problems(name: str, proc: dict[str, Any]) -> list[str]:
    """Check complete port maps for exact coverage and valid shapes/dtypes."""
    problems = []
    for field, declared in _PORT_MAPS:
        entries, ports = proc[field], proc[declared]
        problems += [
            f"process {name!r} {field!r} has no entry for port {p!r}"
            for p in ports
            if p not in entries
        ]
        problems += [
            f"process {name!r} {field!r} names port {p!r}, which its {declared!r} do not declare"
            for p in entries
            if p not in ports
        ]
        for p, v in entries.items():
            if field.endswith("_dtypes"):
                try:
                    port_dtype(v)
                except PlanSchemaError:
                    problems.append(
                        f"process {name!r} {field!r} port {p!r}: {v!r} is not a torch dtype"
                    )
            # type, not isinstance: a JSON true is a Python int and would size its dim to 1
            elif not (isinstance(v, list) and all(type(d) is int and d >= 0 for d in v)):
                problems.append(f"process {name!r} {field!r} port {p!r}: {v!r} is not a shape")
    unbatched = proc["unbatched_ports"]
    if not (isinstance(unbatched, list) and all(isinstance(p, str) for p in unbatched)):
        return [*problems, f"process {name!r} 'unbatched_ports' is not a list of ports"]
    declared = {**proc["inputs"], **proc["outputs"]}
    shapes = {**proc["input_shapes"], **proc["output_shapes"]}
    for p in unbatched:
        if p not in declared:
            problems.append(
                f"process {name!r} 'unbatched_ports' names port {p!r}, which it does not declare"
            )
        elif p in shapes and shapes[p] != []:
            problems.append(
                f"process {name!r} unbatched port {p!r} has per-env shape {shapes[p]!r}, not []"
            )
    return problems
