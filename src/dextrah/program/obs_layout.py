"""Observation layouts: the named channels one network input is made of, per role.

An ``ObsLayout`` lists a role's channels in order (the order IS the network's input
layout; concatenating the state channels in this order gives the packed tensor, see
``offsets``). A ``RoleObs`` is the per-role table a task declares (``policy``,
``critic``, ``teacher`` …) and the build-time guard over its ``get_observations``:
``RoleObs.check(program.observation_refs())`` fails when the hook emits a role the
table lacks or lacks one it declares, orders a role's channels differently, or binds
one channel name to two different tensors. A role the hook emits as one tensor is the
single channel dex-rl names after the role: its producer must be an ``ObsSource`` that
declares the channels of that output (a packer's parts, a code node's one channel), equal
to the layout's in order. Either way the layout names every column the network reads.

Three kinds today: ``state`` (a flat ``(num_envs, width)`` vector), ``vision`` (an
image whose shape is the camera's, so it declares no width) and ``tactile`` (a per-finger
TacMap channel whose shape is the sensor's and the finger count's, so it declares no
width either). A depth image is a ``vision`` channel (the KA depth student's
``depth_left``).

A task's tables live beside its cfg. Fixed widths are literal; the Kuka-Allegro
last-action width is supplied by its action layout at build.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, TypedDict

from dex_tensors.engine import InertNode, TensorRef

if TYPE_CHECKING:
    from torch import Tensor

Kind = Literal["state", "vision", "tactile"]
KINDS: tuple[str, ...] = ("state", "vision", "tactile")
JsonValue = bool | int | str | list["JsonValue"] | dict[str, "JsonValue"]


class PartContract(TypedDict):
    name: str
    kind: Kind
    width: int | None
    basis: dict[str, JsonValue]


class TensorContract(TypedDict):
    key: str
    shape: list[int]
    dtype: str
    parts: list[PartContract]


class RoleContract(TypedDict):
    emission: Literal["named", "packed"]
    tensors: list[TensorContract]


ObservationRecord = dict[str, RoleContract]


class ObservationCatalog(TypedDict):
    version: int
    records: dict[str, ObservationRecord]


# A table states the last-action width by this marker because Kuka-Allegro selects it at
# build (23 cspace, 11 pose_pca); ``offsets(action_dim=...)`` resolves it, and
# ``ObsPart`` refuses any other string.
ACTION_DIM: Literal["action_dim"] = "action_dim"
Width = int | Literal["action_dim"] | None

# The tables omit noisy velocity and fabric velocity/acceleration columns. Refuse a range
# that would make those omitted columns nonzero instead of silently ignoring it.
OBSERVATION_ANNEALING = ("observation_annealing", "coefficient")


def check_observation_annealing(adr_table: Mapping[str, Mapping[str, object]]) -> None:
    """Refuse an ``adr_custom_cfg_dict`` observation annealing range other than (0, 0).

    Raises:
        ValueError: the table omits the range or states it at another value.
    """
    group, param = OBSERVATION_ANNEALING
    if group not in adr_table or param not in adr_table[group]:
        raise ValueError(
            f"adr_custom_cfg_dict.{group}.{param} is missing; every program task states it as (0.0, 0.0)"
        )
    value = tuple(adr_table[group][param])
    if value != (0.0, 0.0):
        raise ValueError(
            f"adr_custom_cfg_dict.{group}.{param} is {value}; it must be (0.0, 0.0): the "
            "observation tables carry no column it scales"
        )


@dataclass(frozen=True)
class ObsPart:
    """One channel: its name, its width (an int, ``ACTION_DIM``, or None for an image or a
    tactile map), its kind and explicit coordinate references.

    ``name`` identifies the fixed meaning, including units and conventions. ``basis``
    names coordinate descriptions resolved from the environment cfg and robot profile.
    """

    name: str
    width: Width
    kind: Kind = "state"
    # Coordinate keys resolve through the cfg; fixed semantics belong to name.
    basis: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("observation channel name must be a nonempty string")
        if (
            not isinstance(self.basis, tuple)
            or any(not isinstance(key, str) or not key for key in self.basis)
            or len(set(self.basis)) != len(self.basis)
        ):
            raise ValueError(f"channel {self.name!r}: basis must be a tuple of unique names")
        if self.kind not in KINDS:
            raise ValueError(f"channel {self.name!r}: unknown kind {self.kind!r}; one of {KINDS}")
        if self.kind == "state":
            if self.width is None:
                raise ValueError(f"state channel {self.name!r} needs a width")
            if isinstance(self.width, bool) or (
                not isinstance(self.width, int) and self.width != ACTION_DIM
            ):
                raise ValueError(f"state channel {self.name!r}: unknown width {self.width!r}")
            if isinstance(self.width, int) and self.width <= 0:
                raise ValueError(
                    f"state channel {self.name!r}: width must be positive, got {self.width}"
                )
        elif self.width is not None:
            raise ValueError(
                f"{self.kind} channel {self.name!r} declares no width (the sensor's shape rules)"
            )


@dataclass(frozen=True)
class ObsLayout:
    """One role's channels, in network-input order."""

    name: str
    parts: tuple[ObsPart, ...]

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError(f"layout {self.name!r} has no channels")
        seen: set[str] = set()
        for part in self.parts:
            if part.name in seen:
                raise ValueError(f"layout {self.name!r}: channel {part.name!r} declared twice")
            seen.add(part.name)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(part.name for part in self.parts)

    def offsets(self, **dims: int) -> dict[str, tuple[int, int]]:
        """``name -> (start, stop)`` column span of each state channel in the packed
        order (table order, state channels only); image channels are not columns and are
        skipped. The action width must be given exactly when the table uses ``ACTION_DIM``."""
        used = {ACTION_DIM for p in self.parts if p.width == ACTION_DIM}
        if set(dims) != used:
            raise ValueError(f"layout {self.name!r} needs dims {sorted(used)}, got {sorted(dims)}")
        spans: dict[str, tuple[int, int]] = {}
        offset = 0
        for part in self.parts:
            if part.kind != "state":
                continue
            width = dims[ACTION_DIM] if part.width == ACTION_DIM else part.width
            spans[part.name] = (offset, offset + width)
            offset += width
        return spans

    def width(self, **dims: int) -> int:
        """The packed width of the state channels."""
        spans = self.offsets(**dims)
        return max((stop for _, stop in spans.values()), default=0)


class ObsSource:
    """Marker of a node that declares the channels of its output tensors: ``obs_parts``
    maps an output attribute to the parts it concatenates in order (the task layer's
    ``ObsPackerNode``: ``out``, when its parts are declared; the task and block code nodes:
    their one channel). A role emitted as one tensor is checked through it. A source that
    declares nothing keeps the empty default, and the guard refuses its outputs."""

    obs_parts: Mapping[str, tuple[ObsPart, ...]] = MappingProxyType({})


class RoleObs:
    """The per-role layout table of a task and the guard over its observation hook."""

    def __init__(self, **roles: ObsLayout) -> None:
        if not roles:
            raise ValueError("RoleObs declares at least one role")
        for role, layout in roles.items():
            if not isinstance(layout, ObsLayout):
                raise TypeError(
                    f"role {role!r}: expected an ObsLayout, got {type(layout).__name__}"
                )
        self.roles: Mapping[str, ObsLayout] = MappingProxyType(dict(roles))

    def layout(self, role: str) -> ObsLayout:
        """The layout a builder packs ``role`` by, before the hook exists to ``check``."""
        if role not in self.roles:
            raise ValueError(
                f"observation roles differ: the layout table declares {sorted(self.roles)}, the task packs {role!r}"
            )
        return self.roles[role]

    def check_compatible(self, live: RoleObs) -> None:
        """Raise if this table would change the live environment's observation contract.

        Compare ordered channel declarations, excluding display labels. This early guard
        does not replace the completed tensor-contract check after setup.

        Raises:
            ValueError: A role is added, removed or has a different layout.
        """
        differing = [
            role
            for role in sorted(self.roles.keys() | live.roles.keys())
            if role not in self.roles
            or role not in live.roles
            or self.roles[role].parts != live.roles[role].parts
        ]
        if differing:
            raise ValueError(
                f"cannot change the live observation role table; differing roles: {differing}"
            )

    def contract(
        self,
        observations: Mapping[str, Tensor | Mapping[str, Tensor]],
        *,
        action_dim: int,
        basis: Mapping[str, JsonValue],
        roles: Sequence[str] | None = None,
    ) -> ObservationRecord:
        """Describe the actual network inputs after the program's dry cycle.

        Args:
            observations: Role-keyed tensors, each batched ``(B, *event_shape)``.
            action_dim: Width of the built action layout, resolving ``ACTION_DIM``.
            basis: Cfg/profile-resolved coordinates referenced explicitly by parts.
            roles: Consumed roles; None selects the entire declared table. Deployment
                selects its live policy role rather than recording inert simulator roles.

        Returns:
            Plain structural data, independent of table labels, batch size and device.

        Raises:
            ValueError: Missing roles/coordinates, channel order or stated widths differ.
        """
        if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim <= 0:
            raise ValueError(f"action_dim must be a positive integer, got {action_dim!r}")
        selected = tuple(self.roles) if roles is None else tuple(roles)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("observation contract needs nonempty, unique roles")
        if roles is None and observations.keys() != self.roles.keys():
            raise ValueError(
                f"observation contract roles {list(observations)} differ from {list(self.roles)}"
            )
        record: ObservationRecord = {}
        for role in selected:
            layout = self.layout(role)
            if role not in observations:
                raise ValueError(f"observation contract missing role {role!r}")
            payload = observations[role]
            parts = []
            for part in layout.parts:
                coordinates = {}
                for key in part.basis:
                    if key not in basis:
                        raise ValueError(
                            f"role {role!r} channel {part.name!r} missing basis {key!r}"
                        )
                    coordinates[key] = deepcopy(basis[key])
                width = action_dim if part.width == ACTION_DIM else part.width
                parts.append(
                    PartContract(name=part.name, kind=part.kind, width=width, basis=coordinates)
                )
            if isinstance(payload, Mapping):
                if tuple(payload) != layout.names:
                    raise ValueError(
                        f"role {role!r} channel order {tuple(payload)} differs from {layout.names}"
                    )
                tensors = [
                    _tensor_contract(role, part["name"], payload[part["name"]], [part])
                    for part in parts
                ]
                record[role] = RoleContract(emission="named", tensors=tensors)
            else:
                if any(part["kind"] != "state" for part in parts):
                    raise ValueError(f"packed role {role!r} must contain only state parts")
                record[role] = RoleContract(
                    emission="packed", tensors=[_tensor_contract(role, role, payload, parts)]
                )
        _validate_record(record, "built observation contract")
        return record

    def check(self, obs_refs: Mapping[str, TensorRef | Mapping[str, TensorRef]]) -> None:
        """Raise unless ``obs_refs`` (``Program.observation_refs()``) emits exactly the
        declared roles, each a channel Dict in layout order or one tensor the layout
        describes (``_check_tensor``), with every channel name bound to one tensor across
        roles (a one-tensor role's channel is named after the role, as dex-rl names it)."""
        declared, emitted = set(self.roles), set(obs_refs)
        if declared != emitted:
            raise ValueError(
                f"observation roles differ: the layout table declares {sorted(declared)}, "
                f"the hook emits {sorted(emitted)}"
            )
        bound: dict[str, tuple[str, TensorRef]] = {}
        for role, layout in self.roles.items():
            emission = obs_refs[role]
            channels = emission if isinstance(emission, Mapping) else {role: emission}
            if isinstance(emission, Mapping) and tuple(channels) != layout.names:
                raise ValueError(
                    f"role {role!r} emits {tuple(channels)}; layout {layout.name!r} declares {layout.names}"
                )
            for name, ref in channels.items():
                if not isinstance(ref, TensorRef):
                    raise TypeError(f"role {role!r} channel {name!r} is not a tensor read: {ref!r}")
                prior = bound.setdefault(name, (role, ref))
                if prior[1].node is not ref.node or prior[1].attr != ref.attr:
                    raise ValueError(
                        f"channel {name!r} is {ref!r} in role {role!r} but {prior[1]!r} in role {prior[0]!r}"
                    )
            if not isinstance(emission, Mapping):
                _check_tensor(role, layout, emission)


def _check_tensor(role: str, layout: ObsLayout, ref: TensorRef) -> None:
    """A role emitted as one tensor: its producer must declare that output's channels
    (``ObsSource``), and they must be the layout's (names, widths and kinds,
    in order). A deploy build's non-member stand-in (``InertNode``) is not inspected: its
    real class is never constructed, so it declares nothing. Its output is dead code there or
    a pinned cut buffer. The guard over such a role is
    the training or simulator build of the recorded program, which constructs the real
    producer; a deploy build checks only the roles its own members produce."""
    node = ref.node
    if isinstance(node, InertNode):
        return
    declared = node.obs_parts.get(ref.attr) if isinstance(node, ObsSource) else None
    if declared is None:
        raise ValueError(
            f"role {role!r} emits one tensor ({ref!r}) whose channels its producer does not "
            f"declare; layout {layout.name!r} declares {_spans(layout.parts)}"
        )
    if declared != layout.parts:
        differing: list[str] = []
        for producer, expected in zip(declared, layout.parts):
            for field in fields(type(producer)):
                actual_value = getattr(producer, field.name)
                expected_value = getattr(expected, field.name)
                if actual_value != expected_value:
                    differing.append(
                        f"{producer.name}.{field.name}: producer={actual_value!r}, layout={expected_value!r}"
                    )
        raise ValueError(
            f"role {role!r} reads {_spans(declared)} ({ref!r}); layout {layout.name!r} "
            f"declares {_spans(layout.parts)}; differing fields: {'; '.join(differing)}"
        )


def _spans(parts: tuple[ObsPart, ...]) -> tuple[tuple[str, Width], ...]:
    return tuple((part.name, part.width) for part in parts)


def _tensor_contract(
    role: str, key: str, value: Tensor, parts: list[PartContract]
) -> TensorContract:
    from torch import Tensor

    if not isinstance(value, Tensor) or value.ndim < 1:
        raise ValueError(f"role {role!r} tensor {key!r} must be a batched tensor")
    shape = list(value.shape[1:])
    if all(part["kind"] == "state" for part in parts):
        width = sum(part["width"] for part in parts if part["width"] is not None)
        if shape != [width]:
            raise ValueError(
                f"role {role!r} tensor {key!r} has shape {shape}, declared width {width}"
            )
    return TensorContract(
        key=key, shape=shape, dtype=str(value.dtype).removeprefix("torch."), parts=parts
    )


def observation_contract_digest(record: ObservationRecord) -> str:
    """Content address of one structural role set; display labels are not in the record."""
    _validate_record(record, "observation contract")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def observation_catalog(record: ObservationRecord) -> ObservationCatalog:
    """Snapshot a role set into the plain, versioned checkpoint catalog."""
    return ObservationCatalog(
        version=1, records={observation_contract_digest(record): deepcopy(record)}
    )


def validate_observation_catalog(
    recorded: ObservationCatalog | None, *, source: str
) -> ObservationCatalog:
    """Validate structural metadata, without establishing compatibility with any input.

    Raises:
        ValueError: The contract is missing, malformed, an unknown version or corrupted.
    """
    if recorded is None:
        raise ValueError(
            f"{source} records no structural observation contract; missing or name-only "
            "stamps require a checkpoint trained with the structural contract"
        )
    _require_keys(recorded, {"version", "records"}, f"{source} observation catalog")
    if type(recorded["version"]) is not int or recorded["version"] != 1:
        raise ValueError(
            f"{source} observation catalog version {recorded['version']!r} is unsupported"
        )
    records = recorded["records"]
    if not isinstance(records, dict) or not records:
        raise ValueError(f"{source} observation catalog records must be a nonempty mapping")
    for digest, record in records.items():
        _validate_record(record, f"{source} record {digest}")
        if digest != observation_contract_digest(record):
            raise ValueError(f"{source} observation record {digest!r} has a mismatched digest")
    return recorded


def check_observation_contract(
    built: ObservationRecord,
    recorded: ObservationCatalog | None,
    *,
    roles: Mapping[str, str],
    source: str,
) -> None:
    """Require every consumed role to match within one recorded structural role set.

    Args:
        built: Completed input contract, resolved from the built program's tensors.
        recorded: Checkpoint's structural catalog, never its display labels.
        roles: Built-role to saved-role mapping, e.g. teacher to policy. A packed
            tensor's role-derived key follows that explicit remapping.
        source: Checkpoint identifier included in failures.

    Raises:
        ValueError: Missing/invalid metadata or no one record matches all consumed roles.
    """
    catalog = validate_observation_catalog(recorded, source=source)
    _validate_record(built, "built observation contract")
    if not roles:
        raise ValueError("observation compatibility requires nonempty consumed roles")
    for role in roles:
        if role not in built:
            raise ValueError(f"built observation contract missing consumed role {role!r}")
    problems = []
    for digest, candidate in catalog["records"].items():
        differences = []
        for role, saved_role in roles.items():
            if saved_role not in candidate:
                differences.append(f"missing saved role {saved_role!r} for {role!r}")
                continue
            expected = built[role]
            if expected["emission"] == "packed" and role != saved_role:
                expected = deepcopy(expected)
                expected["tensors"][0]["key"] = saved_role
            difference = _first_difference(expected, candidate[saved_role], role)
            if difference is not None:
                differences.append(difference)
        if not differences:
            return
        problems.append(f"record {digest}: " + "; ".join(differences))
    raise ValueError(f"{source} observation contract mismatch:\n  " + "\n  ".join(problems))


def _require_keys(value: object, keys: set[str], where: str) -> None:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"{where} must contain exactly {sorted(keys)}")


def _validate_json(value: JsonValue, where: str) -> None:
    """Accept discrete coordinate identities without implicit conversions."""
    if type(value) in (bool, int, str):
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json(item, f"{where}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{where} must contain only string keys")
            _validate_json(item, f"{where}.{key}")
    else:
        raise ValueError(
            f"{where} must contain bool, int or str values, or lists/dicts of them, "
            f"got {type(value).__name__}"
        )


def _validate_record(record: ObservationRecord, where: str) -> None:
    if not isinstance(record, dict) or not record:
        raise ValueError(f"{where} must be a nonempty role mapping")
    for role, descriptor in record.items():
        if not isinstance(role, str) or not role:
            raise ValueError(f"{where} role names must be nonempty strings")
        role_path = f"{where}.{role}"
        _require_keys(descriptor, {"emission", "tensors"}, role_path)
        emission = descriptor["emission"]
        if emission not in ("named", "packed"):
            raise ValueError(f"{role_path}.emission must be named or packed")
        tensors = descriptor["tensors"]
        if not isinstance(tensors, list) or not tensors:
            raise ValueError(f"{role_path}.tensors must be a nonempty list")
        if emission == "packed" and len(tensors) != 1:
            raise ValueError(f"{role_path}: packed role must have one tensor")
        keys: set[str] = set()
        for index, tensor in enumerate(tensors):
            path = f"{role_path}.tensors[{index}]"
            _require_keys(tensor, {"key", "shape", "dtype", "parts"}, path)
            key = tensor["key"]
            if not isinstance(key, str) or not key or key in keys:
                raise ValueError(f"{path}.key must be a unique nonempty name")
            keys.add(key)
            if emission == "packed" and key != role:
                raise ValueError(f"{path}.key must be the packed role {role!r}")
            shape = tensor["shape"]
            if not isinstance(shape, list) or any(
                type(dim) is not int or dim <= 0 for dim in shape
            ):
                raise ValueError(
                    f"{path}.shape must be a list of positive integer event dimensions"
                )
            if not isinstance(tensor["dtype"], str) or not tensor["dtype"]:
                raise ValueError(f"{path}.dtype must be a nonempty string")
            parts = tensor["parts"]
            if not isinstance(parts, list) or not parts:
                raise ValueError(f"{path}.parts must be a nonempty list")
            if emission == "named" and len(parts) != 1:
                raise ValueError(f"{path}: named tensor must have one part")
            names: set[str] = set()
            for part in parts:
                _require_keys(part, {"name", "kind", "width", "basis"}, f"{path}.parts")
                name = part["name"]
                if not isinstance(name, str) or not name or name in names:
                    raise ValueError(f"{path}.parts need unique nonempty names")
                names.add(name)
                kind, width = part["kind"], part["width"]
                if kind == "state":
                    if type(width) is not int or width <= 0:
                        raise ValueError(f"{path}.{name}.width must be a positive integer")
                elif kind in ("vision", "tactile"):
                    if width is not None or emission == "packed":
                        raise ValueError(f"{path}.{name}: sensor part must be named with no width")
                else:
                    raise ValueError(f"{path}.{name}.kind {kind!r} is unknown")
                if not isinstance(part["basis"], dict):
                    raise ValueError(f"{path}.{name}.basis must be a mapping")
                _validate_json(part["basis"], f"{path}.{name}.basis")
            if all(part["kind"] == "state" for part in parts):
                width = sum(part["width"] for part in parts if part["width"] is not None)
                if shape != [width]:
                    raise ValueError(f"{path}.shape {shape} disagrees with declared width {width}")


def _first_difference(expected: object, saved: object, path: str) -> str | None:
    """Find a precise field mismatch without conflating bools and numeric coordinates."""
    if type(expected) is not type(saved):
        return f"{path}: built {expected!r}, recorded {saved!r}"
    if isinstance(expected, dict) and isinstance(saved, dict):
        if expected.keys() != saved.keys():
            return f"{path}: built keys {list(expected)}, recorded keys {list(saved)}"
        for key, value in expected.items():
            difference = _first_difference(value, saved[key], f"{path}.{key}")
            if difference is not None:
                return difference
    elif isinstance(expected, list) and isinstance(saved, list):
        if len(expected) != len(saved):
            return f"{path}: built length {len(expected)}, recorded length {len(saved)}"
        for index, (value, other) in enumerate(zip(expected, saved, strict=True)):
            item_path = f"{path}[{index}]"
            if isinstance(value, dict) and "key" in value:
                item_path += f"({value['key']})"
            elif isinstance(value, dict) and "name" in value:
                item_path += f"({value['name']})"
            difference = _first_difference(value, other, item_path)
            if difference is not None:
                return difference
    elif expected != saved:
        return f"{path}: built {expected!r}, recorded {saved!r}"
    return None
