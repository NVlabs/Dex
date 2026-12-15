"""Construction-time contracts for dataclass node configurations."""

import copy
import typing
from collections import UserList
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, replace
from types import MappingProxyType
from typing import ClassVar, Literal, TypedDict
from unittest.mock import patch

import numpy as np
import pytest
from cfg_postponed import DenseCfg, DenseChildCfg, SparseCfg, SparseChildCfg

from dex_tensors.engine import (
    IdempotentStatefulNode,
    InertNode,
    Node,
    NodeCfg,
    ProgressiveStatefulNode,
)


@dataclass(kw_only=True)
class ScalarCfg(NodeCfg):
    count: int = 1
    gain: float = 1.0
    enabled: bool = True
    name: str = "sensor"


@dataclass(kw_only=True)
class ContainerCfg(NodeCfg):
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    indices: tuple[int, ...] = ()
    names: list[str] = field(default_factory=list)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    optional_gain: float | None = None
    mode: Literal[1, False, "sim"] = "sim"


@dataclass
class Frame:
    follow_table_translation: bool = True


@dataclass(kw_only=True)
class FrameCfg(NodeCfg):
    frame: Frame


class RequiredCamera(TypedDict):
    count: int
    pose: tuple[float, float, float]


class CameraWithOptionalLabel(RequiredCamera, total=False):
    label: str


@dataclass(kw_only=True)
class CameraCfg(NodeCfg):
    cameras: dict[str, CameraWithOptionalLabel]


@pytest.mark.parametrize("cfg_cls", [SparseCfg, DenseCfg, SparseChildCfg, DenseChildCfg])
def test_postponed_typed_dict_accepts_omitted_optional_keys(cfg_cls: type[NodeCfg]) -> None:
    payload = {"name": "camera"}
    assert cfg_cls(payload=payload).payload is payload


@pytest.mark.parametrize("cfg_cls", [SparseCfg, DenseCfg, SparseChildCfg, DenseChildCfg])
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"label": "wrist"},
        {"name": 1},
        {"name": "camera", "label": 1},
        {"name": "camera", "typo": 1},
    ],
    ids=[
        "missing-required",
        "optional-only",
        "wrong-required-type",
        "wrong-optional-type",
        "unknown-key",
    ],
)
def test_postponed_typed_dict_rejects_invalid_payload(
    cfg_cls: type[NodeCfg], payload: dict[str, str | int]
) -> None:
    with pytest.raises(TypeError, match=rf"{cfg_cls.__name__}.payload: expected .*got dict"):
        cfg_cls(payload=payload)


def test_typed_dict_accepts_required_and_optional_keys_without_coercion() -> None:
    cameras: dict[str, CameraWithOptionalLabel] = {
        "left": {"count": 1, "pose": (0, 1.0, 2.0)},
        "right": {"count": 2, "pose": (0.0, 1.0, 2.0), "label": "wrist"},
    }
    assert CameraCfg(cameras=cameras).cameras is cameras


def test_total_false_typed_dict_accepts_an_empty_mapping() -> None:
    class Options(TypedDict, total=False):
        enabled: bool

    @dataclass(kw_only=True)
    class OptionsCfg(NodeCfg):
        options: Options

    assert OptionsCfg(options={}).options == {}
    assert OptionsCfg(options={"enabled": False}).options == {"enabled": False}
    with pytest.raises(TypeError, match=r"OptionsCfg.options: expected .*got"):
        OptionsCfg(options={"enabled": 1})


@pytest.mark.parametrize(
    "camera",
    [
        {"pose": (0, 1, 2)},
        {"count": 1},
        {"count": 1, "pose": (0, 1, 2), "typo": "wrist"},
        {"count": 1, "pose": [0, 1, 2]},
        {"count": True, "pose": (0, 1, 2)},
        {"count": 1, "pose": (0, 1, 2), "label": 1},
        [1, (0, 1, 2)],
    ],
)
def test_typed_dict_rejects_missing_unknown_and_wrong_typed_items(
    camera: dict[str, int | str | list[int] | tuple[int, ...]] | list[int | tuple[int, ...]],
) -> None:
    with pytest.raises(TypeError, match=r"CameraCfg.cameras: expected .*got dict"):
        CameraCfg(cameras={"left": camera})


def test_typed_dict_unreadable_item_hint_fails_loudly() -> None:
    class UnreadableRecord(TypedDict):
        value: "UnavailableCameraType"  # noqa: F821 — intentionally unresolved

    @dataclass(kw_only=True)
    class UnreadableCfg(NodeCfg):
        record: UnreadableRecord

    with pytest.raises(TypeError, match=r"UnreadableCfg.record:.*UnavailableCameraType"):
        UnreadableCfg(record={"value": 1})


def test_required_and_unknown_fields_name_class_and_field() -> None:
    @dataclass(kw_only=True)
    class RequiredCfg(NodeCfg):
        count: int

    with pytest.raises(TypeError, match=r"RequiredCfg.*count"):
        RequiredCfg()
    with pytest.raises(TypeError, match=r"RequiredCfg.*coutn"):
        RequiredCfg(count=1, coutn=2)
    assert RequiredCfg(count=2).count == 2


def test_constructor_is_keyword_only() -> None:
    with pytest.raises(TypeError, match="ScalarCfg"):
        ScalarCfg(2)


def test_inherited_fields_and_required_subclass_fields_are_validated() -> None:
    @dataclass(kw_only=True)
    class ChildCfg(ScalarCfg):
        label: str

    assert ChildCfg(label="arm", count=2).count == 2
    with pytest.raises(TypeError, match=r"ChildCfg.*label"):
        ChildCfg()
    with pytest.raises(TypeError, match=r"ChildCfg.count: expected .*int.*got bool True"):
        ChildCfg(label="arm", count=True)


@pytest.mark.parametrize("value", [True, False, 1.5, "1", None, np.int64(1)])
def test_int_rejects_other_types(value: bool | float | str | None | np.int64) -> None:
    with pytest.raises(TypeError) as error:
        ScalarCfg(count=value)
    message = str(error.value)
    assert "ScalarCfg.count: expected" in message
    assert "int" in message
    assert f"got {type(value).__name__}" in message
    assert repr(value) in message


@pytest.mark.parametrize("value", [True, False, "1.0", None, np.float32(1.0)])
def test_float_rejects_bool_and_non_numeric_types(
    value: bool | str | None | np.float32,
) -> None:
    with pytest.raises(TypeError, match=r"ScalarCfg.gain: expected .*float.*got"):
        ScalarCfg(gain=value)


@pytest.mark.parametrize("value", [2, 2.5, np.float64(2.5)])
def test_float_accepts_int_and_float_subclasses_without_coercion(
    value: int | float | np.float64,
) -> None:
    cfg = ScalarCfg(gain=value)
    assert cfg.gain is value


@pytest.mark.parametrize("value", [0, 1, "true", np.bool_(True)])
def test_bool_rejects_truthy_non_bools(value: int | str | np.bool_) -> None:
    with pytest.raises(TypeError, match=r"ScalarCfg.enabled: expected .*bool.*got"):
        ScalarCfg(enabled=value)


def test_string_rejects_non_string() -> None:
    with pytest.raises(TypeError, match=r"ScalarCfg.name: expected .*str.*got int 1"):
        ScalarCfg(name=1)


@pytest.mark.parametrize(
    "position", [[1.0, 2.0, 3.0], (1.0, 2.0), (1.0, 2.0, 3.0, 4.0), (True, 2.0, 3.0)]
)
def test_fixed_tuple_requires_tuple_length_and_element_types(
    position: list[float] | tuple[float, ...],
) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.position: expected .*tuple.*got"):
        ContainerCfg(position=position)


@pytest.mark.parametrize("indices", [[1, 2], (1, True), (1, "2")])
def test_variadic_tuple_validates_container_and_elements(
    indices: list[int] | tuple[int | str, ...],
) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.indices: expected .*tuple.*got"):
        ContainerCfg(indices=indices)


@pytest.mark.parametrize("names", [("arm",), ["arm", 1]])
def test_list_validates_container_and_elements(names: tuple[str, ...] | list[str | int]) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.names: expected .*list.*got"):
        ContainerCfg(names=names)


@pytest.mark.parametrize("ranges", [{1: (0.0, 1.0)}, {"gain": [0.0, 1.0]}, {"gain": (0.0, True)}])
def test_dict_validates_keys_and_nested_values(
    ranges: dict[str | int, list[float] | tuple[float, float]],
) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.ranges: expected .*dict.*got"):
        ContainerCfg(ranges=ranges)


def test_valid_containers_keep_identity_and_defaults_are_independent() -> None:
    names = ["arm"]
    ranges = {"gain": (0, 1.0)}
    cfg = ContainerCfg(position=(1, 2, 3), indices=(0, 2), names=names, ranges=ranges)
    assert cfg.names is names
    assert cfg.ranges is ranges
    assert cfg.position == (1, 2, 3)
    assert cfg.indices == (0, 2)
    first, second = ContainerCfg(), ContainerCfg()
    first.names.append("sensor")
    first.ranges["gain"] = (0.0, 1.0)
    assert second.names == []
    assert second.ranges == {}


@pytest.mark.parametrize("gain", [None, 1, 1.5])
def test_union_accepts_each_alternative(gain: float | None) -> None:
    assert ContainerCfg(optional_gain=gain).optional_gain is gain


@pytest.mark.parametrize("gain", [True, "1"])
def test_union_does_not_coerce_invalid_values(gain: bool | str) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.optional_gain: expected .*float.*got"):
        ContainerCfg(optional_gain=gain)


@pytest.mark.parametrize("mode", [1, False, "sim"])
def test_literal_accepts_exact_types_and_values(mode: int | bool | str) -> None:
    assert ContainerCfg(mode=mode).mode is mode


@pytest.mark.parametrize("mode", [True, 0, 1.0, "cycle"])
def test_literal_rejects_equal_values_with_different_types(mode: bool | int | float | str) -> None:
    with pytest.raises(TypeError, match=r"ContainerCfg.mode: expected .*Literal.*got"):
        ContainerCfg(mode=mode)


@pytest.mark.parametrize("copied", [False, True])
def test_missing_sentinel_is_not_an_optional_value(copied: bool) -> None:
    sentinel = copy.deepcopy(MISSING) if copied else MISSING
    with pytest.raises(TypeError, match=r"ContainerCfg.optional_gain.*missing"):
        ContainerCfg(optional_gain=sentinel)


def test_invalid_default_is_checked_at_construction() -> None:
    @dataclass(kw_only=True)
    class BadDefaultCfg(NodeCfg):
        count: int = "one"

    with pytest.raises(TypeError, match=r"BadDefaultCfg.count: expected .*int.*got str 'one'"):
        BadDefaultCfg()


@pytest.mark.parametrize(
    "node_type", [Node, InertNode, IdempotentStatefulNode, ProgressiveStatefulNode]
)
def test_class_type_accepts_each_node_kind(node_type: type) -> None:
    @dataclass(kw_only=True)
    class ConcreteCfg(NodeCfg):
        class_type = node_type

    assert ConcreteCfg().class_type is node_type


@pytest.mark.parametrize("node_type", [int, "Node", 1])
def test_class_type_rejects_non_node_classes_and_instances(node_type: type | str | int) -> None:
    @dataclass(kw_only=True)
    class BadClassCfg(NodeCfg):
        class_type = node_type

    with pytest.raises(TypeError, match=r"BadClassCfg.class_type"):
        BadClassCfg()


def test_class_type_is_optional_class_metadata_not_an_instance_field() -> None:
    assert ScalarCfg().class_type is None
    assert "class_type" not in {item.name for item in fields(ScalarCfg)}
    with pytest.raises(TypeError, match=r"ScalarCfg.*class_type"):
        ScalarCfg(class_type=Node)


def test_class_type_cannot_be_redeclared_as_an_instance_field() -> None:
    @dataclass(kw_only=True)
    class FieldClassCfg(NodeCfg):
        class_type: type | None = None

    with pytest.raises(TypeError, match=r"FieldClassCfg.class_type.*ClassVar"):
        FieldClassCfg()


def test_class_vars_are_not_validated_as_fields() -> None:
    @dataclass(kw_only=True)
    class MetadataCfg(NodeCfg):
        metadata: ClassVar[int] = "not a field"

    assert MetadataCfg().metadata == "not a field"


def test_undecorated_subclass_with_new_annotations_fails_loud() -> None:
    class UndecoratedCfg(ScalarCfg):
        label: str = "arm"

    with pytest.raises(TypeError, match=r"UndecoratedCfg.*dataclass"):
        UndecoratedCfg()


def test_undecorated_subclass_without_new_fields_also_fails_loud() -> None:
    class UndecoratedCfg(ScalarCfg):
        pass

    with pytest.raises(TypeError, match=r"UndecoratedCfg.*dataclass"):
        UndecoratedCfg()


def test_subclass_with_positional_fields_is_refused() -> None:
    @dataclass
    class PositionalCfg(NodeCfg):
        count: int = 1

    with pytest.raises(TypeError, match=r"PositionalCfg.*kw_only"):
        PositionalCfg(count=1)


def test_unreadable_forward_hint_is_not_silently_skipped() -> None:
    @dataclass(kw_only=True)
    class UnreadableCfg(NodeCfg):
        record: "MissingRecordType" = None  # noqa: F821 — deliberately unresolvable

    with pytest.raises(TypeError, match=r"UnreadableCfg.*MissingRecordType"):
        UnreadableCfg()


def test_resolvable_forward_hint_is_checked() -> None:
    @dataclass(kw_only=True)
    class ForwardCfg(NodeCfg):
        record: "ScalarCfg"

    child = ScalarCfg()
    assert ForwardCfg(record=child).record is child
    with pytest.raises(TypeError, match=r"ForwardCfg.record: expected .*ScalarCfg.*got"):
        ForwardCfg(record="wrong")


def test_unsupported_hint_form_is_not_silently_skipped() -> None:
    @dataclass(kw_only=True)
    class UnsupportedCfg(NodeCfg):
        values: Iterable[int]

    with pytest.raises(TypeError, match=r"UnsupportedCfg.values.*unreadable.*Iterable"):
        UnsupportedCfg(values=[1])


class PartlyUnsupportedRecord(TypedDict, total=False):
    values: Iterable[int]


@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (list[Iterable[int]], []),
        (dict[str, Iterable[int]], {}),
        (tuple[Iterable[int], ...], ()),
        (int | Iterable[int], 1),
        (PartlyUnsupportedRecord, {}),
    ],
    ids=[
        "empty-list",
        "empty-dict",
        "empty-tuple",
        "union-arm-matched-first",
        "absent-typeddict-key",
    ],
)
def test_unsupported_item_hint_fails_even_when_no_value_reaches_it(
    hint: object, value: object
) -> None:
    @dataclass(kw_only=True)
    class HiddenCfg(NodeCfg):
        values: hint  # type: ignore[valid-type]

    with pytest.raises(TypeError, match=r"HiddenCfg.values: unreadable hint form .*Iterable"):
        HiddenCfg(values=value)


class PlainProtocol(typing.Protocol):
    def step(self) -> None: ...


@typing.runtime_checkable
class StepProtocol(typing.Protocol):
    def step(self) -> None: ...


@typing.runtime_checkable
class DataProtocol(typing.Protocol):
    rate: float


class Stepper:
    rate = 1.0

    def step(self) -> None:
        pass


@pytest.mark.parametrize(
    ("hint", "value"),
    [
        (list[type[Iterable[int]]], []),
        (type[list[int]] | None, None),
        (type[int | list[int]] | None, None),
        (list[type[Hashable | list[int]]], []),
        (type[object | PlainProtocol] | None, None),
        (PlainProtocol | None, None),
        (type[PlainProtocol] | None, None),
        (type[DataProtocol] | None, None),
    ],
    ids=[
        "type-of-generic-in-empty-list",
        "type-of-generic",
        "type-of-union-with-generic-arm",
        "type-of-union-generic-arm-after-arm-object-matches",
        "type-of-union-protocol-arm-after-object",
        "protocol-not-runtime-checkable",
        "type-of-protocol-not-runtime-checkable",
        "type-of-data-protocol",
    ],
)
def test_class_check_that_cannot_run_fails_even_when_no_value_reaches_it(
    hint: object, value: object
) -> None:
    @dataclass(kw_only=True)
    class ProbedCfg(NodeCfg):
        values: hint  # type: ignore[valid-type]

    with pytest.raises(TypeError, match=r"ProbedCfg.values: .* cannot be checked at runtime"):
        ProbedCfg(values=value)


def test_runtime_checkable_protocols_and_class_unions_are_checked() -> None:
    @dataclass(kw_only=True)
    class CheckableCfg(NodeCfg):
        stepper: StepProtocol
        clocked: DataProtocol
        kind: type[int | str]
        stepper_type: type[StepProtocol]

    cfg = CheckableCfg(stepper=Stepper(), clocked=Stepper(), kind=str, stepper_type=Stepper)
    assert cfg.kind is str
    with pytest.raises(TypeError) as refused:
        CheckableCfg(stepper=object(), clocked=object(), kind=float, stepper_type=object)
    assert str(refused.value).count("CheckableCfg.") == 4


def test_hints_are_cached_but_each_new_value_is_validated() -> None:
    from dex_tensors.engine import _cfgcheck

    @dataclass(kw_only=True)
    class CachedCfg(NodeCfg):
        count: int

    with patch.object(
        _cfgcheck.typing, "get_type_hints", wraps=_cfgcheck.typing.get_type_hints
    ) as read_hints:
        assert CachedCfg(count=1).count == 1
        with pytest.raises(TypeError, match=r"CachedCfg.count: expected .*int.*got bool True"):
            CachedCfg(count=True)
        assert CachedCfg(count=2).count == 2
    assert read_hints.call_count == 1


def test_empty_tuple_annotation_accepts_only_empty_tuple() -> None:
    @dataclass(kw_only=True)
    class EmptyTupleCfg(NodeCfg):
        values: tuple[()]

    assert EmptyTupleCfg(values=()).values == ()
    with pytest.raises(TypeError, match=r"EmptyTupleCfg.values: expected .*tuple.*got"):
        EmptyTupleCfg(values=(1,))


def test_type_validation_precedes_subclass_value_checks() -> None:
    @dataclass(kw_only=True)
    class PositiveCfg(NodeCfg):
        count: int

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.count <= 0:
                raise ValueError("count must be positive")

    with pytest.raises(TypeError, match=r"PositiveCfg.count: expected .*int.*got str 'one'"):
        PositiveCfg(count="one")
    with pytest.raises(ValueError, match="count must be positive"):
        PositiveCfg(count=0)
    assert PositiveCfg(count=1).count == 1


def test_owned_record_namespaces_are_explicit() -> None:
    from dex_tensors.engine._cfgcheck import OWN_MODULES

    assert OWN_MODULES == ("dextrah.", "dex_tensors.", "dex_rl.")


def test_nested_owned_record_fields_are_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_tensors.engine import _cfgcheck

    monkeypatch.setattr(_cfgcheck, "OWN_MODULES", (*_cfgcheck.OWN_MODULES, __name__))
    with pytest.raises(
        TypeError, match=r"Frame.follow_table_translation: expected .*bool.*got int 1"
    ):
        FrameCfg(frame=Frame(follow_table_translation=1))
    frame = Frame(follow_table_translation=False)
    assert FrameCfg(frame=frame).frame is frame


def test_foreign_record_fields_are_not_walked_but_instance_type_is_checked() -> None:
    frame = Frame(follow_table_translation=1)
    assert FrameCfg(frame=frame).frame is frame
    with pytest.raises(TypeError, match=r"FrameCfg.frame: expected .*Frame.*got"):
        FrameCfg(frame="wrong")


def test_foreign_record_can_have_unresolvable_annotations() -> None:
    @dataclass
    class ForeignRecord:
        backend: "UnavailableBackend" = None  # noqa: F821 — dependency need not be imported

    @dataclass(kw_only=True)
    class ForeignCfg(NodeCfg):
        record: ForeignRecord

    record = ForeignRecord()
    assert ForeignCfg(record=record).record is record


@pytest.mark.parametrize("foreign_base", [False, True])
def test_owned_record_inheriting_foreign_hints_is_not_walked(
    monkeypatch: pytest.MonkeyPatch, foreign_base: bool
) -> None:
    from dex_tensors.engine import _cfgcheck

    monkeypatch.setattr(_cfgcheck, "OWN_MODULES", (*_cfgcheck.OWN_MODULES, __name__))

    @dataclass
    class BaseRecord:
        backend: "UnavailableBackend" = None  # noqa: F821 — dependency need not be imported

    if foreign_base:
        monkeypatch.setattr(BaseRecord, "__module__", "foreign_library.config")

    @dataclass
    class OwnedRecord(BaseRecord):
        enabled: bool = True

    @dataclass(kw_only=True)
    class RecordCfg(NodeCfg):
        record: OwnedRecord

    record = OwnedRecord()
    if foreign_base:
        assert RecordCfg(record=record).record is record
    else:
        with pytest.raises(
            TypeError, match=r"OwnedRecord: unreadable annotations.*UnavailableBackend"
        ):
            RecordCfg(record=record)
    with pytest.raises(TypeError, match=r"RecordCfg.record: expected .*OwnedRecord.*got str"):
        RecordCfg(record="wrong")


def test_owned_records_inside_containers_are_walked(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_tensors.engine import _cfgcheck

    monkeypatch.setattr(_cfgcheck, "OWN_MODULES", (*_cfgcheck.OWN_MODULES, __name__))

    @dataclass(kw_only=True)
    class FramesCfg(NodeCfg):
        frames: dict[str, list[Frame]]

    with pytest.raises(
        TypeError, match=r"Frame.follow_table_translation: expected .*bool.*got int 1"
    ):
        FramesCfg(frames={"arm": [Frame(), Frame(follow_table_translation=1)]})


def test_nested_node_cfg_is_not_rewalked(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_tensors.engine import _cfgcheck

    monkeypatch.setattr(_cfgcheck, "OWN_MODULES", (*_cfgcheck.OWN_MODULES, __name__))

    @dataclass(kw_only=True)
    class OuterCfg(NodeCfg):
        child: ScalarCfg

    child = ScalarCfg()
    child.count = "mutated after construction"
    assert OuterCfg(child=child).child is child


def test_replace_revalidates_the_new_instance() -> None:
    original = ScalarCfg(count=2)
    assert replace(original, count=3).count == 3
    with pytest.raises(TypeError, match=r"ScalarCfg.count: expected .*int.*got bool True"):
        replace(original, count=True)
    assert original.count == 2


@pytest.mark.parametrize("bare", [typing.List, typing.Set, typing.FrozenSet, typing.Type])
def test_bare_typing_container_hint_fails_loud_naming_class_and_field(bare: object) -> None:
    @dataclass(kw_only=True)
    class BareCfg(NodeCfg):
        values: bare = None  # type: ignore[valid-type]

    with pytest.raises(TypeError, match=r"BareCfg.values: bare .*names no"):
        BareCfg()


@dataclass(frozen=True)
class FrozenFrame:
    follow_table_translation: bool = True


@pytest.mark.parametrize(
    ("hint", "build"),
    [
        (set[FrozenFrame], lambda probe: {probe}),
        (frozenset[FrozenFrame], lambda probe: frozenset({probe})),
        (dict[FrozenFrame, int], lambda probe: {probe: 1}),
        (Mapping[str, FrozenFrame], lambda probe: MappingProxyType({"held": probe})),
        (Mapping[FrozenFrame, int], lambda probe: MappingProxyType({probe: 1})),
        (Sequence[FrozenFrame], lambda probe: UserList([probe])),
    ],
    ids=["set", "frozenset", "dict-key", "mapping-value", "mapping-key", "user-list"],
)
def test_owned_records_in_every_accepted_container_are_walked(
    monkeypatch: pytest.MonkeyPatch, hint: object, build
) -> None:
    from dex_tensors.engine import _cfgcheck

    monkeypatch.setattr(_cfgcheck, "OWN_MODULES", (*_cfgcheck.OWN_MODULES, __name__))

    @dataclass(kw_only=True)
    class HeldCfg(NodeCfg):
        held: hint  # type: ignore[valid-type]

    good = build(FrozenFrame(follow_table_translation=False))
    assert HeldCfg(held=good).held is good
    with pytest.raises(
        TypeError, match=r"FrozenFrame.follow_table_translation: expected .*bool.*got int 1"
    ):
        HeldCfg(held=build(FrozenFrame(follow_table_translation=1)))
