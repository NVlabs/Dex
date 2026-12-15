"""Construction-time validation of a ``NodeCfg``'s field values against their annotations.

``NodeCfg.__post_init__`` calls :func:`validate`, so every cfg is checked before any
subclass ``__post_init__`` (which calls ``super().__post_init__()`` first and keeps only
value checks: ranges, lengths, quaternions). A wrong value raises
``TypeError: Cls.field: expected <hint>, got <type> <value>``.

Rules:

- ``bool`` is never an ``int`` or a ``float``; an ``int`` is a ``float``. A numpy scalar
  passes only where Python's ``isinstance`` says so (``np.float64`` is a ``float``;
  ``np.float32``, ``np.int64`` and ``np.bool_`` are not).
- A list is not a tuple. ``tuple[X, ...]`` checks every item; ``tuple[X, Y]`` checks
  length and items. ``dict``/``list``/``set``/``Sequence`` check their items. A bare
  ``typing.List``/``Set``/``FrozenSet``/``Type`` names no item type and raises
  :class:`HintError` (write ``list[X]``, or plain ``list`` for any list).
- A ``TypedDict`` is checked by structure: a ``dict`` holding every required key, no
  undeclared key, and each value conforming to its key's annotation. A key's
  ``Required``/``NotRequired`` marker decides its requiredness even under postponed
  annotations, where ``__required_keys__`` ignores it.
- ``Literal`` members match by type and value (``True`` is not ``Literal[1]``).
- ``dataclasses.MISSING`` is a missing value whatever the hint.
- ``class_type`` is a ``ClassVar``, checked once per class: ``None`` (an abstract cfg)
  or a node class.
- Every subclass is itself ``@dataclass(kw_only=True)``: an undecorated subclass's new
  annotations would silently not be fields, so it is refused.
- A hint form this module cannot read (an unresolvable name, an unknown generic) raises
  :class:`HintError`; it is never skipped. Each field's hint is read whole, every union
  arm and item hint included, once per class before any value is checked — so an empty
  container or an earlier matching union arm cannot hide an unreadable part. A class, or
  ``type[X]``'s argument (each union arm of it on its own), is probed with the very
  ``isinstance``/``issubclass`` check values will meet: a parameterized generic or a
  Protocol that is not ``@runtime_checkable`` is refused there.

Nesting: a nested ``NodeCfg`` validated itself when it was constructed and is not walked
again. A nested dataclass record — the field value itself, or one inside any sequence
(text and bytes aside) or set, or a key or value of any mapping, at any depth — whose
every dataclass class is defined under :data:`OWN_MODULES` (the team's own frozen records)
is walked field by field; every other nested value — an Isaac Lab cfg among them, whose
hints name ``TYPE_CHECKING``-only types, and an own subclass of one, which inherits those
hints — is checked by ``isinstance`` against its hint alone. Hints and per-class verdicts are cached per class.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import types
import typing

try:  # only its Required/NotRequired/ReadOnly markers, which Python 3.10's typing lacks
    import typing_extensions
except ImportError:
    typing_extensions = None

# Records under these packages are walked field by field; any other nested value is
# checked by isinstance against its hint only.
OWN_MODULES = ("dextrah.", "dex_tensors.", "dex_rl.")

_MISSING_TYPE = type(dataclasses.MISSING)


def _markers(name: str) -> frozenset[object]:
    return frozenset(getattr(m, name) for m in (typing, typing_extensions) if hasattr(m, name))


_REQUIRED = _markers("Required")
_NOT_REQUIRED = _markers("NotRequired")
_READ_ONLY = _markers("ReadOnly")
_hints_cache: dict[type, dict[str, object]] = {}
_typeddict_cache: dict[type, tuple[dict[str, object], frozenset[str]]] = {}
_class_problems: dict[type, str | None] = {}


class HintError(TypeError):
    """An annotation the validator cannot read, or a cfg class it cannot validate."""


def _hints(cls: type) -> dict[str, object]:
    """Resolved annotations of ``cls``'s dataclass fields, each read whole by
    :func:`_check_hint`, cached per class."""
    hints = _hints_cache.get(cls)
    if hints is None:
        try:
            raw = typing.get_type_hints(cls)
        except Exception as exc:
            raise HintError(f"{cls.__qualname__}: unreadable annotations ({exc!r})") from exc
        hints = {f.name: raw[f.name] for f in dataclasses.fields(cls)}
        for name, hint in hints.items():
            try:
                _check_hint(hint, set())
            except HintError as exc:
                raise HintError(f"{cls.__qualname__}.{name}: {exc}") from None
        _hints_cache[cls] = hints
    return hints


def _typeddict_hints(td: type) -> tuple[dict[str, object], frozenset[str]]:
    """Resolved item annotations of a ``TypedDict`` and its required keys, cached per class.

    Requiredness follows the resolved ``Required``/``NotRequired`` markers. Under postponed
    annotations ``__required_keys__`` was computed while each marker was still a string — a
    ``total=False`` class's ``Required`` key is missing from it, a total class's
    ``NotRequired`` key present — so it is only the baseline for unmarked keys, which keep
    their declaring class's totality."""
    cached = _typeddict_cache.get(td)
    if cached is None:
        try:
            marked = typing.get_type_hints(td, include_extras=True)
            plain = typing.get_type_hints(td)
        except Exception as exc:
            raise HintError(f"{td.__qualname__}: unreadable annotations ({exc!r})") from exc
        required = set(td.__required_keys__)
        for key, hint in marked.items():
            marker = _unqualified(hint)[1]
            if marker in _REQUIRED:
                required.add(key)
            elif marker in _NOT_REQUIRED:
                required.discard(key)
        # Python 3.10's get_type_hints leaves typing_extensions' markers on the item hint.
        hints = {key: _unqualified(hint)[0] for key, hint in plain.items()}
        cached = _typeddict_cache[td] = (hints, frozenset(required))
    return cached


def _unqualified(hint: object) -> tuple[object, object]:
    """``hint`` without its outer ``Annotated`` and ``TypedDict`` item qualifiers, and the
    ``Required``/``NotRequired`` marker found among them (``None`` if neither)."""
    marker = None
    while True:
        origin = typing.get_origin(hint)
        if origin in _REQUIRED or origin in _NOT_REQUIRED:
            marker = origin
        elif origin is not typing.Annotated and origin not in _READ_ONLY:
            return hint, marker
        hint = typing.get_args(hint)[0]


def _class_problem(cls: type) -> str | None:
    """Once per cfg class: itself kw-only-decorated, ``class_type`` a ClassVar naming a
    node class or ``None``. Returns the problem, or ``None``."""
    if cls in _class_problems:
        return _class_problems[cls]
    from ._node import _NodeBase

    name = cls.__qualname__
    problem = None
    if "__dataclass_fields__" not in cls.__dict__:
        problem = (
            f"{name} is not itself decorated with @dataclass(kw_only=True); its new "
            "annotations would not be fields"
        )
    elif any(f.name == "class_type" for f in dataclasses.fields(cls)):
        problem = f"{name}.class_type is a field; it must stay the base's ClassVar"
    else:
        positional = [f.name for f in dataclasses.fields(cls) if not f.kw_only]
        if positional:
            problem = (
                f"{name}: fields {positional} are not keyword-only; use @dataclass(kw_only=True)"
            )
    if problem is None:
        value = cls.class_type
        if value is not None and not (isinstance(value, type) and issubclass(value, _NodeBase)):
            problem = f"{name}.class_type: expected None or a node class, got {_got(value)}"
    _class_problems[cls] = problem
    return problem


def _got(value: object) -> str:
    return f"{type(value).__qualname__} {value!r}"[:120]


def _hint_str(hint: object) -> str:
    if isinstance(hint, type) and not typing.get_args(hint):
        return hint.__qualname__
    return repr(hint).replace("typing.", "")


def _check_hint(hint: object, seen: set[int]) -> None:
    """Raise :class:`HintError` if :func:`conforms` cannot read any part of ``hint``: the
    same forms, read whole without a value, so no part is skipped by an empty container or
    a union arm matched first. ``seen`` stops a self-referencing ``TypedDict``."""
    if id(hint) in seen:
        return
    seen.add(id(hint))
    if hint is typing.Any or hint is object or hint is None or hint is type(None):
        return
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Literal, collections.abc.Callable) or hint is collections.abc.Callable:
        return
    if origin in (
        typing.Union,
        types.UnionType,
        tuple,
        dict,
        collections.abc.Mapping,
        collections.abc.Sequence,
    ):
        for arg in args:
            if arg is not Ellipsis and arg != ():  # tuple[X, ...]; tuple[()] before 3.11
                _check_hint(arg, seen)
        return
    if origin in (list, set, frozenset):
        if not args:
            raise HintError(f"bare {hint!r} names no item type; write {origin.__name__}[X]")
        _check_hint(args[0], seen)
        return
    if origin is type:
        if not args:
            raise HintError(f"bare {hint!r} names no class; write type[X]")
        # object may match an arm (it is Hashable), so each arm is probed on its own.
        union = typing.get_origin(args[0]) in (typing.Union, types.UnionType)
        for arm in typing.get_args(args[0]) if union else args[:1]:
            if arm is not typing.Any:
                _probe(issubclass, object, arm)
        return
    if typing.is_typeddict(hint):
        for item in _typeddict_hints(hint)[0].values():
            _check_hint(item, seen)
        return
    if origin is None and isinstance(hint, type):
        _probe(isinstance, None, hint)
        return
    raise HintError(f"unreadable hint form {hint!r}")


def _probe(check, operand: object, target: object) -> None:
    """Run the class check :func:`conforms` will run against the single class ``target``:
    a parameterized generic, or a Protocol not ``@runtime_checkable`` (or, for
    ``issubclass``, with data members), raises :class:`HintError` here instead of a bare
    ``TypeError`` once a value arrives. A union is never a target: an operand matching an
    earlier arm would stop the check before a later one."""
    try:
        check(operand, target)
    except TypeError as exc:
        raise HintError(f"{target!r} cannot be checked at runtime ({exc})") from None


def conforms(value: object, hint: object) -> bool:
    """Whether ``value`` satisfies ``hint`` under this module's rules. A cfg's hints have
    passed :func:`_check_hint` first; the forms refused here are the same."""
    if isinstance(value, _MISSING_TYPE):
        return False
    if hint is typing.Any or hint is object:
        return True
    if hint is None or hint is type(None):
        return value is None
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        return any(conforms(value, arm) for arm in args)
    if hint is bool:
        return type(value) is bool
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if origin is typing.Literal:
        return any(type(value) is type(a) and value == a for a in args)
    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(conforms(v, args[0]) for v in value)
        if hint is typing.Tuple:  # bare: any tuple
            return True
        if not args or args == ((),):  # tuple[()]: () from Python 3.11, ((),) before
            return value == ()
        return len(value) == len(args) and all(conforms(v, a) for v, a in zip(value, args))
    if origin in (list, set, frozenset):
        if not args:
            raise HintError(f"bare {hint!r} names no item type; write {origin.__name__}[X]")
        return isinstance(value, origin) and all(conforms(v, args[0]) for v in value)
    if origin in (dict, collections.abc.Mapping):
        if not isinstance(value, dict if origin is dict else collections.abc.Mapping):
            return False
        return not args or all(
            conforms(k, args[0]) and conforms(v, args[1]) for k, v in value.items()
        )
    if origin is collections.abc.Sequence or hint is collections.abc.Sequence:
        return (
            isinstance(value, collections.abc.Sequence)
            and not isinstance(value, str)
            and (not args or all(conforms(v, args[0]) for v in value))
        )
    if origin is type:
        if not args:
            raise HintError(f"bare {hint!r} names no class; write type[X]")
        return isinstance(value, type) and (args[0] is typing.Any or issubclass(value, args[0]))
    if origin is collections.abc.Callable or hint is collections.abc.Callable:
        return callable(value)
    if typing.is_typeddict(hint):
        if not isinstance(value, dict):
            return False
        items, required = _typeddict_hints(hint)
        return required <= value.keys() <= items.keys() and all(
            conforms(v, items[k]) for k, v in value.items()
        )
    if origin is None and isinstance(hint, type):
        return isinstance(value, hint)
    raise HintError(f"unreadable hint form {hint!r}")


def _records(value: object):
    """Dataclass instances inside a field value: the value itself, the items of any sequence
    (but ``str``/``bytes``/``bytearray``) or set, and every mapping's keys and values, at
    any depth — every container :func:`conforms` accepts."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        yield value
    elif isinstance(value, (collections.abc.Sequence, collections.abc.Set)) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        for item in value:
            yield from _records(item)
    elif isinstance(value, collections.abc.Mapping):
        for key, item in value.items():
            yield from _records(key)
            yield from _records(item)


def _own(cls: type) -> bool:
    """Whether every dataclass level of ``cls`` (itself and each decorated base) is defined
    under :data:`OWN_MODULES`; only such a record is walked."""
    return all(
        c.__module__.startswith(OWN_MODULES)
        for c in cls.__mro__
        if "__dataclass_fields__" in c.__dict__
    )


def _check(obj: object, path: str, seen: set[int]) -> list[str]:
    """``"<path><field>: expected <hint>, got <value>"`` for every non-conforming field of
    ``obj``, walking nested own records."""
    from ._node import NodeCfg

    problems = []
    for name, hint in _hints(type(obj)).items():
        value = getattr(obj, name)
        where = f"{path}{name}"
        try:
            ok = conforms(value, hint)
        except HintError as exc:
            raise HintError(f"{where}: {exc}") from None
        if isinstance(value, _MISSING_TYPE):
            problems.append(
                f"{where}: expected {_hint_str(hint)}, got missing (dataclasses.MISSING)"
            )
        elif not ok:
            problems.append(f"{where}: expected {_hint_str(hint)}, got {_got(value)}")
        else:
            for record in _records(value):
                if id(record) in seen or isinstance(record, NodeCfg) or not _own(type(record)):
                    continue
                seen.add(id(record))
                problems += _check(record, f"{where}.{type(record).__name__}.", seen)
    return problems


def validate(cfg: object) -> None:
    """Raise ``TypeError`` naming class, field, hint and value for every field of ``cfg``
    that does not conform to its annotation (all of them, ``"; "``-joined)."""
    cls = type(cfg)
    problem = _class_problem(cls)
    if problem is not None:
        raise HintError(problem)
    problems = _check(cfg, f"{cls.__qualname__}.", {id(cfg)})
    if problems:
        raise TypeError("; ".join(problems))
