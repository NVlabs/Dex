# Vendored from IsaacLab (BSD-3-Clause) for deployment without Isaac Sim.
# Source: isaaclab/utils/configclass.py + inlined deps from dict.py, string.py
#
# This file is self-contained — no isaaclab, pxr, or warp imports.

from __future__ import annotations

import ast
import importlib
import inspect
import re
import types
from collections.abc import Callable
from copy import deepcopy
from dataclasses import MISSING, Field, dataclass, field, replace
from typing import Any, ClassVar

import torch

# ============================================================================
# Inlined from isaaclab/utils/string.py (only what configclass needs)
# ============================================================================


def callable_to_string(value: Callable) -> str:
    if not callable(value):
        raise ValueError(f"The input argument is not callable: {value}.")
    if value.__name__ == "<lambda>":
        lambda_line = (
            inspect.getsourcelines(value)[0][0].strip().split("lambda")[1].strip().split(",")[0]
        )
        lambda_line = re.sub(r"#.*$", "", lambda_line).rstrip()
        return f"lambda {lambda_line}"
    else:
        return f"{value.__module__}:{value.__name__}"


def _is_lambda_expression(name: str) -> bool:
    try:
        return isinstance(ast.parse(name).body[0], ast.Expr) and isinstance(
            ast.parse(name).body[0].value, ast.Lambda
        )
    except SyntaxError:
        return False


def string_to_callable(name: str) -> Callable:
    try:
        if _is_lambda_expression(name):
            callable_object = eval(name)
        else:
            mod_name, attr_name = name.split(":")
            mod = importlib.import_module(mod_name)
            callable_object = getattr(mod, attr_name)
        if callable(callable_object):
            return callable_object
        else:
            raise AttributeError(f"The imported object is not callable: '{name}'")
    except (ValueError, ModuleNotFoundError) as e:
        raise ValueError(
            f"Could not resolve the input string '{name}' into callable object."
            f" The format of input should be 'module:attribute_name'.\n"
            f"Received the error:\n {e}."
        )


def string_to_slice(s: str):
    match = re.match(r"slice\((.*),(.*),(.*)\)", s)
    if not match:
        raise ValueError(f"Invalid slice string format: {s}")
    start_str, stop_str, step_str = match.groups()
    start = None if start_str == "None" else int(start_str)
    stop = None if stop_str == "None" else int(stop_str)
    step = None if step_str == "None" else int(step_str)
    return slice(start, stop, step)


# ============================================================================
# Inlined from isaaclab/utils/dict.py (only class_to_dict, update_class_from_dict)
# ============================================================================


def class_to_dict(obj: object) -> dict[str, Any]:
    if not hasattr(obj, "__class__"):
        raise ValueError(f"Expected a class instance. Received: {type(obj)}.")
    if isinstance(obj, dict):
        obj_dict = obj
    elif isinstance(obj, torch.Tensor):
        return obj
    elif hasattr(obj, "__dict__"):
        obj_dict = obj.__dict__
    else:
        return obj

    data = dict()
    for key, value in obj_dict.items():
        if key.startswith("__"):
            continue
        if callable(value):
            data[key] = callable_to_string(value)
        elif hasattr(value, "__dict__") or isinstance(value, dict):
            data[key] = class_to_dict(value)
        elif isinstance(value, (list, tuple)):
            data[key] = type(value)([class_to_dict(v) for v in value])
        else:
            data[key] = value
    return data


def update_class_from_dict(obj, data: dict[str, Any], _ns: str = "") -> None:
    from collections.abc import Iterable, Mapping, Sized

    for key, value in data.items():
        key_ns = _ns + "/" + key
        if hasattr(obj, key) or (isinstance(obj, dict) and key in obj):
            obj_mem = obj[key] if isinstance(obj, dict) else getattr(obj, key)
            if isinstance(value, Mapping):
                update_class_from_dict(obj_mem, value, _ns=key_ns)
                continue
            if isinstance(value, Iterable) and not isinstance(value, str):
                if all(not isinstance(el, Mapping) for el in value):
                    out_val = tuple(value) if isinstance(obj_mem, tuple) else value
                    if isinstance(obj, dict):
                        obj[key] = out_val
                    else:
                        setattr(obj, key, out_val)
                    continue
                if obj_mem is None:
                    raise ValueError(
                        f"[Config]: Cannot merge list under namespace: {key_ns} because the existing value is None."
                    )
                if (
                    isinstance(obj_mem, Sized)
                    and isinstance(value, Sized)
                    and len(obj_mem) != len(value)
                ):
                    raise ValueError(
                        f"[Config]: Incorrect length under namespace: {key_ns}."
                        f" Expected: {len(obj_mem)}, Received: {len(value)}."
                    )
                if isinstance(obj_mem, tuple):
                    value = tuple(value)
                else:
                    set_obj = True
                    for i in range(len(obj_mem)):
                        if isinstance(value[i], Mapping):
                            update_class_from_dict(obj_mem[i], value[i], _ns=key_ns)
                            set_obj = False
                    if not set_obj:
                        continue
            elif callable(obj_mem):
                value = string_to_callable(value)
            elif value is None or isinstance(value, type(obj_mem)):
                pass
            else:
                raise ValueError(
                    f"[Config]: Incorrect type under namespace: {key_ns}."
                    f" Expected: {type(obj_mem)}, Received: {type(value)}."
                )
            if isinstance(obj, dict):
                obj[key] = value
            else:
                setattr(obj, key, value)
        else:
            raise KeyError(f"[Config]: Key not found under namespace: {key_ns}.")


# ============================================================================
# configclass (from isaaclab/utils/configclass.py)
# ============================================================================

_CONFIGCLASS_METHODS = ["to_dict", "from_dict", "replace", "copy", "validate"]


def __dataclass_transform__():
    return lambda a: a


@__dataclass_transform__()
def configclass(cls, **kwargs):
    _add_annotation_types(cls)
    _process_mutable_types(cls)
    if hasattr(cls, "__post_init__"):
        setattr(cls, "__post_init__", _combined_function(cls.__post_init__, _custom_post_init))
    else:
        setattr(cls, "__post_init__", _custom_post_init)
    setattr(cls, "to_dict", _class_to_dict)
    setattr(cls, "from_dict", _update_class_from_dict)
    setattr(cls, "replace", _replace_class_with_kwargs)
    setattr(cls, "copy", _copy_class)
    setattr(cls, "validate", _validate)
    cls = dataclass(cls, **kwargs)
    return cls


def _class_to_dict(obj: object) -> dict[str, Any]:
    return class_to_dict(obj)


def _update_class_from_dict(obj, data: dict[str, Any]) -> None:
    update_class_from_dict(obj, data, _ns="")


def _replace_class_with_kwargs(obj: object, **kwargs) -> object:
    return replace(obj, **kwargs)


def _copy_class(obj: object) -> object:
    return replace(obj)


def _add_annotation_types(cls):
    hints = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        ann = base.__dict__.get("__annotations__", {})
        hints.update(ann)
        for key in base.__dict__:
            value = getattr(base, key)
            if _skippable_class_member(key, value, hints):
                continue
            if not isinstance(value, type):
                if key not in hints:
                    if value is MISSING:
                        raise TypeError(
                            f"Missing type annotation for '{key}' in class '{cls.__name__}'."
                            " Please add a type annotation or set a default value."
                        )
                    hints[key] = type(value)
            elif key != value.__name__:
                hints[key] = f"type[{value.__name__}]"
    cls.__annotations__ = cls.__dict__.get("__annotations__", {})
    cls.__annotations__ = hints


def _validate(obj: object, prefix: str = "") -> list[str]:
    missing_fields = []
    if type(obj).__name__ == "MeshConverterCfg":
        return missing_fields
    if type(obj) is type(MISSING):
        missing_fields.append(prefix)
        return missing_fields
    elif isinstance(obj, (list, tuple)):
        for index, item in enumerate(obj):
            current_path = f"{prefix}[{index}]"
            missing_fields.extend(_validate(item, prefix=current_path))
        return missing_fields
    elif isinstance(obj, dict):
        if any(not isinstance(key, str) for key in obj.keys()):
            obj_dict = {str(key): value for key, value in obj.items()}
        else:
            obj_dict = obj
    elif hasattr(obj, "__dict__"):
        obj_dict = obj.__dict__
    else:
        return missing_fields

    for key, value in obj_dict.items():
        if key.startswith("__"):
            continue
        current_path = f"{prefix}.{key}" if prefix else key
        missing_fields.extend(_validate(value, prefix=current_path))

    if prefix == "" and missing_fields:
        formatted_message = "\n".join(f"  - {field}" for field in missing_fields)
        raise TypeError(
            f"Missing values detected in object {obj.__class__.__name__} for the following"
            f" fields:\n{formatted_message}\n"
        )
    return missing_fields


def _process_mutable_types(cls):
    ann = cls.__dict__.get("__annotations__", {})
    class_members = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        for key in base.__dict__:
            f = getattr(base, key)
            if _skippable_class_member(key, f):
                continue
            if not isinstance(f, type) or key in ann:
                class_members[key] = f
        for key, f in base.__dict__.get("__dataclass_fields__", {}).items():
            if not isinstance(f, type):
                class_members[key] = f

    if len(class_members) != len(ann):
        raise ValueError(
            f"In class '{cls.__name__}', number of annotations ({len(ann)}) does not match number of class members"
            f" ({len(class_members)}). Please check that all class members have type annotations and/or a default"
            " value. If you don't want to specify a default value, please use the literal `dataclasses.MISSING`."
        )
    for key in ann:
        value = class_members.get(key, MISSING)
        origin = getattr(ann[key], "__origin__", None)
        if origin is ClassVar:
            continue
        if isinstance(value, Field):
            setattr(cls, key, value)
        elif not isinstance(value, type):
            value = field(default_factory=_return_f(value))
            setattr(cls, key, value)


def _custom_post_init(obj):
    for key in dir(obj):
        if key.startswith("__"):
            continue
        value = getattr(obj, key)
        ann = obj.__class__.__dict__.get(key)
        if not callable(value) and not isinstance(ann, property):
            setattr(obj, key, deepcopy(value))


def _combined_function(f1: Callable, f2: Callable) -> Callable:
    def _combined(*args, **kwargs):
        f1(*args, **kwargs)
        f2(*args, **kwargs)

    return _combined


def _skippable_class_member(key: str, value: Any, hints: dict | None = None) -> bool:
    if key.startswith("__"):
        return True
    if key in _CONFIGCLASS_METHODS:
        return True
    if hints is not None and key in hints:
        return True
    if callable(value):
        if isinstance(value, types.MethodType):
            return True
        if "CollisionAPI" in value.__name__:
            return False
        signature = inspect.signature(value)
        if "self" in signature.parameters or "cls" in signature.parameters:
            return True
    if isinstance(value, property):
        return True
    return False


def _return_f(f: Any) -> Callable[[], Any]:
    def _wrap():
        if isinstance(f, Field):
            if f.default_factory is MISSING:
                return deepcopy(f.default)
            else:
                return f.default_factory
        else:
            return deepcopy(f)

    return _wrap
