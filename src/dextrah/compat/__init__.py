"""Configclass shim for Kit-free deployment and tests without Isaac Lab.

On training machines with full Isaac Lab installed, uses the real implementation.
On machines without Isaac Lab, falls back to a
vendored standalone copy that has no Isaac Sim / pxr / warp dependencies.
"""

try:
    from isaaclab.utils.configclass import configclass
    from isaaclab.utils.dict import class_to_dict
    from isaaclab.utils.string import string_to_callable
except ImportError:
    from dextrah.compat._configclass import class_to_dict, configclass, string_to_callable

__all__ = ["class_to_dict", "configclass", "string_to_callable"]
