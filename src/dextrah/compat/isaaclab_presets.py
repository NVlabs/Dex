"""Task preset compatibility, imported only when an environment needs presets."""

import warnings
from collections import deque
from collections.abc import Mapping

try:
    from isaaclab_tasks.utils import PresetCfg  # noqa: F401
    from isaaclab_tasks.utils.presets import MultiBackendRendererCfg  # noqa: F401
except ImportError:
    # the stub holders subclass like the real ones — the Kit-free resolver
    # finds presets by isinstance and reads a holder's alternatives as fields
    from dextrah.compat._isaaclab_stubs import (  # noqa: F401
        MultiBackendRendererCfg,
        PresetCfg,
    )

# Isaac Lab's deprecated-to-canonical preset names, which a recorded run may still carry
# (``renderer=ovrtx_renderer``). The Kit-free resolver maps them exactly as the
# native one does; parity tests exercise each alias through the native resolver.
LEGACY_PRESET_ALIASES = {
    "newton": "newton_mjwarp",
    "kamino": "newton_kamino",
    "ovrtx_renderer": "ovrtx",
    "isaacsim_rtx_renderer": "isaacsim_rtx",
    "newton_renderer": "newton_warp",
}


def _preset_alternatives(preset):
    """A preset holder's alternatives, class-level values over instance-level — the native
    resolver's rule, since task modules reassign alternatives on the class after instances
    exist. Public, non-callable attributes only."""
    alternatives = {}
    for cls in reversed(type(preset).__mro__):
        for name, value in vars(cls).items():
            if name.startswith("_") or value is None or callable(value):
                continue
            if isinstance(value, property):
                continue
            alternatives[name] = value
    for name, value in vars(preset).items():
        if not name.startswith("_") and name not in alternatives:
            alternatives[name] = value
    return alternatives


def _walkable(obj) -> bool:
    return isinstance(obj, (Mapping, list)) or hasattr(obj, "__dict__")


def _items(obj):
    if isinstance(obj, Mapping):
        return obj.items()
    if isinstance(obj, list):
        return enumerate(obj)
    return [(name, value) for name, value in vars(obj).items() if not name.startswith("_")]


def _collect_preset_names(cfg):
    """Every preset name declared anywhere in the cfg tree: the Kit-free counterpart of
    isaaclab_tasks' ``collect_presets``, names only — each holder's alternatives, recursing
    into every alternative, chosen or not, for the holders nested inside it."""
    names = set()
    visited = set()
    stack = [cfg]
    while stack:
        obj = stack.pop()
        if id(obj) in visited:
            continue
        visited.add(id(obj))
        if isinstance(obj, PresetCfg):
            alternatives = _preset_alternatives(obj)
            names.update(alternatives)
            stack.extend(alternatives.values())
        elif _walkable(obj):
            stack.extend(value for _, value in _items(obj))
    return names


def _resolve_active_presets_kit_free(
    cfg,
    selected=(),
    explicit=None,
    *,
    strict_explicit=True,
    consumed_selected=None,
    on_selected=None,
    consumed_explicit=None,
):
    """Kit-free stand-in for isaaclab_tasks' active-tree preset resolver, same selection
    order at every ``PresetCfg`` on the active tree: an explicit ``<path>=<name>`` selection
    chooses the alternative (a name the holder does not declare is refused by name), else the
    first global name in ``selected`` the holder declares (two globals naming different
    alternatives conflict), else ``default``. Only the chosen alternative is walked further.
    ``consumed_explicit`` / ``consumed_selected`` receive the keys and names that selected a
    preset, so a caller can tell selectors from scalar overrides; ``strict_explicit`` refuses
    an explicit key that hit no preset. Legacy preset names map where the native resolver
    maps them — the explicit
    name before its lookup (the refusal carries the rename hint when the canonical name is
    undeclared too) and every global — with the same FutureWarning. A global selector that
    no holder anywhere in the tree declares is refused by name here — the check Isaac Lab's
    hydra entry point makes against the whole preset table (inactive alternatives included)
    before resolving; a global that applies only to a branch the walk did not choose is
    inert, as natively. ``on_selected`` receives each chosen global name and value;
    typed-selector classification remains the caller's responsibility."""
    explicit = {} if explicit is None else explicit
    consumed_explicit = set() if consumed_explicit is None else consumed_explicit
    consumed = set() if consumed_selected is None else consumed_selected
    aliases = LEGACY_PRESET_ALIASES
    # the whole-tree table is read before the walk replaces holders with their choices
    known_names = _collect_preset_names(cfg) if selected else set()

    def normalize(name, alternatives):
        # the native rule: map a deprecated name only when the holder declares the
        # replacement and not the deprecated spelling itself (a holder reusing the old
        # spelling as a real alternative shadows the alias)
        replacement = aliases.get(name)
        if replacement is None or replacement not in alternatives or name in alternatives:
            return name
        warnings.warn(
            f"Preset '{name}' is deprecated. Use '{replacement}' instead.",
            FutureWarning,
            stacklevel=3,
        )
        return replacement

    def pick(preset, path):
        alternatives = _preset_alternatives(preset)
        if path in explicit:
            name = normalize(explicit[path], alternatives)
            if name not in alternatives:
                hint = ""
                if name in aliases:
                    hint = (
                        f" '{name}' was renamed to '{aliases[name]}'; this path does not "
                        f"declare '{aliases[name]}' either."
                    )
                raise ValueError(
                    f"Unknown preset '{name}' for {path}. Available: {list(alternatives)}.{hint}"
                )
            return alternatives[name]
        match_name = None
        match_value = None
        for raw_name in selected:
            name = normalize(raw_name, alternatives)
            if name not in alternatives or name == match_name:
                continue
            value = alternatives[name]
            consumed.add(raw_name)
            consumed.add(name)
            if on_selected is not None:
                on_selected(raw_name, value)
                if name != raw_name:
                    on_selected(name, value)
            if match_name is not None and match_value is not value and match_value != value:
                raise ValueError(
                    f"Conflicting global presets: '{match_name}' and '{name}' both define "
                    f"preset for '{path}'"
                )
            match_name, match_value = name, value
        if match_name is not None:
            return match_value
        if "default" in alternatives:
            return alternatives["default"]
        raise ValueError(
            f"PresetCfg {type(preset).__name__} at '{path}' has no 'default' field and none "
            f"of the selected presets {tuple(selected)} match its fields {set(alternatives)}."
        )

    def resolve_chain(preset, path):
        seen = set()
        value = preset
        while isinstance(value, PresetCfg):
            if id(value) in seen:
                raise ValueError(
                    f"Cyclic PresetCfg chain detected at '{path}': {type(value).__name__} "
                    f"was already visited."
                )
            seen.add(id(value))
            value = pick(value, path)
        return value

    if isinstance(cfg, PresetCfg):
        if "" in explicit:
            consumed_explicit.add("")
        cfg = resolve_chain(cfg, "")
    queue = deque([("", cfg)])
    visited = set()
    while queue:
        path, obj = queue.popleft()
        if not _walkable(obj) or id(obj) in visited:
            continue
        visited.add(id(obj))
        for key, value in list(_items(obj)):
            child_path = f"{path}.{key}" if path else str(key)
            if isinstance(value, PresetCfg):
                if child_path in explicit:
                    consumed_explicit.add(child_path)
                resolved = resolve_chain(value, child_path)
                if isinstance(obj, list):
                    obj[int(key)] = resolved
                elif isinstance(obj, Mapping):
                    obj[key] = resolved
                else:
                    setattr(obj, key, resolved)
                queue.append((child_path, resolved))
            else:
                queue.append((child_path, value))
    missing = sorted(set(explicit) - consumed_explicit)
    if strict_explicit and missing:
        raise ValueError(f"Unknown or inactive preset group(s): {', '.join(missing)}")
    unconsumed = [name for name in selected if name not in consumed]
    unknown = sorted({normalize(name, known_names) for name in unconsumed} - known_names)
    if unknown:
        lines = [f"Unknown preset(s): {', '.join(unknown)}"]
        for legacy in unknown:
            if legacy in aliases:
                lines.append(
                    f"  '{legacy}' was renamed to '{aliases[legacy]}'; this task does not "
                    f"declare '{aliases[legacy]}' either."
                )
        raise ValueError("\n".join(lines))
    return cfg


def _resolve_presets_kit_free(cfg, selected=()):
    """Kit-free stand-in for isaaclab_tasks' ``resolve_presets``: every ``PresetCfg`` in the
    cfg tree becomes its selected (or ``default``) alternative, in place; the real
    implementation is preferred whenever isaaclab_tasks imports (see the guard below)."""
    return _resolve_active_presets_kit_free(cfg, tuple(selected), {}, strict_explicit=False)


# resolve_presets gets its OWN guard: it lives in isaaclab_tasks.utils.hydra,
# which additionally requires hydra-core/omegaconf — a host can have the cfg
# classes above without the hydra extras, and one failing import must not
# downgrade the others to stubs.
try:
    from isaaclab_tasks.utils.hydra import resolve_presets  # noqa: F401
except ImportError:
    resolve_presets = _resolve_presets_kit_free

# The active-tree resolver and type registry bind together: a host can have
# cfg classes without the hydra extras. Native public task composition reloads a
# registry task; deployment owns its fresh config instance, so the pinned
# active-tree resolver is the integration point.
try:
    from isaaclab_tasks.utils.hydra import PresetTarget
    from isaaclab_tasks.utils.hydra import _resolve_active_presets as resolve_active_presets

    HAS_NATIVE_PRESET_RESOLVER = True
except ImportError:
    HAS_NATIVE_PRESET_RESOLVER = False
    resolve_active_presets = _resolve_active_presets_kit_free

    class PresetTarget:
        """Annotation stand-in when Isaac Lab's typed-selector registry is unavailable."""
