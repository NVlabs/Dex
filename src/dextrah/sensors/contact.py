"""Contact sensor body-pattern expansion and USD rigid-body filter paths."""

import re


def expand_body_pattern(body_name: str) -> list[str]:
    """Expand simple alternation groups such as ``foo_(A|B)``."""
    match = re.search(r"\(([^()]*\|[^()]*)\)", body_name)
    if match is None:
        return [body_name]
    prefix = body_name[: match.start()]
    suffix = body_name[match.end() :]
    expanded = []
    for option in match.group(1).split("|"):
        for tail in expand_body_pattern(suffix):
            expanded.append(prefix + option + tail)
    return expanded


def resolve_rigid_body_filter_paths_from_usd(
    usd_path: str,
    target_prim_path: str,
) -> list[str]:
    """Resolve exact contact-filter paths from a configured USD asset.

    Isaac Lab spawns the USD's default prim at ``target_prim_path``. Preserve
    each rigid body's path relative to that default prim so nested body paths
    remain valid when the asset changes.

    Args:
        usd_path: USD asset selected by the articulation spawn config.
        target_prim_path: Stage path where Isaac Lab spawns the default prim.

    Returns:
        Exact target-stage paths for every USD rigid body.

    Raises:
        ValueError: If the target path, default prim, or rigid-body inventory is
            invalid.
        pxr.Tf.ErrorException: If ``usd_path`` cannot be opened (raised by
            ``Usd.Stage.Open``, naming the layer).
    """
    from pxr import Usd, UsdPhysics

    target_root = target_prim_path.rstrip("/")
    if not target_root.startswith("/"):
        raise ValueError(
            "resolve_rigid_body_filter_paths_from_usd: target_prim_path must "
            f"be absolute, got {target_prim_path!r}"
        )

    stage = Usd.Stage.Open(usd_path)
    source_root = stage.GetDefaultPrim()
    if not source_root.IsValid():
        raise ValueError(
            f"resolve_rigid_body_filter_paths_from_usd: USD has no valid default prim: {usd_path!r}"
        )

    filter_paths = []
    for prim in Usd.PrimRange(source_root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        relative_path = prim.GetPath().MakeRelativePath(source_root.GetPath()).pathString
        if relative_path == ".":
            filter_paths.append(target_root)
        else:
            filter_paths.append(f"{target_root}/{relative_path}")

    if not filter_paths:
        raise ValueError(
            "resolve_rigid_body_filter_paths_from_usd: no rigid bodies found "
            f"under default prim {source_root.GetPath()} in {usd_path!r}"
        )
    return filter_paths
