"""Batched reset-time updates to IsaacLab's detached OVRTX scene.

PIN-SENSITIVE: IsaacLab 1e520e9 borrows the native renderer and optional
ovstage from its backend registry. The renderer still owns the write ordinal.
Only this adapter accesses those handles; writes use the pinned SDK APIs.
"""

from __future__ import annotations

import os
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from pxr import Gf, Sdf, Usd

if TYPE_CHECKING:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

VisualValue = bool | float | str | Sdf.AssetPath | Gf.Vec2f | Gf.Vec3f | Gf.Vec3d | Gf.Quatd


class OVRTXSceneUpdates:
    """Collect the existing sampler's authored values and publish before rendering."""

    def __init__(self, renderer: OVRTXRenderer) -> None:
        required = (
            "_use_ovstage",
            "backend",
            "_initialized_scene",
        )
        if any(not hasattr(renderer, name) for name in required):
            raise RuntimeError(
                "OVRTX scene updates require the pinned IsaacLab renderer interface."
            )
        if not renderer._initialized_scene:
            raise RuntimeError("OVRTX randomization requires an initialized renderer scene.")
        if not hasattr(renderer.backend, "renderer"):
            raise RuntimeError("OVRTX scene updates require the pinned IsaacLab backend interface.")
        if renderer._use_ovstage and (
            not hasattr(renderer, "_current_ordinal")
            or any(not hasattr(renderer.backend, name) for name in ("stage", "paths"))
        ):
            raise RuntimeError("OVRTX scene updates require the pinned IsaacLab ovstage interface.")
        # Asset-column representations change across SDK releases. A shape-
        # compatible write can silently create a non-asset column on newer SDKs.
        for package, expected in (("ovrtx", "0.5.0.377615"), ("ovstage", "0.2.0.377349")):
            installed = version(package)
            if installed != expected:
                raise RuntimeError(
                    f"OVRTX randomization requires {package}=={expected}; found {installed}. "
                    "Install the pinned IsaacLab ov[ovrtx] extra."
                )
        import ovstage

        self._renderer = renderer
        # The pinned SDK shares one refcounted dictionary across live OVStage
        # and OVRTX instances. Tokens outlive this handle while the native scene
        # remains alive in the simulation backend registry.
        # This empty dictionary backing stage is never attached to the renderer;
        # it does not move camera/body updates onto the external ovstage path.
        self._paths = renderer.backend.paths if renderer._use_ovstage else ovstage.PathDictionary()
        self._pending: dict[tuple[str, str], dict[str, VisualValue]] = {}
        self._transforms: dict[str, Usd.Prim] = {}

    @property
    def _ordinal(self) -> int | None:
        return self._renderer._current_ordinal if self._renderer._use_ovstage else None

    def close(self) -> None:
        """Release this handle; the live native backend retains shared token IDs."""
        if not self._renderer._use_ovstage:
            self._paths.destroy()

    def record(self, attribute: Usd.Attribute, value: VisualValue) -> None:
        """Record exactly the sampler's value without drawing any random numbers."""
        name = attribute.GetName()
        prim = attribute.GetPrim()
        path = str(prim.GetPath())
        if name.startswith("xformOp:"):
            self._transforms[path] = prim
            return
        kind = str(attribute.GetTypeName())
        self._pending.setdefault((name, kind), {})[path] = value

    def flush(self) -> None:
        """Publish reset edits without waiting for newly selected textures to load."""
        if not self._pending and not self._transforms:
            return

        import ovstage
        from pxr import UsdGeom

        paths, ordinal = self._paths, self._ordinal
        dtypes = {
            "float": np.float32,
            "float2": np.float32,
            "float3": np.float32,
            "color3f": np.float32,
            "double": np.float64,
            "double3": np.float64,
            "bool": np.bool_,
        }
        for (name, kind), updates in self._pending.items():
            values = list(updates.values())
            semantic = ovstage.AttributeSemantic.NONE
            if kind == "asset":
                # OVStage 0.2 represents assets as authored/resolved token pairs.
                # The direct OVRTX API infers this existing asset column from
                # its uint64x2 layout; it has no asset semantic enum.
                # The sampler selects local files. Resolve relative glob results
                # against the same working directory; empty paths clear textures.
                asset_paths = [
                    value.path if isinstance(value, Sdf.AssetPath) else str(value)
                    for value in values
                ]
                semantic = ovstage.AttributeSemantic.ASSET_PATH_ID
                tensor = np.asarray(
                    [
                        (
                            paths.intern_token(path) if path else 0,
                            paths.intern_token(os.path.abspath(path)) if path else 0,
                        )
                        for path in asset_paths
                    ],
                    dtype=np.uint64,
                )
            elif kind == "token":
                tensor = np.asarray(
                    [paths.intern_token(str(value)) for value in values], dtype=np.uint64
                )
                semantic = ovstage.AttributeSemantic.TOKEN_ID
            elif kind in dtypes:
                tensor = np.asarray(values, dtype=dtypes[kind])
            else:
                raise TypeError(
                    f"OVRTX randomization cannot publish {name!r} with USD type {kind!r}."
                )
            self._write(tuple(updates), name, tensor, ordinal, semantic)
        if self._transforms:
            # ovstage consumes local omni:xform matrices, not changed USD xformOp
            # opinions. Parent environment transforms remain owned by IsaacLab.
            # Publish all selected lights together to avoid a native query and
            # blocking write for each environment during a reset.
            matrices = np.asarray(
                [
                    UsdGeom.Xformable(prim).GetLocalTransformation()
                    for prim in self._transforms.values()
                ],
                dtype=np.float64,
            )
            self._write(
                tuple(self._transforms),
                "omni:xform",
                matrices,
                ordinal,
                ovstage.AttributeSemantic.MATRIX,
            )
        self._pending.clear()
        self._transforms.clear()

    def _write(
        self,
        prim_paths: tuple[str, ...],
        name: str,
        tensor: np.ndarray,
        ordinal: int | None,
        semantic: int,
    ) -> None:
        if not self._renderer._use_ovstage:
            import ovstage
            from ovrtx import Semantic

            semantic = {
                ovstage.AttributeSemantic.NONE: Semantic.NONE,
                ovstage.AttributeSemantic.ASSET_PATH_ID: Semantic.NONE,
                ovstage.AttributeSemantic.MATRIX: Semantic.XFORM_MAT4x4,
                ovstage.AttributeSemantic.TOKEN_ID: Semantic.TOKEN_ID,
            }[semantic]
            renderer = self._renderer.backend.renderer
            # CPU reset buffers use the SDK's synchronous default. Steady camera
            # and body updates remain on IsaacLab's persistent CUDA bindings.
            renderer.write_attribute(
                prim_paths=list(prim_paths),
                attribute_name=name,
                tensor=tensor,
                semantic=semantic,
            )
            return
        stage, paths = self._renderer.backend.stage, self._paths
        path_list = paths.create_path_list_from_strings(list(prim_paths))
        try:
            with stage.query_from_path_list(path_list) as query:
                stage.write_attribute(
                    query,
                    name,
                    ordinal=ordinal,
                    tensors=tensor,
                    is_array=False,
                    semantic=semantic,
                ).wait()
        finally:
            paths.destroy_path_list(path_list)
