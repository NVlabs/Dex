"""Batched reset-time updates to IsaacLab's detached OVRTX scene.

PIN-SENSITIVE: IsaacLab 3.1 keeps the native renderer in its backend registry,
rendering either the renderer's own copy of the scene or an attached ovstage.
Only this adapter accesses that handle; it writes to the renderer's own copy
through the pinned SDK APIs and refuses the attached stage.
"""

from __future__ import annotations

import contextlib
import os
from importlib.metadata import version
from typing import TYPE_CHECKING

import numpy as np
from pxr import Gf, Sdf, Usd

if TYPE_CHECKING:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

VisualValue = (
    bool | float | str | Sdf.AssetPath | Gf.Vec2f | Gf.Vec3f | Gf.Vec3d | Gf.Quatf | Gf.Quatd
)


class OVRTXSceneUpdates:
    """Collect the existing sampler's authored values and publish before rendering."""

    def __init__(self, renderer: OVRTXRenderer) -> None:
        required = ("backend", "_initialized_scene")
        if any(not hasattr(renderer, name) for name in required):
            raise RuntimeError(
                "OVRTX scene updates require the pinned IsaacLab renderer interface."
            )
        if not renderer._initialized_scene:
            raise RuntimeError("OVRTX randomization requires an initialized renderer scene.")
        if not hasattr(renderer.backend, "renderer") or not hasattr(renderer.backend, "cfg"):
            raise RuntimeError("OVRTX scene updates require the pinned IsaacLab backend interface.")
        if renderer.backend.cfg.use_ovstage:
            # An attached stage types a light's colour as a vector column while a
            # shader's is a colour column, and a write without the column's own
            # role turns the light off. Only the renderer's own scene is qualified.
            raise RuntimeError(
                "OVRTX randomization publishes to the renderer's own scene, not to an attached "
                "ovstage. Unset ISAAC_LAB_OVRTX_USE_OVSTAGE and ISAAC_LAB_SHARE_OVSTAGE."
            )
        # Asset-column representations change across SDK releases. A shape-
        # compatible write can silently create a non-asset column on newer SDKs.
        for package, expected in (("ovrtx", "0.7.0.1794596436"), ("ovstage", "0.4.0.1794520352")):
            installed = version(package)
            if installed != expected:
                raise RuntimeError(
                    f"OVRTX randomization requires {package}=={expected}; found {installed}. "
                    "Install the pinned IsaacLab ov[ovrtx] extra."
                )
        import ovstage
        from isaaclab_ov.stage import create_ovstage

        self._renderer = renderer
        self._pending: dict[tuple[str, str], dict[str, VisualValue]] = {}
        self._transforms: dict[str, Usd.Prim] = {}
        # The renderer takes an asset as a pair of token IDs, and tokens are
        # interned through a path dictionary, which belongs to a stage. This
        # stage stays empty and is never attached to the renderer; it does not
        # move camera/body updates onto the external ovstage path. The SDK
        # headers call a token ID dictionary-local, but on the builds checked
        # above the renderer resolves IDs from this dictionary to the interned
        # strings: tests/ovrtx_detached_scene_smoke.py renders the selected
        # texture files through exactly this route.
        # The stack releases the stage if the dictionary fails to build; on
        # success close() owns both and releases the dictionary first.
        with contextlib.ExitStack() as resources:
            token_stage = resources.enter_context(create_ovstage("dextrah.ovrtx.tokens"))
            self._paths = resources.enter_context(ovstage.PathDictionary(token_stage))
            self._resources = resources.pop_all()

    def close(self) -> None:
        """Release the token dictionary; the live native scene retains its token IDs."""
        self._resources.close()

    def set_render_product_setting(self, name: str, value: float) -> None:
        """Write one float setting on every camera's render product, at once.

        Raises:
            RuntimeError: The scene holds no render product.
        """
        import ovrtx

        products = tuple(
            self._renderer.backend.renderer.query_prims(
                require_all=[(ovrtx.FilterKind.PRIM_TYPE, "RenderProduct")]
            )
        )
        if not products:
            raise RuntimeError("OVRTX has no render product; initialize the cameras first.")
        self._write(
            products, name, np.full(len(products), value, dtype=np.float32), ovrtx.Semantic.NONE
        )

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

        from ovrtx import Semantic
        from pxr import UsdGeom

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
            semantic = Semantic.NONE
            if kind == "asset":
                # An asset is an authored/resolved token pair. The renderer
                # infers this existing asset column from its uint64x2 layout;
                # it has no asset semantic enum.
                # The sampler selects local files. Resolve relative glob results
                # against the same working directory; empty paths clear textures.
                pairs = []
                for value in values:
                    authored = value.path if isinstance(value, Sdf.AssetPath) else str(value)
                    resolved = os.path.abspath(authored) if authored else ""
                    pairs.append(
                        (
                            self._paths.intern_token(authored).raw_id,
                            self._paths.intern_token(resolved).raw_id,
                        )
                    )
                tensor = np.asarray(pairs, dtype=np.uint64)
            elif kind == "token":
                tensor = [str(value) for value in values]
                semantic = Semantic.TOKEN_STRING
            elif kind in dtypes:
                tensor = np.asarray(values, dtype=dtypes[kind])
            else:
                raise TypeError(
                    f"OVRTX randomization cannot publish {name!r} with USD type {kind!r}."
                )
            self._write(tuple(updates), name, tensor, semantic)
        if self._transforms:
            # The renderer consumes local omni:xform matrices, not changed USD
            # xformOp opinions. Parent environment transforms remain owned by
            # IsaacLab. Publish all selected lights together to avoid a blocking
            # write for each environment during a reset.
            matrices = np.asarray(
                [
                    UsdGeom.Xformable(prim).GetLocalTransformation()
                    for prim in self._transforms.values()
                ],
                dtype=np.float64,
            )
            self._write(tuple(self._transforms), "omni:xform", matrices, Semantic.XFORM_MAT4x4)
        self._pending.clear()
        self._transforms.clear()

    def _write(
        self,
        prim_paths: tuple[str, ...],
        name: str,
        tensor: np.ndarray | list[str],
        semantic: int,
    ) -> None:
        # CPU reset buffers use the SDK's synchronous default. Steady camera
        # and body updates remain on IsaacLab's persistent CUDA bindings.
        self._renderer.backend.renderer.write_attribute(
            prim_paths=list(prim_paths),
            attribute_name=name,
            tensor=tensor,
            semantic=semantic,
        )
