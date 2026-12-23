"""Visual domain randomization for vision distillation: light, texture and material draws."""

from __future__ import annotations

import colorsys
import glob
import os
import random
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from dex_tensors.engine import NodeCfg, Ref

from dextrah.assets.dome_light_textures import cached_dome_light_texture, read_dome_light_texture
from dextrah.assets.tree_paths import DISTILLATION_TEXTURES_TREE, tree_file
from dextrah.nodes.scene.world import dome_light_paths
from dextrah.program.bases import IdempotentPrivilegedNode

if TYPE_CHECKING:
    import warp as wp
    from newton import Model
    from pxr import Gf, Sdf, Usd

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.newton.environment_maps import EnvironmentMaps
    from dextrah.nodes.fixture import FixtureSourceNode
    from dextrah.ovrtx.scene_updates import OVRTXSceneUpdates, VisualValue

    from .camera import CameraSourceNode

    # A shader entry as the reset caches hold it: one shader prim, a group
    # of shader prims, or None (unresolved/absent for that env).
    ShaderGroup = Usd.Prim | list[Usd.Prim] | tuple[Usd.Prim, ...] | None


# The distillation_textures tree's directories (visual randomization defaults), resolved
# through the run's binding when a node reads them, never at import.
_DOME_LIGHT_TEXTURES = "dome_light_textures"
OBJECT_TEXTURES = "object_textures"
_TABLE_TEXTURES = "curated_table_textures"

# The newton_warp renderer keeps every texture a reset has drawn on the GPU, uncompressed,
# for the life of the env: at their own sizes (up to 8192 x 8192) the object textures alone
# are 22.8 GiB, in every process. Its cameras are a few hundred pixels wide, and a texture
# covers a part of one, so nothing a camera resolves is lost at this side [pixels].
NEWTON_TEXTURE_MAX_SIDE = 1024

# One dome light's draw: its HDR texture's place among the scanned ones, its rotation in
# the world as an xyzw quaternion of shape (4,), and its intensity in USD dome-light units.
DomeLightDraw = tuple[int, np.ndarray, float]


def bounded_newton_texture(pixels: np.ndarray) -> np.ndarray:
    """``pixels`` (H, W, C) uint8, averaged over square blocks of the smallest whole side
    that brings both sides within ``NEWTON_TEXTURE_MAX_SIDE`` (rows and columns short of a
    last block are dropped); a texture within the bound is returned as it is."""
    factor = -(-max(pixels.shape[:2]) // NEWTON_TEXTURE_MAX_SIDE)
    if factor == 1:
        return pixels
    height, width = pixels.shape[0] // factor, pixels.shape[1] // factor
    blocks = pixels[: height * factor, : width * factor].reshape(height, factor, width, factor, -1)
    return blocks.mean(axis=(1, 3), dtype=np.float32).round().astype(np.uint8)


class VisualRandomizationNode(IdempotentPrivilegedNode):
    """Visual domain randomization for vision distillation: dome-light HDR
    textures, sphere-light pose/intensity, object/table/robot materials,
    with the ADR texture curriculum (at low ADR increments only a few
    textures are available; more unlock as ADR progresses). Authors no USD
    prims — it mutates light/material attributes on prims the other scene
    nodes created, so there is no setup_scene(); prim references resolve at
    first reset and are cached per env. Privileged (needs scene prims) ->
    lands in the sim complement automatically; reset-only.

    The board is a declared dependency, never a side channel: with
    ``randomize_board_materials`` the fixture source node is wired as
    ``fixture=`` and its ``board_prim_paths`` (authored at setup_scene, so
    read here at first reset) name the prims whose shaders get the board
    pass; the switch without a fixture, or a fixture without the switch, is
    refused at construction. So is the camera (``camera=``, one of the rig's
    RGB cameras): under newton_warp the textures are written through its
    renderer's Newton sensor."""

    refresh = None

    def __init__(
        self,
        cfg: VisualRandomizationNodeCfg,
        env: DexProgramEnv,
        *,
        adr_increments: Ref,
        camera: CameraSourceNode,
        fixture: FixtureSourceNode | None = None,
    ) -> None:
        if cfg.randomize_board_materials and fixture is None:
            raise ValueError(
                f"{type(cfg).__name__}.randomize_board_materials=True needs the fixture "
                "input (the board source node whose board_prim_paths name the shaders); "
                "none was wired"
            )
        if not cfg.randomize_board_materials and fixture is not None:
            raise ValueError(
                f"{type(cfg).__name__}.randomize_board_materials=False but a fixture "
                "input was wired; it would reach nothing"
            )
        self.env = env
        self.adr_increments = adr_increments
        self._camera = camera
        self._fixture = fixture
        self._newton_init_done = None
        self._newton_dome_maps: EnvironmentMaps | None = None
        self._ovrtx_updates: OVRTXSceneUpdates | None = None
        self._setup_done = False

    def _ensure_setup(self) -> None:
        """First-reset resolution: texture scans, cached USD prim references
        (indexed by env_id — no per-reset path lookups), the initial dome
        texture, and the typed shader inputs."""
        from isaaclab.sim import get_current_stage
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        if self._setup_done:
            return

        self._Gf = Gf
        self._Sdf = Sdf
        self._UsdGeom = UsdGeom
        self._UsdShade = UsdShade

        cfg = self.cfg
        num_envs = self.info.num_envs
        is_newton = cfg.renderer_type == "newton_warp"
        self._num_adr_increments = cfg.num_adr_increments
        self._texture_curriculum_full_from_start = bool(cfg.texture_curriculum_full_from_start)

        # --- Resolve asset directories ---
        dome_dir = cfg.dome_light_textures_dir or str(
            tree_file(DISTILLATION_TEXTURES_TREE, _DOME_LIGHT_TEXTURES)
        )
        obj_dir = cfg.object_textures_dir or str(
            tree_file(DISTILLATION_TEXTURES_TREE, OBJECT_TEXTURES)
        )
        table_dir = cfg.table_textures_dir or str(
            tree_file(DISTILLATION_TEXTURES_TREE, _TABLE_TEXTURES)
        )

        # --- Scan texture files ---
        self._dome_textures = sorted(glob.glob(os.path.join(dome_dir, "*.exr")))
        self._object_textures = sorted(
            glob.glob(os.path.join(obj_dir, "**", "*.png"), recursive=True)
        )
        self._table_textures = sorted(glob.glob(os.path.join(table_dir, "*.png")))

        if cfg.randomize_dome_light and len(self._dome_textures) == 0:
            raise ValueError(f"No dome light EXR textures found in {dome_dir}")
        if cfg.dome_light_texture_width_px is not None:
            self._dome_textures = [
                cached_dome_light_texture(texture, cfg.dome_light_texture_width_px)
                for texture in self._dome_textures
            ]
        if cfg.randomize_object_materials and len(self._object_textures) == 0:
            raise ValueError(f"No object textures found in {obj_dir}")
        if (cfg.randomize_table_materials or cfg.randomize_board_materials) and len(
            self._table_textures
        ) == 0:
            raise ValueError(
                f"No table textures found in {table_dir} (the table and board passes draw from them)"
            )

        print(
            f"[visual_randomization] dome={len(self._dome_textures)} EXR, "
            f"object={len(self._object_textures)} PNG, "
            f"table={len(self._table_textures)} PNG"
        )

        # --- Resolve USD prim references ---
        stage = get_current_stage()
        if cfg.renderer_type == "ovrtx":
            self._ovrtx_updates = self._resolve_ovrtx_updates()

        # Dome lights: each env's own, or the one every env shares. Newton's renderer reads
        # no USD light and is handed the textures as environment maps instead.
        self._dome_light_prims = []
        if cfg.randomize_dome_light and is_newton:
            self._show_newton_dome_maps()
        elif cfg.randomize_dome_light:
            for path in dome_light_paths(cfg.dome_light_per_env, num_envs):
                prim = stage.GetPrimAtPath(path)
                if not prim.IsValid():
                    raise ValueError(f"Dome light prim not found at {path}")
                self._dome_light_prims.append(prim)

        # Object material prims (per-env)
        self._object_mat_prims = []
        if cfg.randomize_object_materials and not is_newton:
            if not hasattr(self.env, "_object_prim_paths"):
                raise ValueError(
                    "VisualRandomizationNode requires the object source to set "
                    "env._object_prim_paths. Ensure an object source node is "
                    "in the graph and runs before this node."
                )
            # _object_prim_paths is [[path_0, path_1, ...]] (list of lists,
            # outer for object types, inner per env). Use first object type.
            obj_paths = self.env._object_prim_paths[0]
            for i in range(num_envs):
                prim_path = obj_paths[i]
                prim = stage.GetPrimAtPath(prim_path)
                if not prim.IsValid():
                    raise ValueError(f"Object prim not found: {prim_path}")
                self._object_mat_prims.append(self._shader_targets(prim))

        # Board shaders get the same OmniPBR randomization as objects. The
        # fixture node is the declared dependency (checked at construction);
        # its paths are authored at setup_scene, so they are read here — one
        # per env: the count check pins the build's num_envs against the scene
        # the fixture authored before reset indexes the list by env_id.
        self._board_mat_prims = []
        if cfg.randomize_board_materials and not is_newton:
            board_prim_paths = tuple(self._fixture.board_prim_paths)
            if len(board_prim_paths) != num_envs:
                raise ValueError(
                    f"fixture published {len(board_prim_paths)} board prim paths for {num_envs} envs"
                )
            for prim_path in board_prim_paths:
                prim = stage.GetPrimAtPath(prim_path)
                if not prim.IsValid():
                    raise ValueError(f"Board prim not found: {prim_path}")
                # Include every material of a multi-material board.
                self._board_mat_prims.append(self._find_shader_prims(prim))

        # Table shader prims (per-env)
        self._table_shader_prims = []
        if cfg.randomize_table_materials and not is_newton:
            for i in range(num_envs):
                shader_path = f"/World/envs/env_{i}/{cfg.table_shader_subpath}"
                prim = stage.GetPrimAtPath(shader_path)
                if not prim.IsValid():
                    raise ValueError(f"Table shader prim not found: {shader_path}")
                self._table_shader_prims.append(prim)

        # Sphere light prims (per-env)
        self._sphere_light_prims = []
        if cfg.randomize_sphere_light and not is_newton:
            for i in range(num_envs):
                light_path = f"/World/envs/env_{i}/sphere_light"
                prim = stage.GetPrimAtPath(light_path)
                if not prim.IsValid():
                    raise ValueError(f"Sphere light prim not found: {light_path}")
                self._sphere_light_prims.append(prim)

        # Robot arm shader prims (per-env, multiple shaders per env)
        self._robot_shader_prims = []  # list[list[prim]]
        if cfg.randomize_robot_materials and not is_newton and len(cfg.robot_shader_subpaths) > 0:
            for i in range(num_envs):
                env_shaders = []
                for subpath in cfg.robot_shader_subpaths:
                    shader_path = f"/World/envs/env_{i}/Robot/{subpath}"
                    prim = stage.GetPrimAtPath(shader_path)
                    if not prim.IsValid():
                        raise ValueError(f"Robot shader prim not found: {shader_path}")
                    env_shaders.append(prim)
                self._robot_shader_prims.append(env_shaders)

        # Set initial dome light texture during setup (before first render).
        # Without this, the first frames render with default lighting until
        # the first reset triggers the randomization.
        if cfg.randomize_dome_light and not is_newton and len(self._dome_textures) > 0:
            for prim in self._dome_light_prims:
                texture = random.choice(self._dome_textures)
                self._set_visual_attribute(prim.GetAttribute("inputs:texture:file"), texture)

        # Pre-create typed shader inputs on all randomization targets BEFORE
        # the first randomization (which runs inside Sdf.ChangeBlock — see
        # _randomize_shader_list). Some shaders ship with property names but
        # empty typeName (e.g. peg's DefaultMaterial/Shader.inputs:diffuse_texture);
        # CreateInput calls inside ChangeBlock don't reliably make the typed
        # spec visible to a subsequent re-fetch + Set() within the same block,
        # so we do them once here at first-reset time.
        if not is_newton:
            self._ensure_typed_inputs()
        if self._ovrtx_updates is not None:
            self._ovrtx_updates.flush()

        self._setup_done = True

    def _resolve_ovrtx_updates(self) -> OVRTXSceneUpdates:
        """The OVRTX renderer's scene-update adapter: the renderer reads a
        detached copy of the scene, so a USD edit reaches the frame only once
        recorded here and flushed.

        The renderer is looked up from the wired camera's renderer cfg, the cfg
        its sensor is built with, rather than from ``env.cfg``: program nodes
        read wires, not the env cfg, and the env holds one backend per renderer
        cfg."""
        from dextrah.ovrtx.renderer import DextrahOVRTXRenderer

        renderer = self.env.sim.get_or_create_backend(self._camera.cfg.renderer_cfg)
        if not isinstance(renderer, DextrahOVRTXRenderer):
            raise TypeError(
                "OVRTX visual randomization requires Dextrah's scene-update adapter; "
                f"camera {self._camera.cfg.name!r} renders with {type(renderer).__name__}. "
                "Select renderer=ovrtx to use DextrahOVRTXRenderer."
            )
        return renderer.scene_updates

    def _set_visual_attribute(self, attribute: Usd.Attribute, value: VisualValue) -> None:
        """Every randomized write goes through here: under OVRTX it is also
        recorded, since a bare ``Set`` never reaches the detached scene."""
        attribute.Set(value)
        if self._ovrtx_updates is not None:
            self._ovrtx_updates.record(attribute, value)

    def _ensure_typed_inputs(self) -> None:
        """Create typed shader inputs once at setup, before any ChangeBlock.

        Iterates every shader prim we will randomize (objects, board, table)
        and calls UsdShade.Shader(prim).CreateInput(name, type) for each
        attribute that the reset path will Set(). CreateInput is idempotent —
        no-op if a properly-typed input already exists.
        """
        Sdf = self._Sdf
        UsdShade = self._UsdShade

        # OmniPBR-style inputs randomized by _randomize_shader_list (objects + board)
        omnipbr_inputs = [
            ("diffuse_texture", Sdf.ValueTypeNames.Asset),
            ("project_uvw", Sdf.ValueTypeNames.Bool),
            ("texture_scale", Sdf.ValueTypeNames.Float2),
            ("diffuse_tint", Sdf.ValueTypeNames.Color3f),
            ("diffuse_color_constant", Sdf.ValueTypeNames.Color3f),
            ("reflection_roughness_constant", Sdf.ValueTypeNames.Float),
            ("metallic_constant", Sdf.ValueTypeNames.Float),
            ("specular_level", Sdf.ValueTypeNames.Float),
        ]
        # Table-shader inputs touched by _randomize_table_materials. The table
        # OmniPBR shader is set up by the table source and already has all of
        # these typed, so this is a defensive no-op for it; included for symmetry.
        table_inputs = [
            ("diffuse_texture", Sdf.ValueTypeNames.Asset),
            ("diffuse_tint", Sdf.ValueTypeNames.Color3f),
            ("specular_level", Sdf.ValueTypeNames.Float),
            ("reflection_roughness_constant", Sdf.ValueTypeNames.Float),
            ("metallic_constant", Sdf.ValueTypeNames.Float),
            ("texture_rotate", Sdf.ValueTypeNames.Float),
        ]
        sphere_light_inputs = [
            ("inputs:radius", Sdf.ValueTypeNames.Float),
            ("inputs:intensity", Sdf.ValueTypeNames.Float),
            ("inputs:exposure", Sdf.ValueTypeNames.Float),
            ("inputs:color", Sdf.ValueTypeNames.Color3f),
        ]

        def _ensure_on(
            prim_list: list[Usd.Prim], inputs: list[tuple[str, Sdf.ValueTypeName]]
        ) -> None:
            for prim in prim_list:
                if prim is None or not prim.IsValid():
                    continue
                shader = UsdShade.Shader(prim)
                if not shader:
                    # a non-Shader target cannot be typed here; the reset
                    # path's _set_or_create still types it attribute-wise
                    print(
                        f"[VisualRandomizationNode] WARNING: randomization target "
                        f"{prim.GetPath()} is a {prim.GetTypeName() or 'untyped'} prim, not a Shader"
                    )
                    continue
                for name, value_type in inputs:
                    shader.CreateInput(name, value_type)

        _ensure_on(self._flatten_shader_prims(self._object_mat_prims), omnipbr_inputs)
        _ensure_on(self._flatten_shader_prims(self._board_mat_prims), omnipbr_inputs)
        _ensure_on(self._table_shader_prims, table_inputs)

        for prim in self._sphere_light_prims:
            if prim is None or not prim.IsValid():
                continue
            for name, value_type in sphere_light_inputs:
                attr = prim.GetAttribute(name)
                if not attr.IsValid() or not attr.GetTypeName():
                    prim.CreateAttribute(name, value_type)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._ensure_setup()
        if env_ids is None:
            return

        cfg = self.cfg
        np_env_ids = env_ids.cpu().numpy()

        # ADR texture curriculum
        if self._texture_curriculum_full_from_start:
            frac = 1.0
        elif cfg.use_texture_curriculum and self._num_adr_increments > 0:
            adr_inc = int(self.adr_increments.item())
            frac = min(adr_inc, self._num_adr_increments) / self._num_adr_increments
        else:
            frac = 1.0

        max_dome_idx = max(1, int(len(self._dome_textures) * frac))
        max_obj_idx = max(1, int(len(self._object_textures) * frac))
        max_table_idx = max(1, int(len(self._table_textures) * frac))

        renderer_type = cfg.renderer_type
        is_newton = renderer_type == "newton_warp"

        # --- Dome lights (probabilistic) ---
        # An env's own dome light is re-drawn at that env's reset; the one every env
        # shares, at any reset.
        if cfg.randomize_dome_light:
            domes = np_env_ids if cfg.dome_light_per_env else (0,)
            draws = {
                int(dome): self._draw_dome_light(max_dome_idx)
                for dome in domes
                if random.random() < cfg.dome_light_probability
            }
            if is_newton:
                self._show_newton_dome_lights(draws)
            else:
                for dome, draw in draws.items():
                    self._write_dome_light(self._dome_light_prims[dome], draw)

        if is_newton:
            if cfg.randomize_object_materials:
                self._apply_object_adr_newton(np_env_ids, max_obj_idx)
            if cfg.randomize_table_materials:
                self._apply_table_adr_newton(np_env_ids, max_table_idx)
            return

        # --- Sphere light (per-env, behind/top-down) ---
        if cfg.randomize_sphere_light:
            self._randomize_sphere_lights(np_env_ids)

        # --- Object materials (per-env) ---
        if cfg.randomize_object_materials:
            self._randomize_shader_list(
                self._object_mat_prims,
                np_env_ids,
                max_obj_idx,
                flat_color_probability=cfg.object_flat_color_probability,
                flat_color_palette=cfg.object_flat_color_palette,
                roughness_range=cfg.object_roughness_range,
                metallic_range=cfg.object_metallic_range,
                specular_range=cfg.object_specular_range,
                flat_color_hue_range=cfg.object_flat_color_hue_range,
                flat_color_saturation_range=cfg.object_flat_color_saturation_range,
                flat_color_value_range=cfg.object_flat_color_value_range,
            )

        # --- Board materials (per-env; the table texture pool, its own ranges) ---
        if cfg.randomize_board_materials:
            self._randomize_shader_list(
                self._board_mat_prims,
                np_env_ids,
                max_table_idx,
                flat_color_probability=cfg.board_flat_color_probability,
                flat_color_palette=cfg.board_flat_color_palette,
                texture_paths=self._table_textures,
                texture_scale_range=cfg.board_texture_scale_range,
                roughness_range=cfg.board_roughness_range,
                metallic_range=cfg.board_metallic_range,
                specular_range=cfg.board_specular_range,
                flat_color_hue_range=cfg.board_flat_color_hue_range,
                flat_color_saturation_range=cfg.board_flat_color_saturation_range,
                flat_color_value_range=cfg.board_flat_color_value_range,
            )

        # --- Table materials (per-env) ---
        if cfg.randomize_table_materials:
            self._randomize_table_materials(np_env_ids, max_table_idx)

        # --- Robot arm materials (per-env) ---
        if cfg.randomize_robot_materials and len(self._robot_shader_prims) > 0:
            self._randomize_robot_materials(np_env_ids)
        if self._ovrtx_updates is not None:
            self._ovrtx_updates.flush()

    # ── Dome lights (one draw, written to USD or shown by Newton's renderer) ─

    def _draw_dome_light(self, max_texture_idx: int) -> DomeLightDraw:
        """One dome light's HDR texture among the first ``max_texture_idx``, a uniform
        random rotation and an intensity."""
        from scipy.spatial.transform import Rotation as R

        texture = random.randrange(max_texture_idx)
        quat_xyzw = R.random().as_quat()
        intensity = np.random.uniform(*self.cfg.dome_light_intensity_range)
        return texture, quat_xyzw, float(intensity)

    def _show_newton_dome_maps(self) -> None:
        """Hand Newton's renderer the dome-light textures as environment maps, every dome
        light's first draw made.

        Raises:
            TypeError: The camera's renderer is not Dextrah's Newton renderer.
        """
        from dextrah.newton.environment_maps import EnvironmentMaps, display_encoded
        from dextrah.newton.renderer import DextrahNewtonWarpRenderer

        renderer = self.env.sim.get_or_create_backend(self._camera.cfg.renderer_cfg)
        if not isinstance(renderer, DextrahNewtonWarpRenderer):
            raise TypeError(
                f"{type(self).__name__} shows dome lights under Newton through Dextrah's "
                f"renderer; camera {self._camera.cfg.name!r} renders with "
                f"{type(renderer).__name__}. Select renderer=newton_warp to use "
                "DextrahNewtonWarpRenderer."
            )
        num_envs = self.info.num_envs
        self._newton_dome_maps = EnvironmentMaps(
            [display_encoded(read_dome_light_texture(path)) for path in self._dome_textures],
            num_envs,
            str(renderer.backend.device),
        )
        dome_count = num_envs if self.cfg.dome_light_per_env else 1
        self._show_newton_dome_lights(
            {dome: self._draw_dome_light(len(self._dome_textures)) for dome in range(dome_count)}
        )
        renderer.show_environment_maps(self._newton_dome_maps, shown_for=type(self).__name__)

    def _show_newton_dome_lights(self, draws: dict[int, DomeLightDraw]) -> None:
        """Show dome lights' draws behind their worlds: an env's own behind its world, the
        one every env shares behind them all.

        Args:
            draws: Each re-drawn dome light's draw, by its env, or by 0 when it is shared.
        """
        from dextrah.newton.environment_maps import dome_light_gain

        if not draws:
            return
        worlds = np.fromiter(draws, dtype=np.int64, count=len(draws))
        textures, rotations_xyzw, intensities = (
            np.array(column) for column in zip(*draws.values())
        )
        if not self.cfg.dome_light_per_env:
            num_envs = self.info.num_envs
            worlds = np.arange(num_envs)
            textures = np.repeat(textures, num_envs)
            rotations_xyzw = np.repeat(rotations_xyzw, num_envs, axis=0)
            intensities = np.repeat(intensities, num_envs)
        self._newton_dome_maps.assign(
            worlds, textures, rotations_xyzw, dome_light_gain(intensities)
        )

    # ── Newton runtime ADR (writes to newton model + render context) ───────

    def _ensure_newton_adr_initialized(self) -> None:
        """Cache Newton handles and per-env shape maps."""
        if getattr(self, "_newton_init_done", None) == "ok":
            return

        try:
            from newton.sensors import SensorCamera
            from newton.utils import load_texture, normalize_texture
        except ImportError as exc:
            self._newton_init_done = "fail"
            raise RuntimeError(
                "Newton visual randomization requires Newton's camera and texture utilities."
            ) from exc

        try:
            renderer = self.env.sim.get_or_create_backend(self._camera.cfg.renderer_cfg)
            sensor = renderer.newton_sensor
            existing_textures, texture_ids = renderer.get_texture_data()
            self._newton_update_texture_data = renderer.update_texture_data
            self._newton_texture_type = SensorCamera.TextureData
        except AttributeError as exc:
            self._newton_init_done = "fail"
            raise RuntimeError(
                "Newton visual randomization requires the dependency texture patch and "
                "renderer texture API. Run scripts/apply_isaac_patches.sh and install "
                "the matching Isaac Lab stage-reuse patch."
            ) from exc

        self._newton_load_texture = load_texture
        self._newton_normalize_texture = normalize_texture
        # The camera sensor holds its model privately; the renderer's backend owns it.
        self._newton_model = renderer.backend.model
        self._newton_device = sensor.device
        # Cache the expensive GPU texture resource by path. TextureData is
        # shape-local because its repeat is randomized per environment.
        self._newton_tex_cache = {}
        self._newton_shape_tex_slots = {}
        self._newton_tex_list = existing_textures
        # Host mirror of the shape → texture-id table: read once here (the
        # render context keeps no host copy), edited per reset pass and
        # uploaded whole by _newton_commit_textures — never downloaded again.
        self._newton_tex_ids_host = texture_ids

        self._newton_obj_shape_indices = self._newton_visible_shapes_by_env(
            self._newton_model, "/object/", self.info.num_envs
        )
        self._newton_table_shape_indices = self._newton_visible_shapes_by_env(
            self._newton_model, "/table/", self.info.num_envs
        )

        self._newton_init_done = "ok"
        print("[visual_randomization] Newton textures: renderer.update_texture_data")

    @staticmethod
    def _newton_visible_shapes_by_env(
        model: Model, label_fragment: str, num_envs: int
    ) -> list[tuple[int, ...]]:
        """Group matching visible Newton shapes by owning environment."""
        from newton import ShapeFlags

        labels = model.shape_label
        worlds = np.asarray(model.shape_world.numpy()).reshape(-1)
        flags = np.asarray(model.shape_flags.numpy()).reshape(-1)
        if len(labels) != len(worlds) or len(labels) != len(flags):
            raise RuntimeError(
                "Newton model shape metadata has inconsistent lengths: "
                f"labels={len(labels)}, worlds={len(worlds)}, flags={len(flags)}."
            )

        shape_indices = [[] for _ in range(num_envs)]
        visible_flag = int(ShapeFlags.VISIBLE)
        for shape_idx, (label, world, shape_flags) in enumerate(
            zip(labels, worlds, flags, strict=True)
        ):
            if label_fragment not in str(label):
                continue
            if not int(shape_flags) & visible_flag:
                continue
            world = int(world)
            if 0 <= world < num_envs:
                shape_indices[world].append(shape_idx)

        return [tuple(indices) for indices in shape_indices]

    @staticmethod
    def _newton_shapes_for_env(
        shape_indices_by_env: list[tuple[int, ...]], env_id: int, entity_name: str
    ) -> tuple[int, ...]:
        """Return visible shape indices for one environment or fail clearly."""
        env_id = int(env_id)
        if env_id < 0 or env_id >= len(shape_indices_by_env):
            raise RuntimeError(
                f"Newton {entity_name} visual randomization received out-of-range env_id={env_id}."
            )
        shape_indices = shape_indices_by_env[env_id]
        if not shape_indices:
            raise RuntimeError(
                f"Newton renderer model has no visible {entity_name} shapes for env_id={env_id}."
            )
        return shape_indices

    def _newton_lookup_tex(self, tex_path: str) -> wp.Texture2D:
        """Load a PNG once and return its cached GPU Texture2D resource."""
        import warp as wp

        if tex_path in self._newton_tex_cache:
            return self._newton_tex_cache[tex_path]

        pixels = self._newton_load_texture(tex_path)
        pixels = self._newton_normalize_texture(pixels, require_channels=True)
        if pixels.dtype != np.uint8:
            pixels = pixels.astype(np.uint8, copy=False)
        pixels = bounded_newton_texture(pixels)
        if not pixels.flags["C_CONTIGUOUS"]:
            pixels = np.ascontiguousarray(pixels)

        texture = wp.Texture2D(
            pixels,
            filter_mode=wp.TextureFilterMode.LINEAR,
            address_mode=wp.TextureAddressMode.WRAP,
            normalized_coords=True,
            dtype=wp.uint8,
            num_channels=4,
            device=self._newton_device,
        )
        self._newton_tex_cache[tex_path] = texture
        return texture

    def _newton_assign_tex(
        self, shape_idx: int, tex_path: str, repeat: tuple[float, float] = (1.0, 1.0)
    ) -> int:
        """Assign texture state to a stable per-shape TextureData slot."""
        import warp as wp

        td = self._newton_texture_type()
        td.texture = self._newton_lookup_tex(tex_path)
        td.repeat = wp.vec2f(float(repeat[0]), float(repeat[1]))

        tex_idx = self._newton_shape_tex_slots.get(shape_idx)
        if tex_idx is None:
            tex_idx = len(self._newton_tex_list)
            self._newton_shape_tex_slots[shape_idx] = tex_idx
            self._newton_tex_list.append(td)
        else:
            self._newton_tex_list[tex_idx] = td
        return tex_idx

    def _newton_commit_textures(self, tex_ids: np.ndarray, textures_changed: bool) -> None:
        """Push texture changes through the updater selected at initialization."""
        self._newton_update_texture_data(
            self._newton_tex_list if textures_changed else None, tex_ids
        )

    def _apply_object_adr_newton(self, env_ids: np.ndarray, max_texture_idx: int) -> None:
        """Per-env object tint and texture randomization for Newton."""
        import warp as wp

        self._ensure_newton_adr_initialized()
        if not self._object_textures:
            raise RuntimeError("Newton object visual randomization has no object textures loaded.")
        if not any(self._newton_obj_shape_indices):
            raise RuntimeError("Newton renderer model has no object shape labels to randomize.")

        tex_ids = self._newton_tex_ids_host
        textures_changed = False
        cfg = self.cfg

        for env_id in env_ids:
            shape_indices = self._newton_shapes_for_env(
                self._newton_obj_shape_indices, env_id, "object"
            )
            tint = np.random.rand(3)
            tex_path = random.choice(self._object_textures[:max_texture_idx])
            sx, sy = np.random.uniform(*cfg.object_texture_scale_range, size=2)
            for shape_idx in shape_indices:
                self._newton_model.shape_color[shape_idx : shape_idx + 1].fill_(
                    wp.vec3(float(tint[0]), float(tint[1]), float(tint[2]))
                )
                tex_ids[shape_idx] = self._newton_assign_tex(
                    shape_idx, tex_path, repeat=(float(sx), float(sy))
                )
                textures_changed = True

        self._newton_commit_textures(tex_ids, textures_changed)

    def _apply_table_adr_newton(self, env_ids: np.ndarray, max_texture_idx: int) -> None:
        """Per-env table tint and texture randomization for Newton."""
        import warp as wp

        self._ensure_newton_adr_initialized()
        if not self._table_textures:
            raise RuntimeError("Newton table visual randomization has no table textures loaded.")
        if not any(self._newton_table_shape_indices):
            raise RuntimeError("Newton renderer model has no table shape labels to randomize.")

        tex_ids = self._newton_tex_ids_host
        textures_changed = False
        cfg = self.cfg

        for env_id in env_ids:
            shape_indices = self._newton_shapes_for_env(
                self._newton_table_shape_indices, env_id, "table"
            )
            r = float(np.random.uniform(*cfg.table_tint_r_range))
            g = float(np.random.uniform(*cfg.table_tint_g_range))
            b = float(np.random.uniform(*cfg.table_tint_b_range))
            tex_path = random.choice(self._table_textures[:max_texture_idx])
            for shape_idx in shape_indices:
                self._newton_model.shape_color[shape_idx : shape_idx + 1].fill_(wp.vec3(r, g, b))
                tex_ids[shape_idx] = self._newton_assign_tex(shape_idx, tex_path, repeat=(1.0, 1.0))
                textures_changed = True

        self._newton_commit_textures(tex_ids, textures_changed)

    # ── RTX randomization ───────────────────────────────────────────────────

    def _write_dome_light(self, prim: Usd.Prim, draw: DomeLightDraw) -> None:
        """Write one dome light's draw to its prim: HDR texture, rotation, intensity."""
        Gf = self._Gf
        texture, quat_xyzw, intensity = draw
        self._set_visual_attribute(
            prim.GetAttribute("inputs:texture:file"), self._dome_textures[texture]
        )
        self._set_visual_attribute(
            prim.GetAttribute("xformOp:orient"),
            Gf.Quatd(
                float(quat_xyzw[3]),
                Gf.Vec3d(float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])),
            ),
        )
        self._set_visual_attribute(prim.GetAttribute("inputs:intensity"), intensity)

    def _randomize_sphere_lights(self, env_ids: np.ndarray) -> None:
        """Randomize per-env sphere lights above and behind the robot."""
        self._randomize_light_group(
            env_ids,
            self._sphere_light_prims,
            probability=self.cfg.sphere_light_probability,
            x_range=self.cfg.sphere_light_x_range,
            y_range=self.cfg.sphere_light_y_range,
            z_range=self.cfg.sphere_light_z_range,
            radius_range=self.cfg.sphere_light_radius_range,
            intensity_range=self.cfg.sphere_light_intensity_range,
            exposure_range=self.cfg.sphere_light_exposure_range,
            color_r_range=self.cfg.sphere_light_color_r_range,
            color_g_range=self.cfg.sphere_light_color_g_range,
            color_b_range=self.cfg.sphere_light_color_b_range,
        )

    def _randomize_light_group(
        self,
        env_ids: np.ndarray,
        prims: list[Usd.Prim],
        *,
        probability: float,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        z_range: tuple[float, float],
        radius_range: tuple[float, float],
        intensity_range: tuple[float, float],
        exposure_range: tuple[float, float],
        color_r_range: tuple[float, float],
        color_g_range: tuple[float, float],
        color_b_range: tuple[float, float],
    ) -> None:
        """Randomize a per-env sphere-light group."""
        Gf = self._Gf

        for env_id in env_ids:
            prim = prims[env_id]
            if random.random() >= probability:
                continue

            x = np.random.uniform(*x_range)
            y = np.random.uniform(*y_range)
            z = np.random.uniform(*z_range)
            translate_attr = prim.GetAttribute("xformOp:translate")
            if translate_attr.IsValid():
                self._set_visual_attribute(translate_attr, Gf.Vec3d(float(x), float(y), float(z)))
            else:
                self._set_visual_attribute(
                    self._UsdGeom.Xformable(prim).AddTranslateOp().GetAttr(),
                    Gf.Vec3d(float(x), float(y), float(z)),
                )

            self._set_visual_attribute(
                prim.GetAttribute("inputs:radius"), float(np.random.uniform(*radius_range))
            )
            self._set_visual_attribute(
                prim.GetAttribute("inputs:intensity"), float(np.random.uniform(*intensity_range))
            )
            self._set_visual_attribute(
                prim.GetAttribute("inputs:exposure"), float(np.random.uniform(*exposure_range))
            )

            r = np.random.uniform(*color_r_range)
            g = np.random.uniform(*color_g_range)
            b = np.random.uniform(*color_b_range)
            self._set_visual_attribute(
                prim.GetAttribute("inputs:color"), Gf.Vec3f(float(r), float(g), float(b))
            )

    def _randomize_shader_list(
        self,
        shader_prims: list[ShaderGroup],
        env_ids: np.ndarray,
        max_texture_idx: int,
        *,
        flat_color_probability: float = 0.0,
        flat_color_palette: tuple[tuple[float, float, float], ...] = (),
        texture_paths: list[str] | None = None,
        texture_scale_range: tuple[float, float] | None = None,
        roughness_range: tuple[float, float] | None = None,
        metallic_range: tuple[float, float] | None = None,
        specular_range: tuple[float, float] | None = None,
        flat_color_hue_range: tuple[float, float] | None = None,
        flat_color_saturation_range: tuple[float, float] | None = None,
        flat_color_value_range: tuple[float, float] | None = None,
    ) -> None:
        """Apply object-style OmniPBR randomization to a list of shader prims.

        Wrapped in `Sdf.ChangeBlock` to coalesce the notification storm from
        ~num_envs * 7 individual Set() calls into a single batched USD
        notification. Without this the RTX hydra delegate's MaterialInstance
        release queue falls behind the per-reset churn and orphaned
        descriptors accumulate on the GPU until OOM.
        """
        Gf = self._Gf
        Sdf = self._Sdf
        cfg = self.cfg
        texture_paths = texture_paths or self._object_textures
        texture_scale_range = texture_scale_range or cfg.object_texture_scale_range
        flat_color_palette = self._normalize_color_palette(flat_color_palette)
        roughness_range = roughness_range or cfg.object_roughness_range
        metallic_range = metallic_range or cfg.object_metallic_range
        specular_range = specular_range or cfg.object_specular_range
        flat_color_hue_range = flat_color_hue_range or cfg.object_flat_color_hue_range
        flat_color_saturation_range = (
            flat_color_saturation_range or cfg.object_flat_color_saturation_range
        )
        flat_color_value_range = flat_color_value_range or cfg.object_flat_color_value_range

        with Sdf.ChangeBlock():
            for env_id in env_ids:
                mat_prims = self._as_shader_group(shader_prims[env_id])
                if not mat_prims:
                    continue
                props_by_prim = [mat_prim.GetPropertyNames() for mat_prim in mat_prims]
                sample_continuous_color = (
                    flat_color_probability > 0.0 and random.random() < flat_color_probability
                )
                palette_color = (
                    None
                    if sample_continuous_color
                    else self._sample_palette_color(flat_color_palette)
                )
                use_flat_color = sample_continuous_color or palette_color is not None

                if use_flat_color:
                    tint = (
                        self._sample_flat_color(
                            hue_range=flat_color_hue_range,
                            saturation_range=flat_color_saturation_range,
                            value_range=flat_color_value_range,
                        )
                        if sample_continuous_color
                        else palette_color
                    )
                    texture_scale = Gf.Vec2f(1.0, 1.0)
                    project_uvw = False
                    texture = Sdf.AssetPath("")
                else:
                    texture = random.choice(texture_paths[:max_texture_idx])
                    lo, hi = texture_scale_range
                    scale = np.random.uniform(lo, hi, size=(2,))
                    texture_scale = Gf.Vec2f(float(scale[0]), float(scale[1]))
                    tint = tuple(np.random.rand(3))
                    project_uvw = True

                roughness = float(np.random.uniform(*roughness_range))
                metallic = float(np.random.uniform(*metallic_range))
                specular = float(np.random.uniform(*specular_range))

                for mat_prim, props in zip(mat_prims, props_by_prim):
                    # Diffuse texture. Empty asset path means flat-color mode.
                    self._set_or_create(
                        mat_prim,
                        props,
                        "diffuse_texture",
                        texture,
                        Sdf.ValueTypeNames.Asset,
                    )

                    # Project UVW
                    self._set_or_create(
                        mat_prim, props, "project_uvw", project_uvw, Sdf.ValueTypeNames.Bool
                    )

                    # Texture scale
                    self._set_or_create(
                        mat_prim,
                        props,
                        "texture_scale",
                        texture_scale,
                        Sdf.ValueTypeNames.Float2,
                    )

                    # Diffuse tint. For textured mode this is a random multiplier;
                    # for flat-color mode this is the whole object appearance.
                    self._set_diffuse_tint(mat_prim, props, Gf.Vec3f(*tint))

                    # Roughness, metallic, specular. These are sampled once per
                    # env and applied to every shader in the group so multi-shader
                    # assets such as the FMB board remain visually coherent.
                    self._set_or_create(
                        mat_prim,
                        props,
                        "reflection_roughness_constant",
                        roughness,
                        Sdf.ValueTypeNames.Float,
                    )
                    self._set_or_create(
                        mat_prim,
                        props,
                        "metallic_constant",
                        metallic,
                        Sdf.ValueTypeNames.Float,
                    )
                    self._set_or_create(
                        mat_prim,
                        props,
                        "specular_level",
                        specular,
                        Sdf.ValueTypeNames.Float,
                    )

    def _normalize_color_palette(
        self,
        flat_color_palette: tuple[tuple[float, float, float], ...] | None,
    ) -> tuple[tuple[float, float, float], ...]:
        if flat_color_palette is None:
            return ()
        colors = []
        for color in flat_color_palette:
            if color is None or len(color) < 3:
                continue
            color = tuple(float(c) for c in color[:3])
            if color[0] < 0.0:
                continue
            colors.append(color)
        return tuple(colors)

    def _sample_palette_color(
        self,
        flat_color_palette: tuple[tuple[float, float, float], ...],
    ) -> tuple[float, float, float] | None:
        """Sample explicit colors as extra modes while preserving texture mode.

        A palette of N colors gives N + 1 modes: regular textured randomization
        plus each palette color. This keeps texture diversity active while
        guaranteeing real-world colors are explicitly represented.
        """
        if not flat_color_palette:
            return None
        mode = random.randrange(len(flat_color_palette) + 1)
        if mode == 0:
            return None
        return flat_color_palette[mode - 1]

    def _sample_flat_color(
        self,
        *,
        hue_range: tuple[float, float],
        saturation_range: tuple[float, float],
        value_range: tuple[float, float],
    ) -> tuple[float, float, float]:
        hue = np.random.uniform(*hue_range) % 1.0
        saturation = np.random.uniform(*saturation_range)
        value = np.random.uniform(*value_range)
        return tuple(float(c) for c in colorsys.hsv_to_rgb(hue, saturation, value))

    def _as_shader_group(self, item: ShaderGroup) -> list[Usd.Prim]:
        if item is None:
            return []
        if isinstance(item, (list, tuple)):
            return [prim for prim in item if prim is not None and prim.IsValid()]
        return [item] if item.IsValid() else []

    def _flatten_shader_prims(self, shader_prims: list[ShaderGroup]) -> list[Usd.Prim]:
        flat = []
        for item in shader_prims:
            flat.extend(self._as_shader_group(item))
        return flat

    def _randomize_table_materials(self, env_ids: np.ndarray, max_texture_idx: int) -> None:
        """Randomize table material properties per environment.

        Wrapped in `Sdf.ChangeBlock` for the same reason as
        `_randomize_shader_list`: coalesce per-env Set() notifications so
        the RTX delegate's resource release queue keeps up.
        """
        Gf = self._Gf
        Sdf = self._Sdf
        cfg = self.cfg

        with Sdf.ChangeBlock():
            for env_id in env_ids:
                prim = self._table_shader_prims[env_id]

                # Diffuse texture
                texture = random.choice(self._table_textures[:max_texture_idx])
                self._set_visual_attribute(prim.GetAttribute("inputs:diffuse_texture"), texture)

                # Diffuse tint (wood-like ranges)
                r = np.random.uniform(*cfg.table_tint_r_range)
                g = np.random.uniform(*cfg.table_tint_g_range)
                b = np.random.uniform(*cfg.table_tint_b_range)
                self._set_visual_attribute(
                    prim.GetAttribute("inputs:diffuse_tint"), Gf.Vec3f(float(r), float(g), float(b))
                )

                # Specular
                self._set_visual_attribute(
                    prim.GetAttribute("inputs:specular_level"),
                    float(np.random.uniform(*cfg.table_specular_range)),
                )

                # Roughness
                self._set_visual_attribute(
                    prim.GetAttribute("inputs:reflection_roughness_constant"),
                    float(np.random.uniform(*cfg.table_roughness_range)),
                )

                # Metallic (off by default — only the dev table specular/roughness
                # are randomized unless randomize_table_metallic is set; FMB opts in).
                if cfg.randomize_table_metallic:
                    self._set_visual_attribute(
                        prim.GetAttribute("inputs:metallic_constant"),
                        float(np.random.uniform(*cfg.table_metallic_range)),
                    )

                # Texture rotation
                self._set_visual_attribute(
                    prim.GetAttribute("inputs:texture_rotate"), float(np.random.uniform(0.0, 360.0))
                )

    def _randomize_robot_materials(self, env_ids: np.ndarray) -> None:
        """Randomize robot arm shader properties per environment."""
        Sdf = self._Sdf
        cfg = self.cfg

        with Sdf.ChangeBlock():
            for env_id in env_ids:
                for shader_prim in self._robot_shader_prims[env_id]:
                    self._set_visual_attribute(
                        shader_prim.GetAttribute("inputs:reflection_roughness_constant"),
                        float(np.random.uniform(*cfg.robot_roughness_range)),
                    )
                    self._set_visual_attribute(
                        shader_prim.GetAttribute("inputs:metallic_constant"),
                        float(np.random.uniform(*cfg.robot_metallic_range)),
                    )
                    self._set_visual_attribute(
                        shader_prim.GetAttribute("inputs:specular_level"),
                        float(np.random.uniform(*cfg.robot_specular_range)),
                    )

    def _shader_targets(self, prim: Usd.Prim) -> list[Usd.Prim]:
        """The shader prims one object randomizes (a board randomizes all of its own).

        Two library kinds, two behaviours, kept apart on purpose:

        - objects_dir / primitive libraries: one shader per object, found by
          ``_find_shader_prim``. This lookup and its random draws define the
          material distribution for these libraries;
        - the catalog / union library (``env._mesh_object_asset_signature``
          is set by the mesh object source in catalog mode): EVERY shader
          under the prim, because the union bodies carry several materials
          and a fixed-depth walk can land on a material prim whose inputs no
          Shader API can type. One sampled look is applied to the whole group."""
        # the signature is recorded only when a mesh (union) library was authored
        if getattr(self.env, "_mesh_object_asset_signature", None) is not None:
            return self._find_shader_prims(prim)
        return [self._find_shader_prim(prim)]

    def _find_shader_prim(self, prim: Usd.Prim) -> Usd.Prim:
        """Find the first Shader prim in the hierarchy under a USD prim
        (the first DIRECT Shader child, else the depth-3 path used by the
        objects_dir and primitive libraries)."""
        for child in prim.GetAllChildren():
            if child.GetTypeName() == "Shader":
                return child
        # Non-direct shaders in these libraries sit three first-child links below the root.
        return prim.GetChildren()[0].GetChildren()[0].GetChildren()[0]

    def _find_shader_prims(self, prim: Usd.Prim) -> list[Usd.Prim]:
        """Every Shader prim under ``prim`` in pre-order; raises when there
        is none (a randomization target without a shader is an asset
        error, not something to paper over). Catalog / union library only
        (see ``_shader_targets``)."""
        shaders = []
        stack = list(reversed(prim.GetAllChildren()))
        while stack:
            child = stack.pop()
            if child.GetTypeName() == "Shader":
                shaders.append(child)
            stack.extend(reversed(child.GetAllChildren()))
        if not shaders:
            raise ValueError(
                f"VisualRandomizationNode: no Shader prim under {prim.GetPath()} "
                f"(children: {[c.GetName() for c in prim.GetAllChildren()]})"
            )
        return shaders

    def _set_or_create(
        self,
        prim: Usd.Prim,
        prop_names: list[str],
        attr_name: str,
        value: Any,
        value_type: Sdf.ValueTypeName,
    ) -> None:
        """Set a shader attribute, creating the input if it doesn't exist
        or has an empty typeName.

        Some shaders (e.g. the peg's `DefaultMaterial/Shader`) declare
        `inputs:diffuse_texture` as a property name without a defined
        typeName. Outside an `Sdf.ChangeBlock` USD silently promotes the
        type on first Set(); inside one, that promotion is deferred and
        the Set raises `Empty typeName`. So we must explicitly create the
        typed input whenever the existing attribute's typeName is empty.
        """
        full_name = f"inputs:{attr_name}"
        attr = prim.GetAttribute(full_name)
        # Treat existing-but-untyped properties as needing creation, since
        # Set() on an empty-typeName attribute fails inside ChangeBlock.
        # Note: Sdf.ValueTypeName has __bool__ → False if empty, so
        # `not attr.GetTypeName()` is the canonical "untyped" check.
        needs_create = full_name not in prop_names or not attr.IsValid() or not attr.GetTypeName()
        if needs_create:
            # `prim` is the shader prim (returned by `_find_shader_prim`),
            # so wrap it directly. Routing through
            # `get_shader_from_material(prim.GetParent(), True)` can pick a
            # different shader (e.g. the surface output specifically) which
            # leaves `prim`'s own untyped spec intact.
            shader = self._UsdShade.Shader(prim)
            if shader:
                shader.CreateInput(attr_name, value_type)
            else:
                # not a Shader prim (a Material carrying interface inputs):
                # the plain attribute API types it just the same
                prim.CreateAttribute(full_name, value_type)
            attr = prim.GetAttribute(full_name)
            if not attr.IsValid() or not attr.GetTypeName():
                raise ValueError(
                    f"VisualRandomizationNode: could not create a typed {full_name} "
                    f"on {prim.GetPath()} (prim type {prim.GetTypeName() or 'untyped'})"
                )
        self._set_visual_attribute(attr, value)

    def _set_diffuse_tint(self, prim: Usd.Prim, prop_names: list[str], tint: Gf.Vec3f) -> None:
        """Set the OmniPBR ``diffuse_tint`` multiplier.

        When ``tint_color_constant`` is set, also overwrite the base albedo
        (``diffuse_color_constant`` and PreviewSurface ``diffuseColor``). That
        is off by default so the authored albedo is preserved — the FMB vision
        path opts in.
        """
        Sdf = self._Sdf
        self._set_or_create(prim, prop_names, "diffuse_tint", tint, Sdf.ValueTypeNames.Color3f)
        if not self.cfg.tint_color_constant:
            return
        self._set_or_create(
            prim, prop_names, "diffuse_color_constant", tint, Sdf.ValueTypeNames.Color3f
        )
        # UsdPreviewSurface uses `diffuseColor`, but OmniPBR does not. Only
        # touch it if the shader already exposes it; otherwise Hydra emits
        # warnings about unsupported MDL parameters.
        full_name = "inputs:diffuseColor"
        attr = prim.GetAttribute(full_name)
        if full_name in prop_names and attr.IsValid():
            self._set_visual_attribute(attr, tint)


@dataclass(kw_only=True)
class VisualRandomizationNodeCfg(NodeCfg):
    class_type = VisualRandomizationNode

    def __post_init__(self) -> None:
        super().__post_init__()
        width_px = self.dome_light_texture_width_px
        if width_px is None:
            return
        if not self.randomize_dome_light:
            raise ValueError(
                f"{type(self).__name__}.dome_light_texture_width_px={width_px} but "
                "randomize_dome_light=False; it would reach nothing"
            )
        if width_px <= 0:
            raise ValueError(
                f"{type(self).__name__}.dome_light_texture_width_px must be positive, got {width_px}"
            )

    def validate_renderer(self, renderer_type: str, *, node_name: str) -> None:
        """Reject silent loss of visual-randomization dimensions under Newton."""
        if renderer_type != "newton_warp":
            return

        unsupported: list[str] = []
        if self.randomize_dome_light:
            unsupported.append("dome-light illumination (its HDR shows behind the scene only)")
        if self.randomize_sphere_light:
            unsupported.append("sphere-light pose, radius, intensity, exposure, and color")
        if self.randomize_object_materials:
            unsupported.append("object roughness, metallic, and specular")
            if self.object_flat_color_probability > 0.0 or self.object_flat_color_palette:
                unsupported.append("object flat-color modes")
        if self.randomize_board_materials:
            unsupported.append("board materials")
            if self.board_flat_color_probability > 0.0 or self.board_flat_color_palette:
                unsupported.append("board flat-color modes")
        if self.randomize_table_materials:
            unsupported.append("table roughness, metallic, specular, and texture rotation")
        if self.randomize_robot_materials and self.robot_shader_subpaths:
            unsupported.append("robot roughness, metallic, and specular")

        if not unsupported:
            return

        details = "; ".join(unsupported)
        message = (
            f"Node '{node_name}' requests visual randomization that the "
            f"newton_warp renderer cannot represent: {details}. Newton only "
            "supports the dome-light HDR as a background and the current object/table "
            "PNG texture and tint updates. "
            "Use the RTX renderer for the full training distribution or disable "
            "the unsupported effects."
        )
        if not self.allow_partial_newton:
            raise ValueError(
                f"{message} To explicitly accept the reduced distribution, set env.visual_dr.allow_partial_newton=True."
            )
        warnings.warn(
            f"{message} Continuing with the reduced distribution because env.visual_dr.allow_partial_newton=True.",
            RuntimeWarning,
            stacklevel=2,
        )

    # The env's renderer (renderer_cfg.renderer_type, scene_renderer_type); None = a
    # headless build. newton_warp randomizes through the Newton texture path.
    renderer_type: str | None = None

    # Asset directories (empty string = the distillation_textures tree's directory)
    dome_light_textures_dir: str = ""
    # Object albedo directory; empty selects the distillation-assets texture set.
    object_textures_dir: str = ""
    # Table albedo directory; empty selects the distillation-assets texture set.
    table_textures_dir: str = ""

    # Robot-specific shader subpaths (under /World/envs/env_{i}/Robot/)
    robot_shader_subpaths: tuple[str, ...] = ()

    # Table shader subpath (under /World/envs/env_{i}/), stated by the robot cell's table world
    table_shader_subpath: str

    # Enable flags. allow_partial_newton explicitly accepts Newton's reduced
    # visual-randomization distribution.
    allow_partial_newton: bool = True
    # Resample dome texture and intensity during visual randomization.
    randomize_dome_light: bool = True
    # True re-draws each env's own dome light at that env's reset; False re-draws the one
    # every env shares. An RTX renderer reads the lights the rig authored
    # (``LightingNodeCfg.dome_per_env``); newton_warp shows each env's draw behind its scene.
    dome_light_per_env: bool
    # The width [pixels] the dome-light textures are resampled down to, their aspect kept,
    # each derived once into this machine's cache (``cached_dome_light_texture``); None draws
    # them as pinned. GPU memory follows the pixel count: per dome light under an RTX
    # renderer, per texture under newton_warp.
    dome_light_texture_width_px: int | None
    # Resample the sphere light's pose, size, color, intensity and exposure.
    randomize_sphere_light: bool = False
    # Resample object material parameters and albedo.
    randomize_object_materials: bool = True
    # The board pass needs the fixture source node wired as ``fixture=``.
    randomize_board_materials: bool = False
    # Resample the table shader's tint, texture and surface parameters.
    randomize_table_materials: bool = True
    # Include metallic in the table material randomization.
    randomize_table_metallic: bool = False
    # Resample surface parameters on the cell's robot shader paths.
    randomize_robot_materials: bool = True

    # When True, object/board randomization overwrites the base albedo
    # (diffuse_color_constant) in addition to the diffuse_tint multiplier.
    # Off preserves the asset's authored albedo (the base KA env behavior).
    tint_color_constant: bool = False

    # Dome light
    # Probability of drawing a dome texture during a randomization pass.
    dome_light_probability: float = 0.3
    # Uniform endpoints in USD dome-light intensity units.
    dome_light_intensity_range: tuple[float, float] = (1000.0, 4000.0)

    # Sphere light. Kuka/FMB faces roughly -X; this keeps the light behind
    # the robot/table and above the workspace instead of front-lit from camera.
    sphere_light_probability: float = 1.0
    # Env-local X-position endpoints in metres (relative to the env root).
    sphere_light_x_range: tuple[float, float] = (-1.25, -0.55)
    # Env-local Y-position endpoints in metres (relative to the env root).
    sphere_light_y_range: tuple[float, float] = (-0.45, 0.45)
    # Env-local Z-position endpoints in metres (relative to the env root).
    sphere_light_z_range: tuple[float, float] = (1.0, 1.8)
    # Uniform sphere-light radius endpoints in metres.
    sphere_light_radius_range: tuple[float, float] = (0.15, 0.65)
    # Uniform endpoints in USD sphere-light intensity units.
    sphere_light_intensity_range: tuple[float, float] = (300.0, 3500.0)
    # Uniform exposure endpoints in stops (powers of two).
    sphere_light_exposure_range: tuple[float, float] = (-1.0, 1.0)
    # Linear RGB red-channel endpoints for the sphere light.
    sphere_light_color_r_range: tuple[float, float] = (0.85, 1.0)
    # Linear RGB green-channel endpoints for the sphere light.
    sphere_light_color_g_range: tuple[float, float] = (0.85, 1.0)
    # Linear RGB blue-channel endpoints for the sphere light.
    sphere_light_color_b_range: tuple[float, float] = (0.85, 1.0)

    # Object material ranges
    # Dimensionless UV tiling-scale endpoints for object textures.
    object_texture_scale_range: tuple[float, float] = (0.7, 5.0)
    # Dimensionless UV tiling-scale endpoints for fixture textures.
    board_texture_scale_range: tuple[float, float] = (0.7, 5.0)
    # Probability of a flat object color instead of a texture.
    object_flat_color_probability: float = 0.0
    # Probability of a flat fixture color instead of a texture.
    board_flat_color_probability: float = 0.0
    # RGB palette for flat object colors; empty samples the HSV ranges.
    object_flat_color_palette: tuple[tuple[float, float, float], ...] = ()
    # RGB palette for flat fixture colors; empty samples the HSV ranges.
    board_flat_color_palette: tuple[tuple[float, float, float], ...] = ()
    # Normalized HSV hue endpoints for flat object colors.
    object_flat_color_hue_range: tuple[float, float] = (0.0, 1.0)
    # Normalized HSV saturation endpoints for flat object colors.
    object_flat_color_saturation_range: tuple[float, float] = (0.45, 1.0)
    # Normalized HSV value endpoints for flat object colors.
    object_flat_color_value_range: tuple[float, float] = (0.45, 1.0)
    # Normalized HSV hue endpoints for flat fixture colors.
    board_flat_color_hue_range: tuple[float, float] = (0.0, 1.0)
    # Normalized HSV saturation endpoints for flat fixture colors.
    board_flat_color_saturation_range: tuple[float, float] = (0.45, 1.0)
    # Normalized HSV value endpoints for flat fixture colors.
    board_flat_color_value_range: tuple[float, float] = (0.45, 1.0)
    # Dimensionless roughness endpoints for the object shader.
    object_roughness_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless metallic endpoints for the object shader.
    object_metallic_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless specular-reflection endpoints for the object shader.
    object_specular_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless roughness endpoints for the fixture shader.
    board_roughness_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless metallic endpoints for the fixture shader.
    board_metallic_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless specular-reflection endpoints for the fixture shader.
    board_specular_range: tuple[float, float] = (0.0, 1.0)

    # Table material ranges
    # Red-channel endpoints for the table's RGB tint multiplier.
    table_tint_r_range: tuple[float, float] = (0.3, 0.6)
    # Green-channel endpoints for the table's RGB tint multiplier.
    table_tint_g_range: tuple[float, float] = (0.2, 0.4)
    # Blue-channel endpoints for the table's RGB tint multiplier.
    table_tint_b_range: tuple[float, float] = (0.1, 0.2)
    # Dimensionless specular-reflection endpoints for the table shader.
    table_specular_range: tuple[float, float] = (0.0, 1.0)
    # Dimensionless roughness endpoints for the table shader.
    table_roughness_range: tuple[float, float] = (0.3, 0.9)
    # Dimensionless metallic endpoints for the table shader.
    table_metallic_range: tuple[float, float] = (0.0, 0.3)

    # Robot arm ranges
    # Dimensionless roughness endpoints for the robot shaders.
    robot_roughness_range: tuple[float, float] = (0.2, 1.0)
    # Dimensionless metallic endpoints for the robot shaders.
    robot_metallic_range: tuple[float, float] = (0.0, 0.8)
    # Dimensionless specular-reflection endpoints for the robot shaders.
    robot_specular_range: tuple[float, float] = (0.0, 1.0)

    # ADR texture curriculum (num_adr_increments is the curriculum
    # denominator — the wiring passes env.cfg.num_adr_increments)
    use_texture_curriculum: bool = True
    # Use the full texture distribution regardless of the current ADR level.
    texture_curriculum_full_from_start: bool = False
    # ADR level used as the texture-curriculum interpolation denominator.
    num_adr_increments: int
