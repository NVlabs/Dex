"""Per-camera sensing and preprocessing for the vision students.

The declared camera mapping owns stream order. Each source owns one camera; RGB streams
get independent mono preprocessing, while depth streams expose their processed depth.
Visual randomization is constructed once after all cameras, anchored to the first
RGB camera, so camera reset draws retain declaration order.
A timing group with a nonzero delay range reads its frames through its delay node
(``dextrah.nodes.delay``), which the family steps once per cycle (``step``).

Hot zone: cold scene and camera helpers use absolute imports for task snapshot loading.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dextrah.nodes.camera_rig import (
    DepthCameraMaskCfg,
    camera_delay_cfgs,
    stream_frames,
)
from dextrah.nodes.delay import delayed
from dextrah.nodes.scene.visual_randomization import VisualRandomizationNodeCfg
from dextrah.program.contract import (
    camera_node,
    depth_port,
    image_port,
    image_preproc_node,
    mask_port,
    raw_image_port,
)
from dextrah.sensors.camera import CameraRecord

from .observations.images import ImagePreprocNodeCfg

if TYPE_CHECKING:
    import torch
    from dex_tensors.engine import Ref, Tick

    from dextrah.envs.dex_program_env import DexProgramEnv
    from dextrah.nodes.camera_rig import ResolvedCameraRig
    from dextrah.nodes.delay import CameraDelayNode
    from dextrah.nodes.fixture import FixtureSourceNode
    from dextrah.nodes.scene.articulation import ArticulationSourceNode
    from dextrah.nodes.scene.camera import CameraSim


class Vision:
    """Declared camera sources, their delay nodes, policy images, raw transport frames and
    optional masks.

    Args:
        env: Simulation environment whose cell owns camera calibration.
        tick: Simulation tick that refreshes the sources.
        rig: Resolved calibration shared with Fabric, in policy image and reset draw order.
        articulation: Robot source for link-mounted cameras; None for fixed-only rigs.
        allow_partial_newton: Accept Newton's reduced visual randomization set.
        texture_curriculum_full_from_start: Use every texture regardless of the ADR level.
        num_adr_increments: Texture curriculum length.
        adr_increments: Live curriculum level.
        robot_shader_subpaths: Robot material shaders to randomize.
        table_shader_subpath: The table's material shader to randomize, under the env prim.
        board: Fixture whose shaders are also randomized, or None.
        randomize_board_materials: Randomize the fixture's materials; requires a board.
        randomize_sphere_light: Randomize the per-env sphere light at reset.
        sim_io: Makes the cameras' sensors; None = Isaac Lab's.
    """

    def __init__(
        self,
        env: DexProgramEnv,
        *,
        tick: Tick,
        rig: ResolvedCameraRig,
        articulation: ArticulationSourceNode | None,
        allow_partial_newton: bool,
        texture_curriculum_full_from_start: bool,
        num_adr_increments: int,
        adr_increments: Ref,
        robot_shader_subpaths: tuple[str, ...],
        table_shader_subpath: str,
        board: FixtureSourceNode | None,
        randomize_board_materials: bool,
        randomize_sphere_light: bool = False,
        sim_io: CameraSim | None = None,
    ) -> None:
        cameras, renderer_cfg = rig.streams, rig.renderer_cfg
        if not cameras:
            raise ValueError("Vision requires at least one declared camera in cfg.cameras")
        if env.cfg.num_rerenders_on_reset != 0:
            raise ValueError(
                f"num_rerenders_on_reset={env.cfg.num_rerenders_on_reset}: the program env "
                "renders nothing on reset; a camera renders lazily when the observation reads "
                "it, after the step's resets, and a delay ring keeps exactly those frames "
                "(dextrah.nodes.delay)"
            )
        self.cameras = rig.make_cameras(env, tick=tick, articulation=articulation, sim_io=sim_io)
        # each frame output the readers wire: the source's, or its group's delay select's
        frames = {
            frame: getattr(self.cameras[name], frame)
            for name, stream in cameras.items()
            for frame in stream_frames(name, stream)
        }
        self.delays: dict[str, CameraDelayNode] = {}
        for first, delay_cfg in camera_delay_cfgs(cameras).items():
            self.delays[first], served = delayed(delay_cfg, env, camera_node(first), frames)
            frames.update(served)
        self.images: dict[str, Ref] = {}
        self.raw_images: dict[str, Ref] = {}
        self.masks: dict[str, Ref] = {}
        self.camera_records: dict[str, CameraRecord] = {}
        self.camera_pairs: list[tuple[str, str]] = []
        poses = rig.nominal_poses
        for name, stream in cameras.items():
            source = self.cameras[name]
            if "rgb" in stream.data_types:
                cfg = source.cfg
                link, pos, quat = poses[name]
                self.camera_records[raw_image_port(name)] = CameraRecord(
                    stream=name,
                    cell_camera=stream.camera,
                    mounted=link is not None,
                    link=link,
                    pos=list(pos),
                    quat_xyzw=list(quat),
                    height=cfg.img_height,
                    width=cfg.img_width,
                    intrinsic_matrix=None
                    if cfg.intrinsic_matrix is None
                    else [list(row) for row in cfg.intrinsic_matrix],
                    intrinsics_source_resolution=None
                    if cfg.intrinsics_source_resolution is None
                    else list(cfg.intrinsics_source_resolution),
                    focal_length_mm=cfg.focal_length_mm,
                    horizontal_aperture_mm=cfg.horizontal_aperture_mm,
                    **cfg.lens.record_fields(),
                )
                if stream.pair_with is not None:
                    self.camera_pairs.append(
                        (raw_image_port(stream.pair_with), raw_image_port(name))
                    )
                raw = frames[raw_image_port(name)]
                preproc = ImagePreprocNodeCfg(
                    flip=stream.flip, frame_height=stream.img_height
                ).make(image=raw, name=image_preproc_node(name))
                self.images[image_port(name)] = preproc.out
                self.raw_images[raw_image_port(name)] = raw
                if isinstance(stream.mask, DepthCameraMaskCfg):
                    self.masks[mask_port(name)] = frames[mask_port(name)]
            if "depth" in stream.data_types:
                self.images[depth_port(name)] = frames[depth_port(name)]
        if not self.raw_images:
            # Depth depends on geometry, so a depth-only rig needs no recoloring.
            return
        vr_cfg = VisualRandomizationNodeCfg(
            robot_shader_subpaths=robot_shader_subpaths,
            table_shader_subpath=table_shader_subpath,
            allow_partial_newton=allow_partial_newton,
            texture_curriculum_full_from_start=texture_curriculum_full_from_start,
            randomize_sphere_light=randomize_sphere_light,
            randomize_board_materials=randomize_board_materials,
            num_adr_increments=num_adr_increments,
            renderer_type=None if renderer_cfg is None else renderer_cfg.renderer_type,
        )
        if renderer_cfg is not None:
            vr_cfg.validate_renderer(renderer_cfg.renderer_type, node_name="visual_randomization")
        self.visual_randomization = vr_cfg.make(
            env,
            adr_increments=adr_increments,
            fixture=board if randomize_board_materials else None,
            # under newton_warp the node writes the textures through this camera renderer's
            # Newton sensor: the first declared RGB stream (the left eye where a rig has one,
            # as the stereo node's left camera was before). It exists (the return above).
            camera=self.cameras[
                next(name for name, stream in cameras.items() if "rgb" in stream.data_types)
            ],
        )

    def step(self) -> None:
        """Advance every delay ring: once per cycle, at its start (``pre_physics_step``)."""
        for delay in self.delays.values():
            delay.step()

    def policy_images(self) -> dict[str, torch.Tensor]:
        """Read policy images live in declaration order."""
        return {name: getattr(ref.node, ref.attr) for name, ref in self.images.items()}

    def policy_masks(self) -> dict[str, torch.Tensor]:
        """Read optional augmentation masks live at each camera's native size."""
        return {name: getattr(ref.node, ref.attr) for name, ref in self.masks.items()}
