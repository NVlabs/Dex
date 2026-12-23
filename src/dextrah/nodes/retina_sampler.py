"""The foveated image a deployed policy observes, sampled out of its camera's whole lens frame.

A robot's camera, and the sim plant's standing in for one, delivers its lens's whole frame. The
policy process samples the foveated image out of it at the gaze the policy published
(``RetinaSamplerNode``), through the retina training traces in the simulator
(``dextrah.nodes.scene.foveated_camera``). A task builds the sampler and the lens camera in a
stand-in scope (``dex_tensors.engine.stand_in``): training never renders the lens frame and
reads the traced foveated image in the sampler's place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode
from dextrah.sensors.foveated import FisheyeCalibration
from dextrah.sensors.retina_sampler import RetinaSampler, require_pool_res_mult


class RetinaSamplerNode(ComputeNode):
    """Each env's foveated image, sampled out of its lens frame at its gaze.

    Inputs: ``frame`` (num_envs, H, W, 3) uint8, the lens's frame at its calibrated size, and
    ``gaze_angles_deg`` (num_envs, 2), (tilt, pan) [deg] from the optical axis with up and left
    positive. Output: ``img_foveated_raw`` (num_envs, res, res, 3) uint8, zero where the lens
    sees nothing at that gaze.
    """

    def __init__(self, cfg: RetinaSamplerNodeCfg, *, frame: Ref, gaze_angles_deg: Ref) -> None:
        self.frame = frame
        self.gaze_angles_deg = gaze_angles_deg
        self.img_foveated_raw = OutTensor()
        device = self.info.device
        self._sampler = RetinaSampler(
            camera_model=cfg.camera_model,
            cmf_a_deg=cfg.cmf_a_deg,
            foveated_res=cfg.foveated_res,
            pool_enabled=cfg.pool_enabled,
            pool_res_mult=cfg.pool_res_mult,
            device=device,
        )
        # The retina's first pass costs some fifty of its later ones: it is paid at build, so
        # the tick that brings the first frame is not the one that overruns.
        height, width = self._sampler.image_size
        self._sampler(
            torch.zeros(1, height, width, 3, dtype=torch.uint8, device=device),
            torch.zeros(1, 2, device=device),
        )

    def compute(self) -> None:
        # The engine resolves each input Ref to its tensor on read.
        frame = cast(torch.Tensor, self.frame)
        gaze_angles_deg = cast(torch.Tensor, self.gaze_angles_deg)
        self.img_foveated_raw = self._sampler(frame, gaze_angles_deg)


@dataclass(kw_only=True)
class RetinaSamplerNodeCfg(NodeCfg):
    class_type = RetinaSamplerNode
    camera_model: FisheyeCalibration  # the lens whose frames are sampled
    cmf_a_deg: float  # the cortical magnification constant [deg]; smaller foveates harder
    foveated_res: int  # the foveated image's side [samples]
    # The foveated camera's pooling keys. On, the lens frame is read through a retina
    # ``pool_res_mult`` times as dense per side and each block of that many samples a side
    # averaged onto one of the foveated image's; off, one pixel is read per sample.
    pool_enabled: bool
    pool_res_mult: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.cmf_a_deg > 0.0:
            raise ValueError(f"cmf_a_deg must be positive, got {self.cmf_a_deg}.")
        if self.foveated_res <= 0:
            raise ValueError(f"foveated_res must be positive, got {self.foveated_res}.")
        require_pool_res_mult(self.pool_res_mult, pool_enabled=self.pool_enabled)
