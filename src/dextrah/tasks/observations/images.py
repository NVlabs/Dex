"""Image preprocessing for policy observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from dex_tensors.engine import NodeCfg, OutTensor, Ref

from dextrah.program.bases import ComputeNode, MonoImagePreproc


class ImagePreprocNode(ComputeNode, MonoImagePreproc):
    """One raw frame -> one policy image: BHWC uint8 -> BCHW float [0, 1], rotated 180 degrees when
    ``cfg.flip`` says so, at the frame's own size — the program students encode each
    camera on its own, so no stream is padded to stack with another. DEPLOYABLE — the
    same conversion runs on the robot against the camera driver's raw frames, and the
    robot's camera preview calls ``policy_image`` on them in every mode."""

    def __init__(self, cfg: ImagePreprocNodeCfg, *, image: Ref) -> None:
        self.image = image
        self.out = OutTensor()

    def compute(self) -> None:
        if self.image.shape[1] != self.cfg.frame_height:
            raise ValueError(
                f"the frame has {self.image.shape[1]} rows, cfg.frame_height={self.cfg.frame_height}"
            )
        self.out = self.policy_image(self.image)

    def policy_image(self, frame: torch.Tensor) -> torch.Tensor:
        """``frame`` (BHWC uint8) as this stream's policy image, computing no node."""
        image = frame.permute(0, 3, 1, 2).float() / 255.0
        if self.cfg.flip == "rotate180":
            image = torch.flip(image, dims=(2, 3))
        return image


@dataclass(kw_only=True)
class ImagePreprocNodeCfg(NodeCfg):
    class_type = ImagePreprocNode
    flip: str  # "none" | "rotate180", the camera's mounting
    frame_height: int  # rows of the raw frame (the camera's img_height)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.flip not in ("none", "rotate180"):
            raise ValueError(f"flip must be 'none' or 'rotate180' (got {self.flip!r})")
        height = self.frame_height
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"frame_height must be a positive int (got {height!r})")
