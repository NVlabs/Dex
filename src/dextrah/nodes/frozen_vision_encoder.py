"""Frozen DINOv3 encoders that turn each env's image into patch tokens.

``FoveatedEncoderNode`` encodes a foveated image with a foveated DINOv3; ``ImageEncoderNode``
encodes a camera's whole image with a standard one. Either is a fixed function of its image,
so it runs once per step beside the env and the policy observes, stores and learns from its
tokens. Nothing here reads the simulator: the same node encodes a real camera's image.

The models come with ``fovi``'s ``models`` extra, imported where an encoder is loaded.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from dex_tensors.engine import NodeCfg, OutTensor, Ref
from torch import Tensor, nn

from dextrah.program.bases import ComputeNode
from dextrah.sensors.foveated import retina_sensor

if TYPE_CHECKING:
    from fovi.sensing.coords import SamplingCoords

HUB_PIN = re.compile(r"hf://(?P<repo>[\w.-]+/[\w.-]+)@(?P<commit>[0-9a-f]{40})")
CHECKPOINT_ARCH = "fovi_dinov3"
# The patches sit on the foveated image's own grid, the layout an ordinary image's patches have.
POSITION_SPACE = "cortical"
# Where the backbone's weights sit in a checkpoint of the whole classifier.
BACKBONE_PREFIX = "network.backbone."
# What a finished fovi training run leaves in its folder. fovi's loader would otherwise take a
# periodic checkpoint of an unfinished run without saying so.
RUN_FOLDER_FILES = ("resolved_config.yaml", "final_weights.pth")
DINOV3_LICENSE_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"


def patch_token_count(foveated_res: int, patch_size: int) -> int:
    """How many patch tokens a foveated image of side ``foveated_res`` gives.

    Raises:
        ValueError: The side is not a whole number of patches.
    """
    if foveated_res % patch_size:
        raise ValueError(
            f"a foveated image of side {foveated_res} is not a whole number of "
            f"{patch_size}-sample patches"
        )
    return (foveated_res // patch_size) ** 2


def preprocess_foveated_image(
    foveated_image: Tensor, field_mask: Tensor, mean: Tensor, std: Tensor
) -> Tensor:
    """Turn raw foveated images into the encoder's pixels.

    The samples outside the field of view are zeroed while the image is still in [0, 1],
    before the colour statistics are removed, so they reach the encoder as black does.

    Args:
        foveated_image: Raw foveated images, shape (N, R, R, 3), uint8.
        field_mask: True inside the retina's field of view, shape (1, 1, R, R).
        mean: The colour channels' mean in [0, 1], shape (1, 3, 1, 1).
        std: The colour channels' standard deviation in [0, 1], shape (1, 3, 1, 1).

    Returns:
        Pixels, shape (N, 3, R, R), float32.
    """
    image = foveated_image.permute(0, 3, 1, 2).float() / 255.0
    return (image * field_mask - mean) / std


def padded_patch_grid(img_height: int, img_width: int, patch_size: int) -> tuple[int, int]:
    """The (rows, columns) of patches an image gives once padded up to whole patches."""
    return -(-img_height // patch_size), -(-img_width // patch_size)


def preprocess_image(image: Tensor, mean: Tensor, std: Tensor, patch_size: int) -> Tensor:
    """Turn raw camera images into the encoder's pixels.

    The image is padded to whole patches after its colour statistics are removed, evenly on
    both sides (the odd row or column last), so the padding reaches the encoder as the mean
    colour does and not as black.

    Args:
        image: Raw images, shape (N, H, W, 3), uint8.
        mean: The colour channels' mean in [0, 1], shape (1, 3, 1, 1).
        std: The colour channels' standard deviation in [0, 1], shape (1, 3, 1, 1).
        patch_size: The side of a patch [px].

    Returns:
        Pixels, shape (N, 3, rows * patch_size, cols * patch_size), float32.
    """
    pixels = (image.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    height, width = pixels.shape[2:]
    rows, cols = padded_patch_grid(height, width, patch_size)
    pad_height, pad_width = rows * patch_size - height, cols * patch_size - width
    top, left = pad_height // 2, pad_width // 2
    return F.pad(pixels, (left, pad_width - left, top, pad_height - top))


def hub_pin(weights: str) -> re.Match[str]:
    """Parse a checkpoint reference into its Hub ``repo`` and ``commit``.

    Raises:
        ValueError: ``weights`` is not ``hf://<org>/<repo>@<40-hex commit>``. A branch or tag
            would let the checkpoint change under a run.
    """
    pin = HUB_PIN.fullmatch(weights)
    if pin is None:
        raise ValueError(f"weights must be hf://<org>/<repo>@<40-hex commit>, got {weights!r}")
    return pin


def check_foveated_weights(weights: str) -> None:
    """Check that ``weights`` names a foveated checkpoint: a Hub pin or a local folder.

    Raises:
        ValueError: ``weights`` is neither ``hf://<org>/<repo>@<40-hex commit>`` nor an
            absolute path. A branch or tag would let the checkpoint change under a run.
    """
    if not Path(weights).is_absolute() and HUB_PIN.fullmatch(weights) is None:
        raise ValueError(
            "weights must be hf://<org>/<repo>@<40-hex commit> or the absolute path of a "
            f"fovi training run's folder, got {weights!r}"
        )


def fetch_checkpoint(weights: str) -> Path:
    """Fetch a checkpoint into the Hugging Face cache.

    Args:
        weights: A model repo on Hugging Face at a commit, ``hf://<org>/<repo>@<40-hex commit>``.

    Returns:
        The checkpoint's folder.

    Raises:
        ValueError: ``weights`` is not a Hub pin.
    """
    from huggingface_hub import snapshot_download

    pin = hub_pin(weights)
    return Path(snapshot_download(pin["repo"], revision=pin["commit"]))


def print_dinov3_notice(weights: str) -> None:
    """Tell the user that ``weights`` is Meta's DINOv3 or built on it, and under what terms."""
    print(
        f"[frozen_vision_encoder] {weights} is Meta's DINOv3 or built on it, and is used under "
        f"the DINOv3 License ({DINOV3_LICENSE_URL}). THIRD_PARTY.md lists the terms of each "
        "checkpoint the tasks pin.",
        flush=True,
    )


def foveated_checkpoint_folder(weights: str) -> Path:
    """The folder of a foveated checkpoint: fetched from its Hub pin, or the local folder named.

    Raises:
        FileNotFoundError: ``weights`` is a path but not a folder, or the folder lacks a file
            of a finished fovi training run.
        RuntimeError: This Hugging Face account cannot read the pinned repo.
    """
    from huggingface_hub.errors import RepositoryNotFoundError

    path = Path(weights)
    if path.is_absolute():
        if not path.is_dir():
            raise FileNotFoundError(f"{weights} is not a fovi training run's folder")
        for name in RUN_FOLDER_FILES:
            if not (path / name).is_file():
                raise FileNotFoundError(
                    f"{weights} has no {name}: it is not a finished fovi training run's folder"
                )
        return path
    try:
        return fetch_checkpoint(weights)
    except RepositoryNotFoundError as error:
        raise RuntimeError(
            f"this Hugging Face account cannot read {weights}: the pretrained foveated encoder "
            "is not public yet. docs/manual/tutorial-fovidex.md says how to pretrain one with "
            "fovi and pass its run folder as the weights instead. The Hub raises the same error "
            "for a wrong repository name, a token without access to the repository and a gated "
            f"repository the account is not approved for: {error}"
        ) from error


def load_foveated_dinov3(weights: str, sensor: SamplingCoords, patch_size: int) -> nn.Module:
    """Load a foveated DINOv3 backbone that returns the patch tokens of ``sensor``'s foveated image.

    The checkpoint must have been trained on the retina's grid: its style, side, shell norm,
    field shape and patch size. Its field of view and magnification are not compared, because
    its patch positions are the grid's own and so do not depend on them.

    Args:
        weights: A fovi model repo on Hugging Face at a commit,
            ``hf://<org>/<repo>@<40-hex commit>``, or the absolute path of a fovi training
            run's folder (its ``resolved_config.yaml`` and ``final_weights.pth``).
        sensor: The retina whose foveated image the encoder will see.
        patch_size: The side of a patch [samples].

    Returns:
        The backbone on the CPU, frozen and in eval mode. Called on pixels (N, 3, R, R) it
        returns tokens (N, (R / patch_size)^2, D).

    Raises:
        ValueError: The checkpoint was not trained on this retina's grid.
        FileNotFoundError: ``weights`` is a path but not a finished fovi training run's folder.
        RuntimeError: This Hugging Face account cannot read the pinned repo.
    """
    from fovi.models.dinov3 import build_fovi_dinov3, configure_dinov3_positions
    from fovi.models.loading import load_config
    from omegaconf import open_dict
    from torch.nn.utils import parametrize

    print_dinov3_notice(weights)
    path = foveated_checkpoint_folder(weights)
    cfg, checkpoint, model_key = load_config(path.name, True, path.parent, device="cpu")
    trained = {
        "arch": cfg.model.arch,
        "style": cfg.saccades.mode,
        "side": cfg.saccades.resize_size,
        "radius_norm": cfg.saccades.radius_norm,
        "fov_type": cfg.saccades.fov_type,
        "patch_size": cfg.model.vit.patch_size,
        "positions": cfg.model.vit.position_coordinate_space,
    }
    needed = {
        "arch": CHECKPOINT_ARCH,
        "style": sensor.style,
        "side": sensor.resolution,
        "radius_norm": sensor.radius_norm,
        "fov_type": sensor.fov_type,
        "patch_size": patch_size,
        "positions": POSITION_SPACE,
    }
    if trained != needed:
        raise ValueError(f"{weights} was trained on {trained}; the foveated encoder needs {needed}")
    with open_dict(cfg):
        cfg.model.output_mode = "patch_tokens"
        if Path(weights).is_absolute():
            # A training run's config fetches Meta's gated base weights to start from; its
            # final weights already hold the whole backbone, so only the base's config is read.
            cfg.pretrained_model.load_weights = False
    model = build_fovi_dinov3(cfg, device="cpu")
    state = {}
    for name, value in checkpoint[model_key].items():
        name = name.removeprefix("module.")
        if name.startswith(BACKBONE_PREFIX):
            state[name.removeprefix(BACKBONE_PREFIX)] = value
    model.load_state_dict(state, strict=True)
    # The checkpoint holds its fine-tuning as low-rank terms beside the base weights; folded
    # into them, the frozen backbone is plain layers.
    for module in model.modules():
        if parametrize.is_parametrized(module):
            for name in tuple(module.parametrizations):
                parametrize.remove_parametrizations(module, name, leave_parametrized=True)
    configure_dinov3_positions(
        model,
        sensor_coords=sensor,
        patch_size=patch_size,
        position_coordinate_space=POSITION_SPACE,
    )
    return model.requires_grad_(False).eval()


def load_image_dinov3(
    weights: str, patch_size: int
) -> tuple[nn.Module, Sequence[float], Sequence[float]]:
    """Load a standard DINOv3 backbone and the colour statistics of its checkpoint's images.

    Args:
        weights: A ``transformers`` DINOv3 model repo on Hugging Face at a commit,
            ``hf://<org>/<repo>@<40-hex commit>``.
        patch_size: The side of a patch [px].

    Returns:
        The backbone on the CPU, frozen and in eval mode, and the mean and the standard
        deviation per colour channel its images had removed. Called with
        ``pixel_values`` (N, 3, H, W) of whole patches, the backbone's ``last_hidden_state``
        is (N, 1 + config.num_register_tokens + H * W / patch_size^2, D): the class token,
        the register tokens, then a token per patch.

    Raises:
        ValueError: ``weights`` is not a Hub pin, or the checkpoint has another patch size.
    """
    from transformers import AutoModel

    print_dinov3_notice(weights)
    path = fetch_checkpoint(weights)
    model = AutoModel.from_pretrained(path, local_files_only=True)
    if model.config.patch_size != patch_size:
        raise ValueError(
            f"{weights} has {model.config.patch_size}-pixel patches, not {patch_size} as the "
            "cfg states"
        )
    preprocessing = json.loads((path / "preprocessor_config.json").read_text())
    model = model.requires_grad_(False).eval()
    return model, preprocessing["image_mean"], preprocessing["image_std"]


def _check_token_width(weights: str, model: nn.Module, embed_dim: int) -> None:
    if model.config.hidden_size != embed_dim:
        raise ValueError(
            f"{weights} gives tokens of width {model.config.hidden_size}, not "
            f"{embed_dim} as the cfg states"
        )


def _colour_statistic(values: Sequence[float], device: torch.device) -> Tensor:
    """One value per colour channel, shaped (1, 3, 1, 1) to broadcast over pixels."""
    return torch.tensor(values, dtype=torch.float32, device=device).view(1, 3, 1, 1)


class FoveatedEncoderNode(ComputeNode):
    """Each env's foveated image as the patch tokens of a frozen foveated DINOv3.

    Input: ``foveated_image`` (num_envs, R, R, 3) uint8. Output: ``vision_tokens``
    (num_envs, (R / patch_size)^2, embed_dim) float32, computed in bfloat16.
    """

    def __init__(self, cfg: FoveatedEncoderNodeCfg, *, foveated_image: Ref) -> None:
        from fovi.utils import IMAGENET_MEAN, IMAGENET_STD

        self.foveated_image = foveated_image
        self.vision_tokens = OutTensor()
        device = torch.device(self.info.device)
        sensor = retina_sensor(cfg.retina_fov_deg, cfg.cmf_a_deg, cfg.foveated_res)
        model = load_foveated_dinov3(cfg.weights, sensor, cfg.patch_size)
        _check_token_width(cfg.weights, model, cfg.embed_dim)
        model = model.to(device)
        # The encoder is most of a looked-at step's time at thousands of envs; compiled, its
        # elementwise passes fuse. The first call compiles it for the env count.
        self._model = torch.compile(model) if cfg.compile else model
        self._field_mask = sensor.as_grid(sensor.valid_mask)[None, None].to(device)
        self._mean = _colour_statistic(IMAGENET_MEAN, device)
        self._std = _colour_statistic(IMAGENET_STD, device)
        self._device_type = device.type
        self._foveated_image_shape = (cfg.foveated_res, cfg.foveated_res, 3)

    def compute(self) -> None:
        if self.foveated_image.shape[1:] != self._foveated_image_shape:
            raise ValueError(
                f"the foveated image is {tuple(self.foveated_image.shape[1:])}, not "
                f"{self._foveated_image_shape}"
            )
        # no_grad, not inference_mode: the tokens go on to a policy that trains on them.
        with torch.no_grad(), torch.autocast(self._device_type, dtype=torch.bfloat16):
            pixels = preprocess_foveated_image(
                self.foveated_image, self._field_mask, self._mean, self._std
            )
            tokens = self._model(pixels)
        self.vision_tokens = tokens.float()


@dataclass(kw_only=True)
class FoveatedEncoderNodeCfg(NodeCfg):
    class_type = FoveatedEncoderNode
    # hf://<org>/<repo>@<40-hex commit>, a fovi model repo, or a fovi training run's folder
    weights: str
    retina_fov_deg: float  # the angle the retina spans [deg]
    cmf_a_deg: float  # the cortical magnification constant [deg]
    foveated_res: int  # the foveated image's side [samples]
    patch_size: int  # a patch's side [samples]
    embed_dim: int  # the tokens' width
    compile: bool  # run the encoder through torch.compile

    def __post_init__(self) -> None:
        super().__post_init__()
        check_foveated_weights(self.weights)
        for name in ("retina_fov_deg", "cmf_a_deg"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        for name in ("foveated_res", "patch_size", "embed_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        patch_token_count(self.foveated_res, self.patch_size)


class ImageEncoderNode(ComputeNode):
    """Each env's camera image as the patch tokens of a frozen standard DINOv3.

    Input: ``image`` (num_envs, img_height, img_width, 3) uint8. Output: ``vision_tokens``
    (num_envs, rows * cols, embed_dim) float32, one token per patch of the image padded to
    whole patches (``padded_patch_grid``), computed in bfloat16.
    """

    def __init__(self, cfg: ImageEncoderNodeCfg, *, image: Ref) -> None:
        self.image = image
        self.vision_tokens = OutTensor()
        device = torch.device(self.info.device)
        model, image_mean, image_std = load_image_dinov3(cfg.weights, cfg.patch_size)
        _check_token_width(cfg.weights, model, cfg.embed_dim)
        self._mean = _colour_statistic(image_mean, device)
        self._std = _colour_statistic(image_std, device)
        # The class token and the register tokens lead the backbone's sequence.
        self._prefix_tokens = 1 + model.config.num_register_tokens
        model = model.to(device)
        # The encoder is most of a step's time at this many tokens; compiled, its elementwise
        # passes fuse. The first call compiles it for the env count.
        self._model = torch.compile(model) if cfg.compile else model
        self._patch_size = cfg.patch_size
        self._device_type = device.type
        self._image_shape = (cfg.img_height, cfg.img_width, 3)

    def compute(self) -> None:
        if self.image.shape[1:] != self._image_shape:
            raise ValueError(f"the image is {tuple(self.image.shape[1:])}, not {self._image_shape}")
        # no_grad, not inference_mode: the tokens go on to a policy that trains on them.
        with torch.no_grad(), torch.autocast(self._device_type, dtype=torch.bfloat16):
            pixels = preprocess_image(self.image, self._mean, self._std, self._patch_size)
            tokens = self._model(pixel_values=pixels).last_hidden_state
        self.vision_tokens = tokens[:, self._prefix_tokens :].float()


@dataclass(kw_only=True)
class ImageEncoderNodeCfg(NodeCfg):
    class_type = ImageEncoderNode
    weights: str  # hf://<org>/<repo>@<40-hex commit>, a transformers DINOv3 model repo
    img_height: int  # the image's rows [px]
    img_width: int  # the image's columns [px]
    patch_size: int  # a patch's side [px]
    embed_dim: int  # the tokens' width
    compile: bool  # run the encoder through torch.compile

    def __post_init__(self) -> None:
        super().__post_init__()
        hub_pin(self.weights)
        for name in ("img_height", "img_width", "patch_size", "embed_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
