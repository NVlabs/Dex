"""Tests for the frozen vision encoders: the foveated image's (its preprocessing, its cfg and
the retina's field) and a whole camera image's (its padding, its cfg and its tokens)."""

from pathlib import Path

import pytest
import torch
from dex_tensors.engine import build, external

from dextrah.nodes.frozen_vision_encoder import (
    FoveatedEncoderNodeCfg,
    ImageEncoderNodeCfg,
    load_foveated_dinov3,
    load_image_dinov3,
    padded_patch_grid,
    patch_token_count,
    preprocess_foveated_image,
    preprocess_image,
)
from dextrah.program.bases import Info
from dextrah.sensors.foveated import retina_sensor
from tests.program.conftest import VISION_TOKEN_WIDTH

COMMIT = "0123456789abcdef0123456789abcdef01234567"
PIN = f"hf://fovi-pytorch/fovi-dinov3@{COMMIT}"
WANDB_URI = "wandb://entity/project/run#weights.pth"
LICENSE_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"
FIELDS = dict(
    weights=PIN,
    retina_fov_deg=90.0,
    cmf_a_deg=3.0,
    foveated_res=128,
    patch_size=16,
    embed_dim=384,
    compile=False,
)


def test_token_count_is_the_patch_grid() -> None:
    assert patch_token_count(128, 16) == 64
    with pytest.raises(ValueError, match="not a whole number of 16-sample patches"):
        patch_token_count(130, 16)


def test_preprocessing_blacks_out_the_field_then_removes_the_colour_statistics() -> None:
    foveated_image = torch.zeros(1, 2, 2, 3, dtype=torch.uint8)
    foveated_image[0, 0, 0] = torch.tensor([255, 0, 51])
    foveated_image[0, 1, 1] = torch.tensor([255, 255, 255])
    field_mask = torch.tensor([[[[True, True], [True, False]]]])
    mean = torch.tensor([0.5, 0.25, 0.1]).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.25, 0.1]).view(1, 3, 1, 1)

    pixels = preprocess_foveated_image(foveated_image, field_mask, mean, std)

    assert pixels.shape == (1, 3, 2, 2) and pixels.dtype == torch.float32
    # (value - mean) / std per channel, at the sample's row and column.
    torch.testing.assert_close(pixels[0, :, 0, 0], torch.tensor([1.0, -1.0, 1.0]))
    # A white sample outside the field reads as a black one inside it does.
    torch.testing.assert_close(pixels[0, :, 1, 1], pixels[0, :, 0, 1])
    torch.testing.assert_close(pixels[0, :, 1, 1], torch.tensor([-1.0, -1.0, -1.0]))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"weights": "fovi-dinov3"}, "must be hf://<org>/<repo>@<40-hex commit> or the absolute"),
        ({"weights": WANDB_URI}, "training run's folder, got 'wandb://"),
        # A relative folder would depend on where the run starts.
        ({"weights": "runs/fovi-dinov3"}, "or the absolute path of a fovi training run's folder"),
        # A Hub branch, tag or short hash can move; only a whole commit fixes the bytes.
        ({"weights": "hf://fovi-pytorch/fovi-dinov3@main"}, "must be hf://<org>/<repo>@"),
        ({"weights": f"hf://fovi-pytorch/fovi-dinov3@{COMMIT[:12]}"}, "must be hf://<org>/<repo>@"),
        ({"weights": f"hf://fovi-dinov3@{COMMIT}"}, "must be hf://<org>/<repo>@"),
        ({"weights": f"{PIN}/backbone"}, "must be hf://<org>/<repo>@"),
        ({"retina_fov_deg": 0.0}, "retina_fov_deg must be positive"),
        ({"cmf_a_deg": -1.0}, "cmf_a_deg must be positive"),
        ({"embed_dim": 0}, "embed_dim must be positive"),
        ({"foveated_res": 120}, "not a whole number of 16-sample patches"),
    ],
)
def test_node_cfg_refuses_invalid_values(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FoveatedEncoderNodeCfg(**{**FIELDS, **overrides})


def test_node_cfg_takes_a_training_run_folder() -> None:
    assert FoveatedEncoderNodeCfg(**{**FIELDS, "weights": "/runs/fovi-dinov3"}).weights == (
        "/runs/fovi-dinov3"
    )


def test_loader_refuses_a_missing_run_folder_without_fetching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("fovi.models", reason="the encoder's model needs fovi's models extra")
    import huggingface_hub

    def snapshot_download(repo_id: str, *, revision: str) -> str:
        raise AssertionError("a local folder must not be fetched")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    missing = tmp_path / "no-run"
    with pytest.raises(FileNotFoundError, match="is not a fovi training run's folder"):
        load_foveated_dinov3(str(missing), retina_sensor(96.7, 3.483, 128), 16)


@pytest.mark.parametrize(
    ("present", "absent"),
    [
        # An interrupted run leaves only its periodic checkpoint, which fovi would load.
        (("resolved_config.yaml", "model.pth"), "final_weights.pth"),
        (("final_weights.pth",), "resolved_config.yaml"),
    ],
)
def test_loader_refuses_an_unfinished_run_folder(
    tmp_path: Path, present: tuple[str, ...], absent: str
) -> None:
    pytest.importorskip("fovi.models", reason="the encoder's model needs fovi's models extra")
    for name in present:
        (tmp_path / name).touch()
    with pytest.raises(
        FileNotFoundError, match=f"{tmp_path} has no {absent}: it is not a finished"
    ):
        load_foveated_dinov3(str(tmp_path), retina_sensor(96.7, 3.483, 128), 16)


def test_loader_builds_a_run_folder_without_fetching_the_base_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A training run's config asks for Meta's base weights; its final weights replace them."""
    pytest.importorskip("fovi.models", reason="the encoder's model needs fovi's models extra")
    import fovi.models.dinov3
    from omegaconf import OmegaConf

    sensor = retina_sensor(96.7, 3.483, 128)
    base = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
    config = {
        "model": {
            "arch": "fovi_dinov3",
            "vit": {"patch_size": 16, "position_coordinate_space": "cortical"},
        },
        "saccades": {
            "mode": sensor.style,
            "resize_size": sensor.resolution,
            "radius_norm": sensor.radius_norm,
            "fov_type": sensor.fov_type,
            "cmf_a": 3.483,
        },
        "pretrained_model": {"path": base, "load_weights": True},
    }
    OmegaConf.save(OmegaConf.create(config), tmp_path / "resolved_config.yaml")
    torch.save({"state_dict": {}}, tmp_path / "final_weights.pth")

    class Loaded(Exception):
        pass

    def load_dinov3(path: str, device: str, pretrained: bool) -> None:
        raise Loaded(path, pretrained)

    monkeypatch.setattr(fovi.models.dinov3, "load_dinov3", load_dinov3)
    with pytest.raises(Loaded) as loaded:
        load_foveated_dinov3(str(tmp_path), sensor, 16)
    assert loaded.value.args == (base, False)


def test_loader_says_an_unreadable_pin_is_not_public_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A private or unreleased repo answers 401; the error points at pretraining one with fovi.

    The Hub answers the same for a typo or a token without access, so the error names those
    causes too and carries the Hub's own message.
    """
    pytest.importorskip("fovi.models", reason="the encoder's model needs fovi's models extra")
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    def snapshot_download(repo_id: str, *, revision: str) -> str:
        request = httpx.Request("GET", f"https://huggingface.co/api/models/{repo_id}")
        raise RepositoryNotFoundError(
            "401 Repository Not Found", response=httpx.Response(401, request=request)
        )

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(RuntimeError, match="not public yet.*tutorial-fovidex.md") as raised:
        load_foveated_dinov3(PIN, retina_sensor(96.7, 3.483, 128), 16)
    message = str(raised.value)
    assert "a wrong repository name, a token without access" in message
    assert "a gated repository the account is not approved for" in message
    assert message.endswith(str(raised.value.__cause__))
    assert "401 Repository Not Found" in message
    assert isinstance(raised.value.__cause__, RepositoryNotFoundError)


def test_loader_fetches_the_repo_at_the_pinned_commit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The commit reaches the download: without it the fetch would follow the repo's branch.

    Each loader names the DINOv3 License before it downloads anything.
    """
    pytest.importorskip("fovi.models", reason="the encoder's model needs fovi's models extra")
    import huggingface_hub

    class Fetched(Exception):
        pass

    def snapshot_download(repo_id: str, *, revision: str) -> str:
        raise Fetched(repo_id, revision)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(Fetched) as fetched:
        load_foveated_dinov3(PIN, retina_sensor(96.7, 3.483, 128), 16)
    assert fetched.value.args == ("fovi-pytorch/fovi-dinov3", COMMIT)
    notice = capsys.readouterr().out
    assert f"{PIN} is Meta's DINOv3 or built on it" in notice
    assert f"DINOv3 License ({LICENSE_URL})" in notice
    assert "THIRD_PARTY.md" in notice
    # The whole-image encoder's checkpoint is fetched the same way.
    with pytest.raises(Fetched) as fetched:
        load_image_dinov3(IMAGE_PIN, 16)
    assert fetched.value.args == ("facebook/dinov3", COMMIT)
    notice = capsys.readouterr().out
    assert f"{IMAGE_PIN} is Meta's DINOv3 or built on it" in notice
    assert f"DINOv3 License ({LICENSE_URL})" in notice
    assert "THIRD_PARTY.md" in notice


def test_field_mask_is_the_disc_inscribed_in_the_foveated_image() -> None:
    pytest.importorskip("fovi")
    res = 128
    sensor = retina_sensor(96.7, 3.483, res)

    mask = sensor.as_grid(sensor.valid_mask)

    assert mask.shape == (res, res)
    assert not mask[0, 0] and not mask[-1, -1] and mask[res // 2, res // 2]
    assert mask[res // 2, 0] and mask[0, res // 2]
    # A disc inscribed in a square covers pi / 4 of it.
    assert float(mask.float().mean()) == pytest.approx(torch.pi / 4.0, abs=0.01)


IMAGE_PIN = f"hf://facebook/dinov3@{COMMIT}"
IMAGE_FIELDS = dict(
    weights=IMAGE_PIN, img_height=300, img_width=480, patch_size=16, embed_dim=384, compile=False
)


def test_an_image_is_padded_up_to_whole_patches() -> None:
    # 300 rows are 18.75 patches of 16: four rows of padding make 19.
    assert padded_patch_grid(300, 480, 16) == (19, 30)
    assert padded_patch_grid(128, 128, 16) == (8, 8)


def test_image_preprocessing_removes_the_colour_statistics_then_pads_evenly_with_zeros() -> None:
    image = torch.zeros(1, 2, 3, 3, dtype=torch.uint8)
    image[0, 1, 2] = torch.tensor([255, 0, 51])
    mean = torch.tensor([0.5, 0.25, 0.1]).view(1, 3, 1, 1)
    std = torch.tensor([0.5, 0.25, 0.1]).view(1, 3, 1, 1)

    pixels = preprocess_image(image, mean, std, patch_size=4)

    # Two rows short of a patch: one above and one below. One column short: on the right.
    assert pixels.shape == (1, 3, 4, 4) and pixels.dtype == torch.float32
    torch.testing.assert_close(pixels[0, :, 2, 2], torch.tensor([1.0, -1.0, 1.0]))
    # A black pixel of the image is not zero once its colour statistics are removed...
    torch.testing.assert_close(pixels[0, :, 1, 0], torch.tensor([-1.0, -1.0, -1.0]))
    # ...and the padding is: the encoder reads it as the mean colour.
    padding = torch.ones(4, 4, dtype=torch.bool)
    padding[1:3, :3] = False
    assert (pixels[0, :, padding] == 0.0).all()
    assert (pixels[0, :, ~padding] != 0.0).all()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"weights": WANDB_URI}, "must be hf://<org>/<repo>@<40-hex commit>, got 'wandb://"),
        ({"weights": "hf://facebook/dinov3@main"}, "must be hf://<org>/<repo>@<40-hex commit>"),
        ({"img_height": 0}, "img_height must be positive"),
        ({"img_width": -480}, "img_width must be positive"),
        ({"patch_size": 0}, "patch_size must be positive"),
        ({"embed_dim": 0}, "embed_dim must be positive"),
    ],
)
def test_image_node_cfg_refuses_invalid_values(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ImageEncoderNodeCfg(**{**IMAGE_FIELDS, **overrides})


def _image_tokens(image: torch.Tensor, **overrides: object) -> torch.Tensor:
    """The tokens an image encoder node gives ``image`` (N, H, W, 3), on the CPU stand-in."""
    with build("image_encoder", info=Info(image.shape[0], "cpu")) as graph:
        source = external("image", shape=tuple(image.shape), dtype=torch.uint8)
        encoder = ImageEncoderNodeCfg(**{**IMAGE_FIELDS, **overrides}).make(image=source)
    source.set(image)
    graph.reset()
    return encoder.vision_tokens


def test_image_encoder_gives_one_token_per_patch_of_the_padded_image() -> None:
    image = torch.zeros(2, 300, 480, 3, dtype=torch.uint8)
    # The stand-in's tokens are its patches' means: white in the image's top left patch.
    image[1, :14, :16] = 255

    tokens = _image_tokens(image)

    assert tokens.shape == (2, 19 * 30, VISION_TOKEN_WIDTH) and tokens.dtype == torch.float32
    torch.testing.assert_close(tokens[0, 1:], tokens[1, 1:])
    # Two of that patch's 16 rows are padding, which is zero.
    assert tokens[1, 0, 0] > tokens[0, 0, 0]
    assert float(tokens[0, 0, 0]) == pytest.approx(float(tokens[0, 30, 0]) * 14 / 16, rel=1e-3)


def test_image_encoder_refuses_an_image_of_another_size_or_a_checkpoint_of_another_width() -> None:
    with pytest.raises(ValueError, match=r"the image is \(100, 160, 3\), not \(300, 480, 3\)"):
        _image_tokens(torch.zeros(2, 100, 160, 3, dtype=torch.uint8))
    with pytest.raises(ValueError, match=rf"gives tokens of width {VISION_TOKEN_WIDTH}, not 768"):
        _image_tokens(torch.zeros(2, 300, 480, 3, dtype=torch.uint8), embed_dim=768)
