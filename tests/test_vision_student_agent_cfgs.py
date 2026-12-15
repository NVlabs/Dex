"""Every dex-rl vision student cfg switches each image augmentation part as its env allows.

dex-rl's ``parse_image_augmentation_cfg`` refuses an ``embedding.augmentation`` block that
lacks a part or its bool ``enabled``, but only when the student is built: on the cluster,
after the env. Background replacement pastes over depth-masked pixels, so it needs the env's
``mask_<side>`` aux outputs. The glob catches new student cfgs without a hand-maintained list.
"""

from pathlib import Path

import pytest
from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
ENVS = REPO_ROOT / "src" / "dextrah" / "envs"
PARTS = ("color", "motion_blur", "background")
# The depth student sees no RGB, so every part is off.
DEPTH_CFGS = {Path("src/dextrah/envs/kuka_allegro/lift/agents/dex_rl_dagger_depth_cfg.yaml")}
# The fisheye wrist stream renders no depth to mask, so that student leaves background
# replacement off, and so does the Droid lift student, as the existing Droid students trained.
NO_BACKGROUND_CFGS = DEPTH_CFGS | {
    Path("src/dextrah/envs/rizon_sharpa/lift/agents/dex_rl_dagger_fisheye_wrist_cfg.yaml"),
    Path("src/dextrah/envs/droid/lift/agents/dex_rl_dagger_cfg.yaml"),
}


def _student_cfgs() -> dict[Path, dict]:
    students = {}
    for path in sorted(ENVS.glob("**/agents/dex_rl_*.yaml")):
        if "dagger" not in path.stem and "distill" not in path.stem:
            continue
        cfg = load_dex_rl_cfg(config_path=str(path), algorithm="dagger")
        if cfg.get("algo_cfg", {}).get("vision_obs_keys"):
            students[path.relative_to(REPO_ROOT)] = cfg
    return students


VISION_STUDENT_CFGS = _student_cfgs()


def test_glob_finds_the_committed_vision_student_cfgs() -> None:
    assert len(VISION_STUDENT_CFGS) == 9, sorted(VISION_STUDENT_CFGS)
    assert NO_BACKGROUND_CFGS <= set(VISION_STUDENT_CFGS)


@pytest.mark.parametrize("relative_path", sorted(VISION_STUDENT_CFGS), ids=str)
def test_vision_student_switches_every_augmentation_part(relative_path: Path) -> None:
    augmentation = VISION_STUDENT_CFGS[relative_path]["embedding"]["augmentation"]
    enabled = {part: augmentation[part]["enabled"] for part in PARTS}
    assert all(isinstance(value, bool) for value in enabled.values()), enabled
    rgb = relative_path not in DEPTH_CFGS
    assert enabled == {
        "color": rgb,
        "motion_blur": rgb,
        "background": relative_path not in NO_BACKGROUND_CFGS,
    }
