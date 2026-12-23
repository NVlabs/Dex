"""Robot cells: calibration, articulation, FK, validation and Kit-free imports."""

import copy
import importlib.resources
import math
import runpy
import subprocess
import sys
from dataclasses import MISSING, asdict, fields

import numpy as np
import pytest
import torch
import yaml
from dex_tensors.engine import build
from isaaclab.sim.spawners.from_files import MjcfFileCfg, UrdfFileCfg
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg
from pxr import Usd
from scipy.spatial.transform import Rotation

from dextrah.assets.droid.droid import DROID_FR3_CFG
from dextrah.assets.kuka_allegro.kuka_allegro import KUKA_ALLEGRO_CFG
from dextrah.assets.rizon_sharpa.rizon_sharpa import (
    RIZON4S_SHARPA_CFG,
    RIZON4S_SHARPA_VELOCITY_LIMITS,
)
from dextrah.assets.tree_paths import SCENE_OBJECTS_TREE, tree_file
from dextrah.compat.isaaclab_cfg import ArticulationCfg
from dextrah.nodes.kinematics import ConstantsNodeCfg
from dextrah.program.bases import Info
from dextrah.robots import ROBOT_CELLS, robot_cell
from dextrah.robots.base import RobotProfile, create_action_layout
from dextrah.robots.cell import (
    ContactRigCfg,
    FixedBaseCfg,
    FixedCameraCfg,
    FkPointOffsetCfg,
    FloatingBaseCfg,
    HandPcaCfg,
    HandRigCfg,
    MountedCameraCfg,
    RobotCellCfg,
    TableWorldCfg,
    active_hand,
    arm_spawn_y,
    env_arm_blocks,
    env_arm_index,
    table_world,
)
from dextrah.robots.droid import camera_calibration as droid_cal
from dextrah.robots.droid import camera_intrinsics as droid_intr
from dextrah.robots.droid import constants as droid_constants
from dextrah.robots.droid.cell import DROID_FR3_CELL
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG
from dextrah.robots.kuka_allegro import camera_calibration as ka_cal
from dextrah.robots.kuka_allegro import cell as ka_cell
from dextrah.robots.kuka_allegro import constants as ka_constants
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.robots.rizon_sharpa import camera_calibration as rs_cal
from dextrah.robots.rizon_sharpa import camera_intrinsics as rs_intr
from dextrah.robots.rizon_sharpa import cell as rs_cell
from dextrah.robots.rizon_sharpa import constants as rs_constants
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.robots.rizon_sharpa.constants import (
    RIZON_FINGER_BODIES,
    RIZON_FINGER_ORDER,
)
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG
from dextrah.sensors.camera import OpenCvFisheyeLens, PinholeLens
from tests.test_helpers import make_dual_arm_profile

CELLS = {name: robot_cell(name) for name in ROBOT_CELLS}
# The cells whose hands carry a synergy basis: their profiles ship pose_pca. The Droid's
# parallel gripper has none and ships pose.
PCA_CELLS = {
    name: cell
    for name, cell in CELLS.items()
    if all(hand.pca is not None for hand in cell.hands.values())
}


def _is_missing(value: object) -> bool:
    # configclass deepcopies MISSING, so the sentinel is recognized by type, not identity.
    return isinstance(value, type(MISSING))


def _unset_fields(cfg: object, prefix: str) -> list[str]:
    return [f"{prefix}{f.name}" for f in fields(cfg) if _is_missing(getattr(cfg, f.name))]


# The Kit roots a deploy machine lacks and the finder that refuses them, plus pxr:
# importing a cell module parses no USD. tests/test_kit_free_deploy_surface.py lets
# usd-core's pxr load, because its scaffold builds a USD profile's model.
_KIT_ROOTS = ("isaaclab", "isaacsim", "omni", "carb", "pxr")
_BLOCKED = "BLOCKED Kit import: "
_KIT_BLOCKER = f"""
import sys

class _KitBlocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {_KIT_ROOTS!r}:
            raise ImportError({_BLOCKED!r} + name)
        return None

sys.meta_path.insert(0, _KitBlocker())
"""


class KitImported(Exception):
    """A module reached a Kit package directly instead of through ``dextrah.compat``."""


def _import_without_kit(module: str) -> subprocess.CompletedProcess[str]:
    """Import ``module`` in a fresh interpreter with every Kit root made unimportable."""
    code = _KIT_BLOCKER + f"import {module}\n"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)


def _assert_same_articulation(cell_cfg: ArticulationCfg, source_cfg: ArticulationCfg) -> None:
    """The asset cfg leaves ``prim_path`` MISSING for the scene to set; deepcopied MISSING
    sentinels compare by identity, so equality is taken with the path filled on both."""
    assert _is_missing(cell_cfg.prim_path)
    assert _is_missing(source_cfg.prim_path)
    assert asdict(cell_cfg.replace(prim_path="/World/Robot")) == asdict(
        source_cfg.replace(prim_path="/World/Robot")
    )


# ── every cell ──


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_cell_states_every_field(cell: RobotCellCfg) -> None:
    """No field is left MISSING, in the cell or in a camera, hand, rig or world it records: a
    cell that omits a rig says ``None``."""
    unset = _unset_fields(cell, "")
    for key, camera in cell.cameras.items():
        unset += _unset_fields(camera, f"cameras[{key}].")
    for arm, hand in cell.hands.items():
        unset += _unset_fields(hand, f"hands[{arm}].")
        for rig_name in ("pca", "contacts", "tactile"):
            rig = getattr(hand, rig_name)
            if rig is not None:
                unset += _unset_fields(rig, f"hands[{arm}].{rig_name}.")
        if not _is_missing(hand.fk_point_offsets):
            for i, offset in enumerate(hand.fk_point_offsets):
                unset += _unset_fields(offset, f"hands[{arm}].fk_point_offsets[{i}].")
    if cell.world is not None:
        unset += _unset_fields(cell.world, "world.")
    assert unset == []


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_cell_is_indexed_by_its_profile_name(cell: RobotCellCfg) -> None:
    assert robot_cell(cell.profile_cfg.name) is cell


def test_index_holds_the_robot_constants() -> None:
    assert robot_cell("droid_fr3") is DROID_FR3_CELL
    assert robot_cell("kuka_allegro") is KUKA_ALLEGRO_CELL
    assert robot_cell("rizon4s_sharpa") is RIZON_SHARPA_CELL
    assert set(PCA_CELLS) == {"kuka_allegro", "rizon4s_sharpa"}


def test_index_refuses_an_unindexed_robot() -> None:
    with pytest.raises(
        ValueError,
        match=r"robot 'no_such_robot' has no cell; .*names \['droid_fr3', 'kuka_allegro', ",
    ):
        robot_cell("no_such_robot")


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_hands_are_keyed_by_the_profile_arms(cell: RobotCellCfg) -> None:
    assert sorted(cell.hands) == sorted(arm.name for arm in cell.profile_cfg.arm_configs)
    assert all(isinstance(hand, HandRigCfg) for hand in cell.hands.values())


def test_cell_refuses_hands_not_keyed_by_arm() -> None:
    hand = KUKA_ALLEGRO_CELL.hands["primary"]
    with pytest.raises(
        ValueError, match=r"hands \['left'\] must be keyed by the profile's arms \['primary'\]"
    ):
        KUKA_ALLEGRO_CELL.replace(hands={"left": hand})
    with pytest.raises(ValueError, match="one hand per arm"):
        KUKA_ALLEGRO_CELL.replace(hands={})


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_base_kind_is_declared(cell: RobotCellCfg) -> None:
    """Every robot in the index stands on a fixed base today; the pose stays the profile's."""
    assert isinstance(cell.base, FixedBaseCfg)
    assert fields(FixedBaseCfg) == ()


def test_active_hand_is_the_one_active_arms_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    assert active_hand(KUKA_ALLEGRO_PROFILE_CFG) is KUKA_ALLEGRO_CELL.hands["primary"]
    cspace = RIZON_SHARPA_PROFILE_CFG.replace(action_mode="cspace")
    assert active_hand(cspace) is RIZON_SHARPA_CELL.hands["primary"]
    profile = make_dual_arm_profile().cfg.replace(name="kuka_allegro")
    hand = KUKA_ALLEGRO_CELL.hands["primary"]
    cell = KUKA_ALLEGRO_CELL.replace(
        profile_cfg=profile, hands={"left": hand, "right": hand.replace(palm_body="other_palm")}
    )
    monkeypatch.setattr(ka_cell, "KUKA_ALLEGRO_CELL", cell)
    assert active_hand(profile.replace(active_arms=0)) is cell.hands["left"]
    assert active_hand(profile.replace(active_arms=1)) is cell.hands["right"]


def test_active_hand_refuses_an_unindexed_robot_and_two_arms() -> None:
    with pytest.raises(ValueError, match=r"robot 'unindexed' has no cell"):
        active_hand(KUKA_ALLEGRO_PROFILE_CFG.replace(name="unindexed"))
    with pytest.raises(
        ValueError, match=r"the task drives arms \[0, 1\]; a task drives one active arm"
    ):
        active_hand(make_dual_arm_profile().cfg.replace(name="kuka_allegro"))


@pytest.mark.parametrize("active_arms", [[0.5], ["1"], [True], [0, 1.0]])
def test_shared_constants_refuse_malformed_profile_arm_lists(
    active_arms: list[int | float | str],
) -> None:
    """Profile decoding must not turn malformed indices into valid node inputs."""
    with pytest.raises(TypeError, match="active_arms"):
        profile = RobotProfile(RIZON_SHARPA_PROFILE_CFG.replace(active_arms=active_arms))
        with build("invalid_arm_tags", profile=profile, info=Info(4, "cpu")):
            constants = ConstantsNodeCfg().make()
        _ = constants.active_arm_one_hot


@pytest.mark.parametrize("name", PCA_CELLS)
def test_active_hand_and_the_action_layout_read_one_index_entry(name: str, monkeypatch) -> None:
    """The hand a task drives and the pose_pca limits its actions lerp into come from the same
    robots-index entry: a changed entry reaches both, so a basis and limits from two sources
    cannot be paired."""
    module, constant = ROBOT_CELLS[name]
    changed = copy.deepcopy(robot_cell(name))
    pca = changed.hands["primary"].pca
    pca.limits[0][0] += 0.125
    pca.eigenvectors[0][0] += 0.125
    monkeypatch.setattr(importlib.import_module(module), constant, changed)
    assert active_hand(changed.profile_cfg).pca is pca
    layout = create_action_layout(RobotProfile(changed.profile_cfg)).arm_layouts[0]
    assert layout.hand_limits is pca.limits


def test_table_world_refuses_no_world_and_accepts_a_floating_base() -> None:
    assert table_world(KUKA_ALLEGRO_CELL) is KUKA_ALLEGRO_CELL.world
    with pytest.raises(ValueError, match=r"cell 'kuka_allegro' records no table world"):
        table_world(KUKA_ALLEGRO_CELL.replace(world=None))
    floating = KUKA_ALLEGRO_CELL.replace(base=FloatingBaseCfg())
    assert table_world(floating) is floating.world


@pytest.mark.parametrize("base", ("fixed", FixedBaseCfg, None))
def test_cell_refuses_a_base_that_is_not_a_base_kind(base: object) -> None:
    with pytest.raises(TypeError, match="base is a FixedBaseCfg or a FloatingBaseCfg"):
        KUKA_ALLEGRO_CELL.replace(base=base)


def _spawn_stating_the_root(field: str, fix_root_link: bool | None) -> ArticulationCfg:
    """KA's robot cfg with ``fix_root_link`` stated in one of the spawner's spellings: the
    legacy articulation cfg's field, or the spawner's own beside no props, one fragment, a
    fragment list or a pattern mapping (which have no such field)."""
    robot_cfg = copy.deepcopy(KUKA_ALLEGRO_CELL.robot_cfg)
    spawn = robot_cfg.spawn
    if field == "legacy":
        spawn.articulation_props.fix_root_link = fix_root_link
        return robot_cfg
    spawn.fix_root_link = fix_root_link
    spawn.articulation_props = {
        "none": None,
        "fragment": PhysxArticulationCfg(enabled_self_collisions=False),
        "fragments": [PhysxArticulationCfg(enabled_self_collisions=False)],
        "mapping": {"": [PhysxArticulationCfg(enabled_self_collisions=False)]},
    }[field]
    return robot_cfg


@pytest.mark.parametrize("field", ("legacy", "none", "fragment", "fragments", "mapping"))
@pytest.mark.parametrize("base", (FixedBaseCfg(), FloatingBaseCfg()), ids=("fixed", "floating"))
@pytest.mark.parametrize("fix_root_link", (True, False, None))
def test_cell_base_kind_agrees_with_the_articulation_root(
    field: str, base: object, fix_root_link: bool | None
) -> None:
    """``fix_root_link``, in either spelling the spawner reads, states the root the base kind
    states; ``None`` (KA and RS) defers to the USD and pairs with either kind."""
    robot_cfg = _spawn_stating_the_root(field, fix_root_link)
    if fix_root_link is None or fix_root_link == isinstance(base, FixedBaseCfg):
        assert type(KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base).base) is type(base)
        return
    with pytest.raises(
        ValueError, match=rf"fix_root_link={fix_root_link}; the two state the same root"
    ):
        KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base)


def test_cell_base_kind_agrees_with_both_spellings_of_the_root() -> None:
    """With a legacy articulation cfg the spawner ignores its own ``fix_root_link``; a
    contradiction there is still refused, never left to read as the root."""
    robot_cfg = _spawn_stating_the_root("legacy", None)
    robot_cfg.spawn.fix_root_link = True
    with pytest.raises(ValueError, match=r"spawn\.fix_root_link=True; the two state the same root"):
        KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=FloatingBaseCfg())


@pytest.mark.parametrize("spawner", (UrdfFileCfg, MjcfFileCfg))
@pytest.mark.parametrize("base", (FixedBaseCfg(), FloatingBaseCfg()), ids=("fixed", "floating"))
@pytest.mark.parametrize("fix_base", (True, False), ids=("true", "false"))
def test_cell_base_kind_agrees_with_the_converters_fix_base(
    spawner: type, base: object, fix_base: bool
) -> None:
    """A URDF/MJCF converter's ``fix_base`` states the root: ``True`` welds it to the world at
    import, ``False`` floats it (the importer removes every world-anchoring joint)."""
    robot_cfg = copy.deepcopy(KUKA_ALLEGRO_CELL.robot_cfg)
    robot_cfg.spawn = spawner(asset_path="robot.urdf", fix_base=fix_base)
    if fix_base == isinstance(base, FixedBaseCfg):
        assert type(KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base).base) is type(base)
        return
    with pytest.raises(
        ValueError, match=rf"spawn\.fix_base={fix_base}; the two state the same root"
    ):
        KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base)


@pytest.mark.parametrize("base", (FixedBaseCfg(), FloatingBaseCfg()), ids=("fixed", "floating"))
def test_cell_leaves_an_unset_urdf_fix_base_to_the_converter(base: object) -> None:
    """An unset URDF ``fix_base`` states no root: the converter's ``validate()`` refuses it
    before import, so the cell does not check it again. MJCF's default ``False`` is stated."""
    robot_cfg = copy.deepcopy(KUKA_ALLEGRO_CELL.robot_cfg)
    robot_cfg.spawn = UrdfFileCfg(asset_path="robot.urdf")
    assert type(KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base).base) is type(base)
    robot_cfg.spawn = MjcfFileCfg(asset_path="robot.xml")
    if isinstance(base, FloatingBaseCfg):
        assert type(KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base).base) is type(base)
        return
    with pytest.raises(ValueError, match=r"spawn\.fix_base=False; the two state the same root"):
        KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base)


@pytest.mark.parametrize(
    "base,fix_base,fix_root_link",
    [(FloatingBaseCfg(), True, False), (FixedBaseCfg(), False, True)],
    ids=("welded-then-freed", "floated-then-fixed"),
)
def test_cell_refuses_a_fix_base_that_a_fix_root_link_overrides(
    base: object, fix_base: bool, fix_root_link: bool
) -> None:
    """A later ``fix_root_link`` that opposes ``fix_base`` would decide the root; the cell
    refuses the contradiction rather than read the root from the later setting."""
    robot_cfg = copy.deepcopy(KUKA_ALLEGRO_CELL.robot_cfg)
    robot_cfg.spawn = UrdfFileCfg(
        asset_path="robot.urdf", fix_base=fix_base, fix_root_link=fix_root_link
    )
    with pytest.raises(
        ValueError, match=rf"spawn\.fix_base={fix_base}; the two state the same root"
    ):
        KUKA_ALLEGRO_CELL.replace(robot_cfg=robot_cfg, base=base)


@pytest.mark.parametrize(
    "active_arms,blocks,per_env",
    [([0], (0,), [0, 0, 0, 0, 0]), ([1], (1,), [1, 1, 1, 1, 1]), ([0, 1], (1, 0), [1, 1, 0, 0, 0])],
    ids=("arm0", "arm1", "both"),
)
def test_env_arm_rule_splits_envs_and_picks_the_side(
    active_arms: list[int], blocks: tuple[int, ...], per_env: list[int]
) -> None:
    """One arm drives every env; two put arm 1 on the first ``N // 2`` envs and arm 0 on the
    rest; arm 0 spawns at ``y + offset``, arm 1 at ``y - offset``."""
    assert env_arm_blocks(active_arms) == blocks
    assert env_arm_index(active_arms, 5) == per_env
    assert arm_spawn_y(0, 0.12, 0.17) == 0.12 + 0.17
    assert arm_spawn_y(1, 0.12, 0.17) == 0.12 - 0.17


@pytest.mark.parametrize("active_arms", ([], [0, 0], [2], [-1], [0, 1, 2]), ids=repr)
def test_env_arm_rule_refuses_a_list_it_cannot_place(active_arms: list[int]) -> None:
    with pytest.raises(ValueError, match="the program nodes place one or two distinct arms"):
        env_arm_blocks(active_arms)


@pytest.mark.parametrize("active_arms", ([0.5], ["1"], [True], [0, 1.0]), ids=repr)
def test_profile_refuses_a_list_arm_that_is_not_an_int(active_arms: list[object]) -> None:
    """Never coerced: ``int(0.5)`` would silently pick arm 0, ``True`` arm 1. The profile's
    decode is the one check: every program node reads the arm rule through it."""
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG.replace(active_arms=active_arms))
    with pytest.raises(TypeError, match="is not an int index"):
        profile.active_arms


@pytest.mark.parametrize("active_arms", (0.5, "1", True), ids=repr)
def test_profile_refuses_a_scalar_arm_that_is_not_an_int(active_arms: object) -> None:
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG.replace(active_arms=active_arms))
    with pytest.raises(TypeError, match="is not an int index"):
        profile.active_arms


@pytest.mark.parametrize("cell", PCA_CELLS.values(), ids=PCA_CELLS.keys())
def test_pose_pca_hand_limits_come_from_the_cell(cell: RobotCellCfg) -> None:
    """``create_action_layout`` finds the hand's PCA limits through the robots index by
    profile name; the profile no longer carries them."""
    layout = create_action_layout(RobotProfile(cell.profile_cfg)).arm_layouts[0]
    pca = cell.hands["primary"].pca
    assert layout.hand_limits == pca.limits
    assert layout.hand_dim == len(pca.limits[0]) == len(pca.eigenvectors)
    assert "hand_pca_limits" not in {f.name for f in fields(cell.profile_cfg.arm_configs[0])}


def test_pose_pca_refuses_a_hand_without_a_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = KUKA_ALLEGRO_CELL.hands["primary"].replace(pca=None)
    monkeypatch.setattr(
        ka_cell, "KUKA_ALLEGRO_CELL", KUKA_ALLEGRO_CELL.replace(hands={"primary": hand})
    )
    profile = RobotProfile(KUKA_ALLEGRO_PROFILE_CFG)
    with pytest.raises(
        ValueError, match=r"requires a PCA basis on the 'kuka_allegro' cell's hand 'primary'"
    ):
        create_action_layout(profile)


@pytest.mark.parametrize(
    "module", [module for module, _ in ROBOT_CELLS.values()], ids=list(ROBOT_CELLS)
)
def test_cell_imports_without_kit(module: str) -> None:
    """A cell reaches Isaac Lab only through ``dextrah.compat``, so a deploy machine, which
    has none of the Kit packages, loads it."""
    result = _import_without_kit(module)
    if result.returncode == 0:
        return
    blocked = [
        line.split(_BLOCKED, 1)[1] for line in result.stderr.splitlines() if _BLOCKED in line
    ]
    # Any other failure is a broken import chain, not the property under test.
    assert blocked, result.stderr
    raise KitImported(f"{module} imports {blocked[-1]} directly:\n{result.stderr[-1500:]}")


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_palm_is_a_primary_fk_body_of_its_arm(cell: RobotCellCfg) -> None:
    for arm in cell.profile_cfg.arm_configs:
        assert cell.hands[arm.name].palm_body in arm.fk_body_names["primary"]


@pytest.mark.parametrize("cell", PCA_CELLS.values(), ids=PCA_CELLS.keys())
def test_profile_experiment_context_is_the_robot_default(cell: RobotCellCfg) -> None:
    """``RobotProfileCfg`` carries experiment context (``action_mode``, ``active_arms``, the
    robot base pose) next to the robot's structure. The cell hands the profile out as the
    robot ships it and the task states its own: the KA lift pose teacher and the RS lift
    tasks run ``pose_pca`` unchanged, the cspace tasks (reposing, FMB, the KA lift program task — the cell's first
    consumer, ``envs/kuka_allegro/lift/program_env_cfg.py``) replace ``action_mode``, so a
    builder that reads ``cell.profile_cfg`` verbatim gets ``pose_pca``."""
    assert cell.profile_cfg.action_mode == "pose_pca"


@pytest.mark.parametrize("cell", CELLS.values(), ids=CELLS.keys())
def test_camera_intrinsics_come_in_pairs(cell: RobotCellCfg) -> None:
    for name, camera in cell.cameras.items():
        assert isinstance(camera, (FixedCameraCfg, MountedCameraCfg)), name
        assert (camera.intrinsic_matrix is None) == (camera.intrinsics_source_resolution is None), (
            name
        )


def test_cell_camera_refuses_half_a_calibration() -> None:
    with pytest.raises(ValueError, match="given together"):
        FixedCameraCfg(
            robot_T_cam=rs_cal.LEFT_CAMERA_TF,
            focal_length_mm=rs_cal.FOCAL_LENGTH_MM,
            horizontal_aperture_mm=rs_cal.HORIZONTAL_APERTURE_MM,
            intrinsic_matrix=rs_intr.RIZON_FMB_INTRINSIC_MATRICES["left"],
            intrinsics_source_resolution=None,
            lens=PinholeLens(),
        )


def test_cell_fisheye_camera_refuses_a_missing_measured_k() -> None:
    with pytest.raises(ValueError, match="OpenCvFisheyeLens requires the camera's measured"):
        FixedCameraCfg(
            robot_T_cam=rs_cal.BASLER_CENTER_ROBOT_T_CAMERA,
            focal_length_mm=rs_cal.FOCAL_LENGTH_MM,
            horizontal_aperture_mm=rs_cal.HORIZONTAL_APERTURE_MM,
            intrinsic_matrix=None,
            intrinsics_source_resolution=None,
            lens=OpenCvFisheyeLens(
                rs_cal.BASLER_CENTER_DISTORTION_COEFFICIENTS, rs_cal.BASLER_CENTER_MAX_FOV_DEG
            ),
        )


@pytest.mark.parametrize("lens", ["opencv_fisheye", None], ids=["mode-string", "none"])
def test_cell_camera_refuses_a_lens_that_is_not_a_variant(lens: object) -> None:
    with pytest.raises(ValueError, match="lens must be a PinholeLens or an OpenCvFisheyeLens"):
        FixedCameraCfg(
            robot_T_cam=rs_cal.LEFT_CAMERA_TF,
            focal_length_mm=rs_cal.FOCAL_LENGTH_MM,
            horizontal_aperture_mm=rs_cal.HORIZONTAL_APERTURE_MM,
            intrinsic_matrix=None,
            intrinsics_source_resolution=None,
            lens=lens,
        )


def test_render_size_is_a_task_choice_not_a_cell_field() -> None:
    """Cells carry calibration; tasks choose render sizes subject to the sensor aspect."""
    for cfg_type in (FixedCameraCfg, MountedCameraCfg):
        assert [f.name for f in fields(cfg_type) if f.name.startswith("img_")] == []


def test_cell_camera_leaves_unset_fields_to_validate() -> None:
    """A half-built camera cfg constructs; ``validate()`` is what reports its MISSING fields."""
    assert _unset_fields(FixedCameraCfg(), "") == [f.name for f in fields(FixedCameraCfg)]


def test_fk_point_offset_names_the_point_its_frame_and_the_offset() -> None:
    """A robot cell states an offset positionally. ``validate()`` reports an unset field."""
    offset = FkPointOffsetCfg("finger", "gripper", (0.0, 0.0, -0.032))
    assert (offset.point_body, offset.frame_body, offset.offset_m) == (
        "finger",
        "gripper",
        (0.0, 0.0, -0.032),
    )
    assert _unset_fields(FkPointOffsetCfg(), "") == ["point_body", "frame_body", "offset_m"]


def test_contact_rig_shape_fits_the_rs_rig() -> None:
    """The RS bodies name the palm too, but the finger
    observation order leaves it out (the palm force is its own observation)."""
    rig = ContactRigCfg(bodies=RIZON_FINGER_BODIES, order=RIZON_FINGER_ORDER)
    assert rig.bodies == RIZON_FINGER_BODIES
    assert rig.order == RIZON_FINGER_ORDER
    assert set(rig.order) == set(rig.bodies) - {"palm"}


# ── Kuka-Allegro ──


def test_ka_robot_and_hand_sources() -> None:
    cell = KUKA_ALLEGRO_CELL
    assert asdict(cell.profile_cfg) == asdict(KUKA_ALLEGRO_PROFILE_CFG)
    _assert_same_articulation(cell.robot_cfg, KUKA_ALLEGRO_CFG)
    hand = cell.hands["primary"]
    assert hand.palm_body == "palm_link"
    assert hand.idle_q == tuple(ka_constants.CURLED_Q)
    assert hand.pca == HandPcaCfg(
        eigenvectors=ka_constants.HAND_PCA_EIGENVECTORS,
        offset=ka_constants.HAND_PCA_OFFSET,
        limits=(ka_constants.HAND_PCA_MINS, ka_constants.HAND_PCA_MAXS),
    )
    # The FK points are the bodies' own origins.
    assert hand.fk_point_offsets == ()
    arm = cell.profile_cfg.arm_configs[0]
    assert arm.pose_limits == ka_constants.PALM_POSE_LIMITS


def test_ka_camera_names_and_extrinsics() -> None:
    cameras = KUKA_ALLEGRO_CELL.cameras
    # Three calibrated Realsenses: left+right is the stereo pair the KA students read.
    assert set(cameras) == {"left", "center", "right"}
    left, center, right = cameras["left"], cameras["center"], cameras["right"]
    assert isinstance(left, FixedCameraCfg)
    assert isinstance(center, FixedCameraCfg)
    assert isinstance(right, FixedCameraCfg)
    assert left.robot_T_cam == ka_cal.LEFT_CAMERA_TF
    assert center.robot_T_cam == ka_cal.CENTER_CAMERA_TF
    assert right.robot_T_cam == ka_cal.RIGHT_CAMERA_TF


def test_ka_armature_uses_arm_and_finger_max_values() -> None:
    assert list(KUKA_ALLEGRO_CFG.actuators) == ["kuka_allegro_actuators"]
    assert KUKA_ALLEGRO_CFG.actuators["kuka_allegro_actuators"].armature == {
        "iiwa7_joint_(1|2|3|4|5|6|7)": 0.1,
        "index_joint_(0|1|2|3)": 1e-4,
        "middle_joint_(0|1|2|3)": 1e-4,
        "ring_joint_(0|1|2|3)": 1e-4,
        "thumb_joint_(0|1|2|3)": 1e-4,
    }


@pytest.mark.parametrize("name", ["left", "center", "right"])
def test_ka_camera_settings_match_calibration(name: str) -> None:
    camera = KUKA_ALLEGRO_CELL.cameras[name]
    assert camera.focal_length_mm == ka_cal.FOCAL_LENGTH_MM
    assert camera.horizontal_aperture_mm == ka_cal.HORIZONTAL_APERTURE_MM
    assert camera.intrinsic_matrix is None
    assert camera.intrinsics_source_resolution is None


def test_camera_flip_is_not_a_cell_field() -> None:
    assert [f.name for f in fields(FixedCameraCfg) if "flip" in f.name] == []


def test_ka_contact_rig_uses_the_robot_finger_bodies() -> None:
    """The cell records the cspace link_3 sensors in contact observation order."""
    rig = KUKA_ALLEGRO_CELL.hands["primary"].contacts
    assert isinstance(rig, ContactRigCfg)
    assert (
        rig.bodies
        == ka_constants.KA_FINGER_BODIES
        == {
            "index": "index_link_3",
            "middle": "middle_link_3",
            "palm": "palm_link",
            "ring": "ring_link_3",
            "thumb": "thumb_link_3",
        }
    )
    assert tuple(rig.bodies) == ("index", "middle", "palm", "ring", "thumb")
    assert (
        rig.order
        == ka_constants.KA_CONTACT_FINGER_ORDER
        == ("palm", "index", "middle", "ring", "thumb")
    )
    assert KUKA_ALLEGRO_CELL.hands["primary"].tactile is None


# The FK/frame contract behind KA's PALM_POSE_LIMITS (the RS profile test's, for KA): the
# fabric drives the r_palm_ctrl frame with xyz + euler_zyx targets, so the box must be
# commandable from HOME — FK(HOME_POSITION) at that frame lies inside it — and
# `home_palm_pose`, documented as FK(home_position), must be that pose.


@pytest.fixture(scope="module")
def ka_palm_control_frame() -> str:
    cfg_path = (
        importlib.resources.files("fabrics_sim")
        / "robot_configs"
        / (KUKA_ALLEGRO_CELL.profile_cfg.name + ".yaml")
    )
    with open(str(cfg_path)) as f:
        robot_yaml = yaml.safe_load(f)
    arms = [part for part in robot_yaml["robot"]["body_parts"] if part["type"] == "arm"]
    assert len(arms) == 1
    return arms[0]["palm_control_point_frames"][0]


@pytest.fixture(scope="module")
def ka_home_palm_pose(ka_palm_control_frame: str) -> tuple[list[float], list[float]]:
    """(xyz, euler_zyx) of the palm control frame at HOME_POSITION."""
    # Imported here, as tests/test_rizon_sharpa_profile.py does: the module runs wp.init()
    # on import, which the other cases do not need.
    from fabrics_sim.utils.rotation_utils import matrix_to_euler

    profile = RobotProfile(KUKA_ALLEGRO_CELL.profile_cfg)
    profile.load_urdf()
    q = dict(zip(ka_constants.JOINT_NAMES, ka_constants.HOME_POSITION))
    fk = profile.urdf.link_fk(cfg=q)
    palm_T = {link.name: t for link, t in fk.items()}[ka_palm_control_frame]
    rotation = torch.tensor(palm_T[:3, :3], dtype=torch.float32).unsqueeze(0)
    return palm_T[:3, 3].tolist(), matrix_to_euler(rotation)[0].tolist()


def test_ka_palm_control_frame_is_r_palm_ctrl(ka_palm_control_frame: str) -> None:
    assert ka_palm_control_frame == "r_palm_ctrl"


def _ka_palm_box() -> tuple[list[float], list[float]]:
    """(lower, upper) of the KA palm pose box: xyz then euler_zyx, in metres and radians."""
    return KUKA_ALLEGRO_CELL.profile_cfg.arm_configs[0].pose_limits


def _wrapped_offset(value: float, center: float) -> float:
    """``value - center`` as the signed shortest angular offset, in [-pi, pi]: the box's third
    euler range (the X slot of fabrics-sim's ZYX, 135..225 degrees) crosses the branch cut
    where ``matrix_to_euler`` wraps, so a raw difference can read as 360."""
    return math.remainder(value - center, math.tau)


def test_ka_palm_pose_box_center_is_palm_down() -> None:
    """The RS contract's first half, green for KA today: a zero action (the box centre)
    commands a palm-down grasp — +z of ``r_palm_ctrl``, the face the fingers close toward,
    pointing at the table. The box re-centring must keep it."""
    from fabrics_sim.utils.rotation_utils import euler_to_matrix

    lower, upper = _ka_palm_box()
    centers = [(lower[axis] + upper[axis]) / 2 for axis in range(3, 6)]
    center_rotation = euler_to_matrix(torch.tensor([centers]))[0]
    palm_axis_z = center_rotation[2, 2].item()
    assert palm_axis_z < -0.9, (
        f"palm box centre is not palm-down (palm axis world-z {palm_axis_z:+.2f})"
    )


def test_ka_home_is_commandable_within_the_palm_pose_box(
    ka_home_palm_pose: tuple[list[float], list[float]],
) -> None:
    lower, upper = _ka_palm_box()
    xyz, euler_zyx = ka_home_palm_pose
    for axis, value in enumerate(xyz):
        assert lower[axis] <= value <= upper[axis], (
            f"HOME palm position axis {axis} ({value:.3f}) outside the pose box [{lower[axis]:.3f}, {upper[axis]:.3f}]"
        )
    for axis, value in enumerate(euler_zyx, start=3):
        center = (lower[axis] + upper[axis]) / 2
        half_width = (upper[axis] - lower[axis]) / 2
        assert abs(_wrapped_offset(value, center)) <= half_width, (
            f"HOME palm euler axis {axis - 3} ({math.degrees(value):.1f} deg) outside the "
            f"pose box centred on {math.degrees(center):.1f} deg"
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the KA box centre is not FK(HOME) — r_palm_ctrl at HOME is 18.8 deg "
        "(Z) and 31.8 deg (X) from the euler centres; the fix piece re-centres the box and "
        "removes this mark"
    ),
)
def test_ka_palm_pose_box_center_is_fk_home(
    ka_home_palm_pose: tuple[list[float], list[float]],
) -> None:
    """The RS contract's second half: the box centre is the HOME attitude."""
    lower, upper = _ka_palm_box()
    _, euler_zyx = ka_home_palm_pose
    for axis, fk_rad in enumerate(euler_zyx, start=3):
        center = (lower[axis] + upper[axis]) / 2
        offset_deg = math.degrees(_wrapped_offset(center, fk_rad))
        assert abs(offset_deg) <= 0.5, (
            f"palm euler centre {axis - 3} is {offset_deg:+.1f} deg from FK at HOME"
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "HOME_PALM_POSE restates a pose 0.14-0.19 m and 31 deg away from "
        "FK(HOME) at r_palm_ctrl, and deployment/utils.py reads it as the pose-mode default "
        "arm target; the fix piece re-derives it and removes this mark"
    ),
)
def test_ka_home_palm_pose_is_fk_home(
    ka_home_palm_pose: tuple[list[float], list[float]],
) -> None:
    """``home_palm_pose`` is documented as FK(home_position) at the palm control frame."""
    home_palm_pose = KUKA_ALLEGRO_CELL.profile_cfg.home_palm_pose
    assert home_palm_pose is not None
    xyz, euler_zyx = ka_home_palm_pose
    for axis, (stated, fk) in enumerate(zip(home_palm_pose[:3], xyz)):
        assert abs(stated - fk) <= 0.005, f"home_palm_pose position axis {axis} is not FK(HOME)"
    for axis, (stated, fk) in enumerate(zip(home_palm_pose[3:], euler_zyx)):
        assert abs(_wrapped_offset(stated, fk)) <= math.radians(0.5), (
            f"home_palm_pose euler axis {axis} is not FK(HOME)"
        )


# ── Rizon-Sharpa ──


def test_rs_robot_and_hand_sources() -> None:
    cell = RIZON_SHARPA_CELL
    assert asdict(cell.profile_cfg) == asdict(RIZON_SHARPA_PROFILE_CFG)
    _assert_same_articulation(cell.robot_cfg, RIZON4S_SHARPA_CFG)
    hand = cell.hands["primary"]
    assert hand.palm_body == rs_constants.PALM_FK_BODY_NAME
    # The finger-curl target, which is the open hand today (CURLED_Q = list(SHARPA_OPEN)).
    assert hand.idle_q == tuple(rs_constants.CURLED_Q) == tuple(rs_constants.SHARPA_OPEN)
    assert hand.pca == HandPcaCfg(
        eigenvectors=rs_constants.HAND_PCA_EIGENVECTORS,
        offset=rs_constants.HAND_PCA_OFFSET,
        limits=(rs_constants.HAND_PCA_MINS, rs_constants.HAND_PCA_MAXS),
    )
    # The FK points are the bodies' own origins.
    assert hand.fk_point_offsets == ()
    arm = cell.profile_cfg.arm_configs[0]
    assert arm.pose_limits == rs_constants.PALM_POSE_LIMITS


def test_rs_cell_preserves_both_velocity_limits() -> None:
    actuator = RIZON_SHARPA_CELL.robot_cfg.actuators["rizon4s_sharpa_actuators"]
    assert actuator.joint_velocity_limit == RIZON4S_SHARPA_VELOCITY_LIMITS
    assert actuator.actuator_velocity_limit == RIZON4S_SHARPA_VELOCITY_LIMITS


def test_rs_camera_names_and_extrinsics() -> None:
    cameras = RIZON_SHARPA_CELL.cameras
    # Two fixed eyes and the wrist camera, named for the rig's physical cameras. The FMB
    # stereo pair's "right" stream is the center camera: the cell reads that pairing from
    # RIZON_FMB_INTRINSICS_PHYSICAL_EYES (pinned here so a swap is visible) to attach each
    # measured K, and looks the transforms up by physical name; naming the streams when it
    # builds the pair stays the layout's job.
    assert set(cameras) == {"left", "center", "wrist", "basler_center"}
    assert rs_intr.RIZON_FMB_INTRINSICS_PHYSICAL_EYES == {"left": "left", "right": "center"}
    left, center = cameras["left"], cameras["center"]
    assert isinstance(left, FixedCameraCfg)
    assert isinstance(center, FixedCameraCfg)
    assert left.robot_T_cam == rs_cal.LEFT_CAMERA_TF
    assert center.robot_T_cam == rs_cal.CENTER_CAMERA_TF
    wrist = cameras["wrist"]
    assert isinstance(wrist, MountedCameraCfg)
    assert wrist.parent_body == rs_cal.WRIST_CAMERA_LINK
    assert wrist.parent_T_cam == rs_cal.WRIST_CAMERA_OPTICAL_T_CAM


@pytest.mark.parametrize(("name", "stream"), [("left", "left"), ("center", "right")])
def test_rs_stereo_camera_settings_match_calibration(name: str, stream: str) -> None:
    camera = RIZON_SHARPA_CELL.cameras[name]
    assert camera.focal_length_mm == rs_cal.FOCAL_LENGTH_MM
    assert camera.horizontal_aperture_mm == rs_cal.HORIZONTAL_APERTURE_MM
    assert camera.intrinsic_matrix == rs_intr.RIZON_FMB_INTRINSIC_MATRICES[stream]
    assert camera.intrinsics_source_resolution == rs_intr.RIZON_FMB_INTRINSICS_SOURCE_RESOLUTION


def _rs_cell_rebuilt_from_sources() -> RobotCellCfg:
    """``RIZON_SHARPA_CELL`` is built once at import; re-executing the module under
    monkeypatched source constants shows which constant each field tracks."""
    return runpy.run_path(rs_cell.__file__)["RIZON_SHARPA_CELL"]


def test_rs_hand_idle_tracks_the_finger_curl_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CURLED_Q`` is ``list(SHARPA_OPEN)`` today; the cell follows the curl target the RS
    finger-curl regularizer pulls toward, not the open pose it happens to equal."""
    target = [value + 0.1 for value in rs_constants.CURLED_Q]
    monkeypatch.setattr(rs_constants, "CURLED_Q", target)
    hand = _rs_cell_rebuilt_from_sources().hands["primary"]
    assert hand.idle_q == tuple(target)
    assert hand.idle_q != tuple(rs_constants.SHARPA_OPEN)


def test_rs_measured_k_follows_the_physical_eye_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stream-to-physical-camera pairing is ``RIZON_FMB_INTRINSICS_PHYSICAL_EYES``'s to
    own: swapping it moves each measured K to the other camera while the transforms, looked
    up by physical name, stay with their cameras."""
    monkeypatch.setattr(
        rs_intr, "RIZON_FMB_INTRINSICS_PHYSICAL_EYES", {"left": "center", "right": "left"}
    )
    cell = _rs_cell_rebuilt_from_sources()
    assert set(cell.cameras) == {"left", "center", "wrist", "basler_center"}
    assert cell.cameras["left"].robot_T_cam == rs_cal.LEFT_CAMERA_TF
    assert cell.cameras["center"].robot_T_cam == rs_cal.CENTER_CAMERA_TF
    assert cell.cameras["left"].intrinsic_matrix == rs_intr.RIZON_FMB_INTRINSIC_MATRICES["right"]
    assert cell.cameras["center"].intrinsic_matrix == rs_intr.RIZON_FMB_INTRINSIC_MATRICES["left"]


def test_rs_pairing_to_an_uncalibrated_camera_fails_at_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream paired with a physical camera that has no extrinsics is a ``KeyError`` when
    the cell is built, never a camera carrying another camera's transform."""
    monkeypatch.setattr(
        rs_intr, "RIZON_FMB_INTRINSICS_PHYSICAL_EYES", {"left": "left", "right": "right"}
    )
    with pytest.raises(KeyError, match="right"):
        _rs_cell_rebuilt_from_sources()


def test_rs_wrist_camera_settings_match_calibration() -> None:
    wrist = RIZON_SHARPA_CELL.cameras["wrist"]
    assert wrist.focal_length_mm == rs_cal.FOCAL_LENGTH_MM
    assert wrist.horizontal_aperture_mm == rs_cal.HORIZONTAL_APERTURE_MM
    assert wrist.intrinsic_matrix == rs_intr.RIZON_WRIST_INTRINSIC_MATRICES["wrist"]
    assert wrist.intrinsics_source_resolution == rs_intr.RIZON_WRIST_INTRINSICS_SOURCE_RESOLUTION


def test_rs_tactile_grid_and_finger_order() -> None:
    rig = RIZON_SHARPA_CELL.hands["primary"].tactile
    assert rig is not None
    assert rig.pattern_resolution == 0.01
    assert rig.pattern_size == (0.5, 0.5)
    # One finger order for maps and anchors.
    assert [link.split("_")[1] for link in rig.anchor_link_names] == list(rig.finger_order)
    # Cross-repo contract: the real TacMap wire carries no finger names, so this literal must
    # equal robot-control's driver order (Tactile::finger_names, pinned by its own tactile
    # publisher CTest). No test compares the two: change both repos together and re-run the
    # DEPLOYMENT.md fingertip bring-up.
    assert rig.driver_finger_order == ("pinky", "ring", "middle", "index", "thumb")


def test_rs_contact_rig_uses_the_robot_finger_bodies() -> None:
    """The cell records both distal bodies per finger, with palm excluded from flat obs."""
    rig = RIZON_SHARPA_CELL.hands["primary"].contacts
    assert isinstance(rig, ContactRigCfg)
    assert (
        rig.bodies
        == rs_constants.RIZON_FINGER_BODIES
        == {
            "palm": "right_hand_C_MC",
            "index": "right_index_(DP|elastomer)",
            "middle": "right_middle_(DP|elastomer)",
            "pinky": "right_pinky_(DP|elastomer)",
            "ring": "right_ring_(DP|elastomer)",
            "thumb": "right_thumb_(DP|elastomer)",
        }
    )
    assert tuple(rig.bodies) == ("palm", "index", "middle", "pinky", "ring", "thumb")
    assert (
        rig.order
        == rs_constants.RIZON_FINGER_ORDER
        == ("index", "middle", "pinky", "ring", "thumb")
    )


# == Droid ==
# The cell is held to the robot package constants and to the camera placement and pinhole the
# existing Droid students trained with, computed from the same calibration.


def test_droid_robot_and_hand_sources() -> None:
    cell = DROID_FR3_CELL
    assert asdict(cell.profile_cfg) == asdict(DROID_FR3_PROFILE_CFG)
    _assert_same_articulation(cell.robot_cfg, DROID_FR3_CFG)
    hand = cell.hands["primary"]
    assert hand.palm_body == droid_constants.FK_BODY_NAMES["primary"][0] == "right_gripper"
    assert hand.idle_q == droid_constants.GRIPPER_HOME_Q == (0.0,)
    assert hand.postures == {}
    assert hand.pca is None
    assert hand.contacts == ContactRigCfg(
        bodies={"left": "robotiq_left_inner_finger", "right": "robotiq_right_inner_finger"},
        order=("left", "right"),
    )
    assert hand.tactile is None
    arm = cell.profile_cfg.arm_configs[0]
    assert arm.pose_limits == droid_constants.PALM_POSE_LIMITS
    assert arm.pose_frame == "right_gripper"


def test_droid_fk_point_offsets_move_the_fingers_to_the_tcp_plane() -> None:
    """The two inner-finger FK points move toward the TCP plane along the gripper axis, which
    points back at the robot base."""
    fingers = droid_constants.FK_BODY_NAMES["primary"][1:]
    assert DROID_FR3_CELL.hands["primary"].fk_point_offsets == tuple(
        FkPointOffsetCfg(finger, "right_gripper", (0.0, 0.0, -0.032)) for finger in fingers
    )


def _env_pose_from_link0(pose_link0: tuple[tuple[float, ...], tuple[float, ...]]) -> np.ndarray:
    """Where the existing Droid students had a camera calibrated in panda_link0: on the 0.5 m
    pedestal, yawed 180 degrees about z, composed here with scipy as an independent oracle."""
    position, (w, x, y, z) = pose_link0
    link0_T_cam = np.eye(4)
    link0_T_cam[:3, :3] = Rotation.from_quat((x, y, z, w)).as_matrix()
    link0_T_cam[:3, 3] = position
    env_T_link0 = np.eye(4)
    env_T_link0[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    env_T_link0[2, 3] = 0.5
    return env_T_link0 @ link0_T_cam


@pytest.mark.parametrize(
    ("name", "robot_T_cam", "pose_link0"),
    [
        ("left", droid_cal.LEFT_CAMERA_TF, droid_cal.LEFT_CAMERA_POSE_LINK0),
        ("right", droid_cal.RIGHT_CAMERA_TF, droid_cal.RIGHT_CAMERA_POSE_LINK0),
    ],
)
def test_droid_cameras_sit_at_their_calibrated_poses(
    name: str, robot_T_cam: tuple[float, ...], pose_link0: tuple[tuple[float, ...], ...]
) -> None:
    """``robot_T_cam`` is in the spawn frame, which the asset yaws 180 degrees from
    panda_link0, the frame the calibration is in. On the profile's base pose the camera lands
    where the existing Droid students had it."""
    cameras = DROID_FR3_CELL.cameras
    # The two calibrated RealSenses.
    assert set(cameras) == {"left", "right"}
    camera = cameras[name]
    assert isinstance(camera, FixedCameraCfg)
    assert camera.robot_T_cam == robot_T_cam
    profile = DROID_FR3_CELL.profile_cfg
    env_T_base = np.eye(4)
    env_T_base[:3, :3] = Rotation.from_quat(profile.robot_base_rot).as_matrix()
    env_T_base[:3, 3] = profile.robot_base_pos
    np.testing.assert_allclose(
        env_T_base @ np.reshape(camera.robot_T_cam, (4, 4)),
        _env_pose_from_link0(pose_link0),
        atol=1e-12,
    )


@pytest.mark.parametrize("name", ["left", "right"])
def test_droid_cameras_render_the_fx_pinhole(name: str) -> None:
    """The fx pinhole: the student cameras' focal length and the aperture that reproduces a
    calibrated color fx at it. The stereo pair renders both eyes at the left camera's, as the
    existing Droid students trained. No measured K is authored."""
    camera = DROID_FR3_CELL.cameras[name]
    fx = droid_intr.LEFT_COLOR_FX_PX
    width = droid_intr.INTRINSICS_SOURCE_RESOLUTION[0]
    assert camera.focal_length_mm == droid_cal.FOCAL_LENGTH_MM == 23.59
    assert camera.horizontal_aperture_mm == pytest.approx(width * 23.59 / fx, rel=1e-12)
    assert camera.intrinsic_matrix is None
    assert camera.intrinsics_source_resolution is None


@pytest.mark.asset_trees(SCENE_OBJECTS_TREE)
def test_droid_table_world_is_the_bench() -> None:
    """The 1.2 m bench: its fabric world and the large table, which nests its material one level
    down, under `geom`. The robot shaders are the five stock Franka materials grafted onto each
    of the eight arm links and the gripper's one material."""
    world = DROID_FR3_CELL.world
    assert world == TableWorldCfg(
        world_yaml_name="droid_fr3_boxes",
        table_usd="droid_table_large.usda",
        robot_shader_subpaths=world.robot_shader_subpaths,
        table_shader_subpath="table/geom/Looks/OmniPBR/Shader",
    )
    assert len(world.robot_shader_subpaths) == 8 * 5 + 1
    assert world.robot_shader_subpaths[0] == (
        "Geometry/base_link/panda_link0/colored_visual/Looks/PlasticWhite/Shader"
    )
    assert world.robot_shader_subpaths[-1] == "Looks/RobotiqBlack/Shader"
    assert (importlib.resources.files("fabrics_sim") / "worlds" / "droid_fr3_boxes.yaml").is_file()
    # The table spawns at the env's "table" prim, so the subpath below it is under the
    # table USD's default prim.
    stage = Usd.Stage.Open(str(tree_file(SCENE_OBJECTS_TREE, world.table_usd)))
    below_table = world.table_shader_subpath.removeprefix("table/")
    shader = stage.GetDefaultPrim().GetPath().AppendPath(below_table)
    assert stage.GetPrimAtPath(shader).GetTypeName() == "Shader"


def test_droid_palm_pose_box_is_centred_on_home() -> None:
    """A zero action commands the home palm pose (the gripper's home-centred mapping)."""
    lower, upper = DROID_FR3_CELL.profile_cfg.arm_configs[0].pose_limits
    centre = [(low + high) / 2 for low, high in zip(lower, upper, strict=True)]
    assert centre == pytest.approx(list(DROID_FR3_CELL.profile_cfg.home_palm_pose), abs=1e-12)


def test_droid_home_palm_pose_is_fk_home() -> None:
    """``home_palm_pose`` is FK(home_position) of the palm control frame in panda_link0, the
    frame the fabric's pose targets are in (``pose_target_frame``), as xyz + euler_zyx."""
    # Imported here, as the KA fixture does: the module runs wp.init() on import.
    from fabrics_sim.utils.rotation_utils import matrix_to_euler

    profile = RobotProfile(DROID_FR3_PROFILE_CFG)
    profile.load_urdf()
    q = dict(zip(droid_constants.JOINT_NAMES, droid_constants.HOME_JOINT_POSITIONS, strict=True))
    fk = {link.name: tf for link, tf in profile.urdf.link_fk(cfg=q).items()}
    palm_frame = DROID_FR3_PROFILE_CFG.arm_configs[0].pose_frame
    link0_T_palm = np.linalg.inv(fk["panda_link0"]) @ fk[palm_frame]
    rotation = torch.tensor(link0_T_palm[:3, :3], dtype=torch.float32).unsqueeze(0)
    euler_zyx = matrix_to_euler(rotation)[0].tolist()
    home_palm_pose = DROID_FR3_PROFILE_CFG.home_palm_pose
    assert list(home_palm_pose[:3]) == pytest.approx(link0_T_palm[:3, 3].tolist(), abs=1e-6)
    for stated, fk_rad in zip(home_palm_pose[3:], euler_zyx, strict=True):
        assert abs(_wrapped_offset(stated, fk_rad)) <= 1e-5
