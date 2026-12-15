"""Robot declarations keep model reads behind the run's asset binding."""

import pytest
import yaml
from fabrics_sim.utils.path_utils import get_robot_config_path

from dextrah.assets.trees import bind_trees
from dextrah.robots.base import RobotProfileCfg
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG
from dextrah.robots.kuka_allegro.profile import KUKA_ALLEGRO_PROFILE_CFG
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG


@pytest.mark.parametrize(
    "profile",
    [KUKA_ALLEGRO_PROFILE_CFG, RIZON_SHARPA_PROFILE_CFG, DROID_FR3_PROFILE_CFG],
)
def test_profile_and_fabric_use_the_same_robot_tree(profile: RobotProfileCfg) -> None:
    with open(get_robot_config_path(f"{profile.name}.yaml")) as stream:
        robot = yaml.safe_load(stream)["robot"]
    assert profile.asset_tree == robot["asset_tree"]


@pytest.mark.parametrize(
    "cfg", [KUKA_ALLEGRO_PROFILE_CFG, RIZON_SHARPA_PROFILE_CFG, DROID_FR3_PROFILE_CFG]
)
def test_fabrics_reads_its_robot_table_without_a_dex_mapping(cfg: RobotProfileCfg) -> None:
    from pathlib import Path

    from fabrics_sim.utils.path_utils import get_robot_urdf_path

    bind_trees({}, pinned_by="no Dex run")
    assert Path(get_robot_urdf_path(cfg.asset_tree, cfg.urdf_dir, cfg.urdf_model)).is_file()


def test_spawn_configs_are_portable_without_bound_trees() -> None:
    from dextrah.assets.droid.droid import DROID_FR3_CFG
    from dextrah.assets.rizon_sharpa.rizon_sharpa import RIZON4S_SHARPA_CFG

    assert DROID_FR3_CFG.spawn.usd_path == "asset-tree://droid/USD/droid_sim/droid_fr3_spawn.usd"
    assert RIZON4S_SHARPA_CFG.spawn.usd_path == (
        "asset-tree://rizon4s_sharpa/urdf/rizon4s_sharpa/"
        "rizon4s_sharpa_no_spheres/rizon4s_sharpa_no_spheres_generated.usd"
    )
