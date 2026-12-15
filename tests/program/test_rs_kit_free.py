"""Rizon-Sharpa lift scaffolds build with Kit present or unavailable."""

import subprocess
import sys
from pathlib import Path

import pytest

RS_LIFT_IDS = (
    "Dextrah-RizonSharpa-Lift-Distill-FisheyeWrist-Program",
    "Dextrah-RizonSharpa-Lift-Program",
    "Dextrah-RizonSharpa-Lift-Distill-Program",
    "Dextrah-RizonSharpa-Lift-Distill-LeftWrist-Program",
)

_KIT_FREE_SCAFFOLD = """
import sys
class BlockKit:
    def find_spec(self, name, path=None, target=None):
        # pxr (usd-core) is not Kit: a USD-backed profile parses its model at scaffold.
        if name.split('.')[0] in ('isaaclab', 'isaacsim', 'omni', 'carb'):
            raise ImportError('BLOCKED Kit import: ' + name)
sys.meta_path.insert(0, BlockKit())
from dextrah.assets.trees import bind_trees, fabrics_tree_pins, task_trees
from dextrah.deployment.program.scaffold import program_scaffold
from dextrah.envs import register_task
for task in sys.argv[1:]:
    register_task(task)
    bind_trees(fabrics_tree_pins(task_trees(task)), pinned_by="fabrics-sim robot_trees.yaml")
    env = program_scaffold(task, 'cpu', [])
    assert env.num_envs == 1 and env.profile is not None, task
print('KIT_FREE_RS_SCAFFOLD_OK')
"""


def test_rs_lift_program_scaffold_is_kit_free() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _KIT_FREE_SCAFFOLD, *RS_LIFT_IDS],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert "KIT_FREE_RS_SCAFFOLD_OK" in result.stdout, (
        f"stdout: {result.stdout[-800:]}\nstderr: {result.stderr[-1500:]}"
    )


@pytest.mark.parametrize("task", RS_LIFT_IDS)
def test_rs_kit_free_lift_cfg_builds_with_isaaclab(task: str) -> None:
    from dextrah.deployment.program.scaffold import program_scaffold

    env = program_scaffold(task, "cpu", [])
    assert env.num_envs == 1 and env.profile is not None
