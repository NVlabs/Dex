"""The ``tests/program`` conftest fixtures reach its tests in any command-line file order.

pytest 9.1.x binds a directory conftest's fixtures to the first collector of that directory,
so a root-level file listed between two ``tests/program`` arguments gives the later ones a
second collector without them (https://github.com/pytest-dev/pytest/issues/14964, fixed in
9.2.0). Their autouse CPU fixtures then go missing and the mesh spawn-frame test opens a real
mesh USD. The dev extra requires pytest >= 9.2, but an environment need not honour it, and
this checks the collection behaviour the suite relies on rather than restating the version.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MESH_SPAWN = "tests/program/test_mesh_spawn_frame.py::test_frame_none_spawns_in_the_lift_envelope_beside_each_arm"


def test_program_fixtures_survive_a_root_file_between_program_files() -> None:
    argv = [
        "tests/program/test_nodes.py::TestInSuccessRegionTolerance::test_cfg_float",
        # a whole file: a node id inside a root file does not open the second collector
        "tests/test_obs_schema.py",
        MESH_SPAWN,
    ]
    env = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rA",
            # the outcome lines are parsed: color markup splits the node id
            "--color=no",
            "-p",
            "no:cacheprovider",
            "-m",
            "not gpu",
            *argv,
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    outcomes = [line.split()[0] for line in result.stdout.splitlines() if MESH_SPAWN in line]
    assert outcomes and set(outcomes) == {"PASSED"}, result.stdout[-4000:] + result.stderr[-2000:]
