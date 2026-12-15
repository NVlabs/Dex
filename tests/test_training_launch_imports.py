"""The recipe CLI must work without loading training or simulator runtimes."""

import subprocess
import sys
from pathlib import Path


def test_launch_and_restart_supervision_stay_lightweight() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from dextrah.training import launch; "
            "launch.load_recipe('configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml'); "
            "assert not {'torch', 'dex_rl', 'isaaclab', 'isaacsim'} & sys.modules.keys()",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
