"""Fixture asset trees for the pin, resume and input-rule tests.

Each tree supplies a local snapshot at the HF download boundary. Production pin parsing,
folder selection and per-run mapping still run, without contacting a real dataset.
Test tasks declare the trees the way a program task's gym registration does.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
from fabrics_sim.utils import robot_trees

from dextrah.assets.trees import TASK_TREES_KWARG, TreeUse, bind_trees
from tests.conftest import FIXTURE_RECORD_FILES

ROBOT_TREE = "hf://datasets/test/assets/robots/fixture_robot"
SCENE_TREE = "hf://datasets/test/assets/objects/fixture_scene"
TEACHER_ONLY_TREE = "hf://datasets/test/assets/objects/fixture_teacher_scene"


def fixture_files(tree: str, files: dict[str, bytes] | None = None) -> dict[str, bytes]:
    """Payload and attribution shared by recipe roots and the trees local launches publish."""
    payload = {"data/readme.txt": tree.encode()} if files is None else files
    return {**payload, **FIXTURE_RECORD_FILES}


def fixture_pin(tree: str, revision: int = 1) -> str:
    """Pin a test/assets folder at a deterministic full commit."""
    return tree.replace("test/assets/", f"test/assets@{revision:040x}/")


ROBOT_V1 = fixture_pin(ROBOT_TREE)
SCENE_V1 = fixture_pin(SCENE_TREE)
SCENE_V2 = fixture_pin(SCENE_TREE, 2)
ROBOT_V2 = fixture_pin(ROBOT_TREE, 2)
ROBOT_V3 = fixture_pin(ROBOT_TREE, 3)
SCENE_V3 = fixture_pin(SCENE_TREE, 3)

# A regex for check_pinned_root's fixed refusal, the one that never repeats the refused value;
# shared so the root-refusal cases change in step with that message.
NOT_REPEATED = "an asset pin must be hf://datasets/"

# A BC-like task (the robot tree on the robot, a scene tree in the simulator), the
# reposing-like task its teacher trained on (the robot tree and a scene the BC task never
# reads), and a task that declares nothing.
BC_TASK = "Assets-Test-BC-v0"
TEACHER_TASK = "Assets-Test-Teacher-v0"
PLAIN_TASK = "Assets-Test-Plain-v0"
TASK_TREES = {
    BC_TASK: {"robot": TreeUse(robot=True), "scene": TreeUse(robot=False)},
    TEACHER_TASK: {"robot": TreeUse(robot=True), "teacher_scene": TreeUse(robot=False)},
}

Publish = Callable[..., str]


def _register_tasks() -> None:
    for task_id in (BC_TASK, TEACHER_TASK, PLAIN_TASK):
        if task_id in gym.registry:
            continue
        kwargs = {}
        if task_id in TASK_TREES:
            kwargs[TASK_TREES_KWARG] = TASK_TREES[task_id]
        gym.register(id=task_id, entry_point="unused:Env", kwargs=kwargs)


_register_tasks()

# The ids this module declares, which the program task index reads from a module's ``TASKS``.
# They are ids only: a ``TaskEntry`` needs a ``ProgramEnvCfg`` class, which imports Isaac Lab.
TASKS = tuple(SimpleNamespace(id=task_id) for task_id in (BC_TASK, TEACHER_TASK, PLAIN_TASK))


@pytest.fixture
def registered_task(monkeypatch: pytest.MonkeyPatch) -> str:
    """The id an entry point resolves through ``dextrah.envs.register_task``.

    The task index is narrowed to this module rather than extended with it: indexing the real
    tasks imports every task's cfg module, and these entry points are checked without Isaac Lab.
    """
    monkeypatch.setattr("dextrah.envs.PROGRAM_TASK_MODULES", (__name__,))
    return BC_TASK


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated snapshot directory for the download fixture."""
    path = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_HUB_CACHE", str(path))
    return path


@pytest.fixture
def downloads() -> dict[str, Path]:
    """Folders requested through the actual tree_dir function."""
    return {}


@pytest.fixture
def published(
    cache_dir: Path, downloads: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> Publish:
    """Stage a fixture snapshot; optionally fetch it before returning its root."""
    revisions: dict[str, int] = {}
    snapshots: dict[str, Path] = {}
    original_download = robot_trees.snapshot_download

    def snapshot_download(
        repo_id: str, *, repo_type: str, revision: str, allow_patterns: str
    ) -> str:
        if repo_id != "test/assets":
            return original_download(
                repo_id, repo_type=repo_type, revision=revision, allow_patterns=allow_patterns
            )
        folder = allow_patterns.removesuffix("/*")
        root = f"hf://datasets/{repo_id}@{revision}/{folder}"
        snapshot = snapshots[root]
        downloads[root] = snapshot / folder
        return str(snapshot)

    monkeypatch.setattr(robot_trees, "snapshot_download", snapshot_download)

    def publish_tree(
        unversioned: str, files: dict[str, bytes] | None = None, *, cached: bool = True
    ) -> str:
        revisions[unversioned] = revisions.get(unversioned, 0) + 1
        root = fixture_pin(unversioned, revisions[unversioned])
        _, commit, folder = robot_trees.parse_pin(root)
        snapshot = cache_dir / "snapshots" / commit
        source = snapshot / folder
        for relpath, data in fixture_files(unversioned, files).items():
            (source / relpath).parent.mkdir(parents=True, exist_ok=True)
            (source / relpath).write_bytes(data)
        snapshots[root] = snapshot
        if cached:
            robot_trees.tree_dir(root)
        return root

    return publish_tree


@pytest.fixture
def store_for_launch(published: Publish, downloads: dict[str, Path]) -> dict[str, Path]:
    """The fixture download log for launcher assertions."""
    return downloads


@pytest.fixture(autouse=True)
def bound_asset_trees() -> Iterator[None]:
    """Each test starts and ends with an empty run mapping and tree_dir memoization."""
    robot_trees.clear_fetched_trees()
    bind_trees({}, pinned_by="test setup")
    yield
    bind_trees({}, pinned_by="test teardown")
    robot_trees.clear_fetched_trees()
