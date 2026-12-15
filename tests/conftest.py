"""Cap thread pools and collect GPU tests everywhere. Every test binds the library trees every
robot profile and fabric reads; tests marked ``asset_trees`` add the published trees they read;
mocked entry-point tests explicitly pin local snapshot stand-ins."""

import functools
import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest

# The suite shares its host with other concurrent suites, and torch, OpenMP and the BLAS
# libraries size their thread pools to every core of it by default. Cap them here, before
# NumPy or Torch is first imported, so spawned workers and Kit children inherit the cap.
# Variables the environment already sets (CI's) are kept; DEX_TEST_THREADS raises the cap.
_TEST_THREADS = int(os.environ.get("DEX_TEST_THREADS", "4"))
if _TEST_THREADS < 1:
    raise ValueError(f"DEX_TEST_THREADS must be a positive thread count, got {_TEST_THREADS}")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, str(_TEST_THREADS))
# OpenUSD before 26.05 (the suite's Kit-free usd-core) corrupts its heap when
# UsdPhysics.LoadUsdPhysicsFromRange parses a rigid body that owns many colliders on more than
# one worker thread (OpenUSD PR #4002), as Newton's importer does for a body built of convex
# parts. The limit is read at USD's first parallel work, so it is set here, before any test
# imports pxr. A limit the environment states is kept: Kit's USD carries the fix, and a Kit
# child otherwise inherits the one thread (slower stage parsing, nothing else).
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")

import torch  # noqa: E402 -- after the cap: the BLAS libraries read it when they load

torch.set_num_threads(_TEST_THREADS)
torch.set_num_interop_threads(_TEST_THREADS)

import yaml  # noqa: E402
from fabrics_sim.utils import robot_trees  # noqa: E402
from fabrics_sim.utils.robot_trees import ROBOT_TREES, robot_tree_pins  # noqa: E402
from huggingface_hub.errors import HfHubHTTPError  # noqa: E402

from dextrah.assets.tree_paths import FABRICS_OBJECTS_TREE  # noqa: E402
from dextrah.assets.trees import (  # noqa: E402
    ASSET_LINEAGE_KEY,
    ASSET_PINS_KEY,
    bind_trees,
    fabrics_tree_pins,
    pins_from_state,
    pins_state,
    run_trees,
)
from dextrah.robots import ROBOT_CELLS, robot_cell  # noqa: E402

ASSET_TREES = Path(__file__).parent / "asset_trees.yaml"
_stand_in_snapshots: dict[str, Path] = {}
STAND_IN_FILE = "STAND_IN.txt"
# Fixture trees carry the same source and licence records as real asset folders.
FIXTURE_RECORD = (
    "## Files\n\n| Path | Source | Licence |\n| --- | --- | --- |\n"
    "| `*` | NVIDIA, a test fixture | NVIDIA License |\n"
)
FIXTURE_RECORD_FILES = {
    "ATTRIBUTION.md": FIXTURE_RECORD.encode(),
    "LICENSE": b"NVIDIA License\n",
}

_GPU_DESELECTED = pytest.StashKey[bool]()


@functools.cache
def suite_tree_pins() -> dict[str, str]:
    """Read the suite's published pins and fabrics-sim's, without fetching or binding any tree.

    Raises:
        ValueError: If ``tests/asset_trees.yaml`` restates a tree fabrics-sim's table pins.
    """
    suite = pins_from_state(yaml.safe_load(ASSET_TREES.read_text()), source=str(ASSET_TREES))
    fabrics = robot_tree_pins()
    if restated := sorted(suite.keys() & fabrics.keys()):
        raise ValueError(f"{ASSET_TREES} restates {restated}, which {ROBOT_TREES} pins")
    return {**suite, **fabrics}


@functools.cache
def library_tree_pins() -> dict[str, str]:
    """fabrics-sim's pins of the trees every robot profile and fabric reads: each indexed robot's
    tree and the world primitives."""
    trees = {robot_cell(name).profile_cfg.asset_tree for name in ROBOT_CELLS}
    return fabrics_tree_pins(trees | {FABRICS_OBJECTS_TREE})


def bind_library_trees(pins: Mapping[str, str], pinned_by: str) -> None:
    """Bind ``library_tree_pins`` and ``pins``, and nothing else, fetching any the cache lacks.

    A test that binds its own trees binds them here, so the profiles and fabrics it builds still
    read the library trees.
    """
    try:
        bind_trees({**library_tree_pins(), **pins}, pinned_by=pinned_by)
    except HfHubHTTPError as error:
        error.add_note(
            "Every test reads fabrics-sim's robot trees: set HF_TOKEN or HF_TOKEN_PATH, or prefill "
            "HF_HUB_CACHE with `hf download --repo-type dataset` using the pins in "
            "fabrics-sim's robot_trees.yaml."
        )
        raise


def write_tree_record(directory: Path) -> None:
    """Write ``FIXTURE_RECORD`` and its licence text at the root of the fixture tree ``directory``."""
    for name, content in FIXTURE_RECORD_FILES.items():
        (directory / name).write_bytes(content)


def bind_fixture_tree(tree: str, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose a test's files through the HF snapshot boundary and the normal run mapping."""
    commit = hashlib.sha1(str(directory).encode(), usedforsecurity=False).hexdigest()
    root = f"hf://datasets/test/local@{commit}/{directory.name}"
    download = robot_trees.snapshot_download

    def snapshot_download(repo_id: str, *, revision: str, **kwargs: object) -> str:
        if repo_id == "test/local" and revision == commit:
            return str(directory.parent)
        return download(repo_id, revision=revision, **kwargs)

    monkeypatch.setattr(robot_trees, "snapshot_download", snapshot_download)
    bind_trees({tree: root}, pinned_by="test fixture")


def stand_in_pin(tree: str) -> str:
    """A fixture HF root whose files deliberately cannot serve a real asset reader."""
    commit = hashlib.sha1(tree.encode(), usedforsecurity=False).hexdigest()
    if commit not in _stand_in_snapshots:
        snapshot = Path(tempfile.mkdtemp(prefix="dex-test-snapshot-"))
        folder = snapshot / "recorded-trees" / tree
        folder.mkdir(parents=True)
        (folder / STAND_IN_FILE).write_text(f"{tree}\n")
        write_tree_record(folder)
        _stand_in_snapshots[commit] = snapshot
    return f"hf://datasets/test/stand-ins@{commit}/recorded-trees/{tree}"


@pytest.fixture(scope="session", autouse=True)
def stand_in_snapshots() -> Iterator[None]:
    """Intercept only the fixture dataset at the HF download boundary."""
    download = robot_trees.snapshot_download

    def snapshot_download(repo_id: str, *, revision: str, **kwargs: object) -> str:
        if repo_id == "test/stand-ins":
            return str(_stand_in_snapshots[revision])
        return download(repo_id, revision=revision, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(robot_trees, "snapshot_download", snapshot_download)
        yield
    robot_trees.clear_fetched_trees()
    for directory in _stand_in_snapshots.values():
        shutil.rmtree(directory)
    _stand_in_snapshots.clear()


def stand_in_run_tree_pins(task: str, agent_cfg: Mapping[str, object]) -> dict[str, str]:
    """A mocked run's declared trees: the library trees at fabrics-sim's pins, since building the
    robot profile reads them, and explicit stand-ins for the rest.

    The stand-ins exercise entry-point binding, not the task's asset reads. The task must
    already be registered. Real readers must request published or purpose-built fixture trees.
    """
    library = library_tree_pins()
    return {
        tree: library[tree] if tree in library else stand_in_pin(tree)
        for tree in run_trees(task, agent_cfg)
    }


def published_run_tree_pins(task: str, agent_cfg: Mapping[str, object]) -> dict[str, str]:
    """A real plant's declared trees at the suite's published pins, without fetching them."""
    pins = suite_tree_pins()
    return {tree: pins[tree] for tree in run_trees(task, agent_cfg)}


def stand_in_recipe_roots(task: str, agent_cfg: Mapping[str, object]) -> dict[str, str]:
    """A mocked fresh run's recipe roots: ``stand_in_run_tree_pins`` without the trees
    fabrics-sim's table pins, which a fresh run binds from that table and a recipe may not name."""
    pins = stand_in_run_tree_pins(task, agent_cfg)
    fabrics = fabrics_tree_pins(pins)
    return {tree: pin for tree, pin in pins.items() if tree not in fabrics}


def checkpoint_asset_state(pins: Mapping[str, str]) -> dict[str, dict[str, object]]:
    """The ``extra_state`` of a checkpoint whose run bound ``pins`` and consumed no input."""
    return {"extra_state": {ASSET_PINS_KEY: pins_state(pins), ASSET_LINEAGE_KEY: {}}}


RunTreePins = Callable[[str, Mapping[str, object]], dict[str, str]]
"""``stand_in_run_tree_pins`` for a mocked plant, ``published_run_tree_pins`` for a real one."""


def write_pinned_run(task: str, directory: Path, tree_pins: RunTreePins) -> tuple[Path, Path]:
    """Write a run's asset state and policy config for an already registered task.

    Args:
        tree_pins: The pins of the run's declared trees, chosen by what its plant reads.

    Returns:
        ``(checkpoint, policy_config)`` in ``directory``.
    """
    policy_config = directory / "dex_rl_exp.yaml"
    policy_config.write_text(yaml.safe_dump({"task": task}))
    checkpoint = directory / "policy.pth"
    torch.save(checkpoint_asset_state(tree_pins(task, {"task": task})), checkpoint)
    return checkpoint, policy_config


@pytest.fixture(scope="session", autouse=True)
def bound_library_trees() -> None:
    """Bind the library trees before any module fixture builds a profile or fabric."""
    bind_library_trees({}, "tests/conftest.py library_tree_pins")


@pytest.fixture(autouse=True)
def bound_asset_trees(request: pytest.FixtureRequest) -> Iterator[None]:
    """Bind the library trees and the explicitly requested published trees, and isolate every
    test's binding."""
    pins = dict(library_tree_pins())
    for marker in request.node.iter_markers("asset_trees"):
        if not marker.args or marker.kwargs:
            raise ValueError(
                "asset_trees requires positional tree names from tests/asset_trees.yaml or "
                "fabrics-sim's robot_trees.yaml"
            )
        for tree in marker.args:
            pins[tree] = suite_tree_pins()[tree]
    try:
        bind_trees(pins, pinned_by=str(ASSET_TREES))
    except HfHubHTTPError as error:
        error.add_note(
            "Published asset tests need read access to nvidia/dex-assets and "
            "nvidia/dex-assets-internal: set HF_TOKEN or "
            "HF_TOKEN_PATH, or prefill HF_HUB_CACHE with `hf download --repo-type dataset` "
            "using the pinned roots in tests/asset_trees.yaml and fabrics-sim's robot_trees.yaml."
        )
        raise
    yield
    bind_library_trees({}, "test teardown")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: requires a CUDA device at execution")
    config.addinivalue_line(
        "markers",
        "asset_trees(*names): read these published trees, pinned by tests/asset_trees.yaml or "
        "fabrics-sim's robot_trees.yaml",
    )
    config.stash[_GPU_DESELECTED] = False


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    gpu_items = [item for item in items if item.get_closest_marker("gpu") is not None]
    if not gpu_items:
        return

    if torch.cuda.is_available():
        return
    if os.environ.get("DEXTRAH_REQUIRE_GPU_TESTS") == "1":
        raise pytest.UsageError(
            "DEXTRAH_REQUIRE_GPU_TESTS=1 but CUDA is unavailable; "
            "the selected GPU tests require a CUDA device."
        )
    config.hook.pytest_deselected(items=gpu_items)
    deselected = set(gpu_items)
    items[:] = [item for item in items if item not in deselected]
    config.stash[_GPU_DESELECTED] = True


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # Collecting an all-GPU directory on CPU is a valid collection check.
    # Executing it without CUDA must still report that no tests ran.
    if (
        session.config.option.collectonly
        and session.config.stash[_GPU_DESELECTED]
        and exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
    ):
        session.exitstatus = pytest.ExitCode.OK
