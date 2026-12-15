"""The recipe launcher's ``assets:`` section: parsing, per-stage rendering, the cluster seam and
the local fetch before the first stage."""

import os
import shlex
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from dextrah.assets import trees
from dextrah.training import launch
from dextrah.training.launch import (
    REPO_ROOT,
    RecipeError,
    build_command,
    build_submission,
    load_recipe,
    main,
)

from .conftest import (
    NOT_REPEATED,
    ROBOT_TREE,
    ROBOT_V1,
    ROBOT_V2,
    ROBOT_V3,
    SCENE_TREE,
    SCENE_V1,
    SCENE_V2,
    Publish,
    fixture_pin,
)

FLAT = f"""\
task: Assets-Test-BC-v0
algorithm: ppo
assets:
  robot: {ROBOT_V1}
  scene: {SCENE_V1}
hydra_args:
  algo_cfg.gamma: 0.99
"""

PLAIN = """\
task: Assets-Test-Plain-v0
algorithm: ppo
hydra_args:
  algo_cfg.gamma: 0.99
"""

CHAIN = f"""\
task: Assets-Test-Plain-v0
assets:
  robot: {ROBOT_V1}
stages:
  bc:
    algorithm: dagger
    task: Assets-Test-BC-v0
    experiment_name: chain_bc
    assets:
      scene: {SCENE_V1}
  ppo:
    handoff: init_policy_ckpt
    algorithm: ppo
    experiment_name: chain_ppo
"""


def _write(tmp_path: Path, text: str, name: str = "recipe.yaml") -> str:
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _edited(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _asset_flags(cmd: list[str]) -> list[str]:
    return [token for token in cmd if token.startswith("--asset_tree=")]


def test_a_flat_recipe_renders_one_flag_per_tree(tmp_path: Path) -> None:
    recipe = load_recipe(_write(tmp_path, FLAT))
    assert recipe.single_stage.assets == {"robot": ROBOT_V1, "scene": SCENE_V1}
    cmd = build_command(recipe, num_gpus=1, passthrough=[])
    assert _asset_flags(cmd) == [f"--asset_tree=robot={ROBOT_V1}", f"--asset_tree=scene={SCENE_V1}"]
    # A recipe without trees renders none.
    plain = load_recipe(_write(tmp_path, PLAIN, "plain.yaml"))
    assert _asset_flags(build_command(plain, num_gpus=1, passthrough=[])) == []


def test_a_stage_map_updates_the_job_map_tree_by_tree(tmp_path: Path) -> None:
    recipe = load_recipe(_write(tmp_path, CHAIN))
    bc, ppo = recipe.stages
    # The BC stage reads a tree the PPO stage never declares; neither is refused for the other.
    assert bc.assets == {"robot": ROBOT_V1, "scene": SCENE_V1}
    assert ppo.assets == {"robot": ROBOT_V1}
    assert _asset_flags(build_command(recipe, 1, [], stage=bc)) == [
        f"--asset_tree=robot={ROBOT_V1}",
        f"--asset_tree=scene={SCENE_V1}",
    ]
    assert _asset_flags(build_command(recipe, 1, [], stage=ppo, handoff_value="bc.pth")) == [
        f"--asset_tree=robot={ROBOT_V1}"
    ]
    assert recipe.assets_of(None) == {"robot": ROBOT_V1, "scene": SCENE_V1}
    assert recipe.assets_of("ppo") == {"robot": ROBOT_V1}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            f"robot: {ROBOT_V1}",
            f"robot: {ROBOT_TREE}",
            f"assets.robot: {NOT_REPEATED}",
        ),
        (
            f"robot: {ROBOT_V1}",
            "robot: ngc://org/robots/fixture/v1",
            f"assets.robot: {NOT_REPEATED}",
        ),
        (f"robot: {ROBOT_V1}", "robot: 3", f"assets.robot: {NOT_REPEATED}"),
        (
            f"robot: {ROBOT_V1}",
            "robot: [sk-SECRET]",
            f"assets.robot: {NOT_REPEATED}",
        ),
        (
            f"robot: {ROBOT_V1}",
            "robot: sk-SECRET",
            f"assets.robot: {NOT_REPEATED}",
        ),
        (
            f"robot: {ROBOT_V1}",
            "robot: hf://sk-SECRET",
            f"assets.robot: {NOT_REPEATED}",
        ),
        (f"robot: {ROBOT_V1}", f"'..': {ROBOT_V1}", r"assets keys are tree names .*, got '\.\.'"),
        (
            f"assets:\n  robot: {ROBOT_V1}\n  scene: {SCENE_V1}",
            f"assets: [{ROBOT_V1}]",
            "assets must map each tree name to its immutable HF root",
        ),
        (
            "algorithm: ppo",
            f"algorithm: ppo\nasset_tree: robot={ROBOT_V1}",
            "asset_tree is rendered from assets:",
        ),
        (
            "algo_cfg.gamma: 0.99",
            f"algo_cfg.gamma: 0.99\n  asset_tree: robot={ROBOT_V1}",
            "hydra_args: asset_tree is rendered from assets:",
        ),
        (
            "algo_cfg.gamma: 0.99",
            f"algo_cfg.gamma: 0.99\n  ++asset_tree: robot={ROBOT_V1}",
            r"hydra_args: \+\+asset_tree is rendered from assets:",
        ),
    ],
    ids=[
        "unversioned",
        "backend",
        "not-a-url",
        "list-root",
        "scheme-less",
        "supported-scheme-token",
        "dot-dot-name",
        "not-a-mapping",
        "flag-in-recipe",
        "hydra-key",
        "forced-hydra-key",
    ],
)
def test_a_malformed_assets_section_is_refused_at_load(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    with pytest.raises(RecipeError, match=message) as refusal:
        load_recipe(_write(tmp_path, _edited(FLAT, old, new)))
    assert "SECRET" not in str(refusal.value)


def test_a_stage_restating_a_job_level_root_is_refused(tmp_path: Path) -> None:
    text = _edited(
        CHAIN, f"    assets:\n      scene: {SCENE_V1}\n", f"    assets:\n      robot: {ROBOT_V1}\n"
    )
    with pytest.raises(RecipeError, match=rf"stage 'bc': assets.robot={ROBOT_V1} restates"):
        load_recipe(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("ppo_assets", "message"),
    [
        # Both stages add the tree, at different versions.
        (
            f"    assets:\n      scene: {SCENE_V2}\n",
            f"stage 'bc' pins {SCENE_V1}, stage 'ppo' pins {SCENE_V2}",
        ),
        # The later stage moves a job-level tree the earlier one inherits.
        (
            f"    assets:\n      robot: {ROBOT_V2}\n",
            f"stage 'bc' pins {ROBOT_V1}, stage 'ppo' pins {ROBOT_V2}",
        ),
    ],
    ids=["stage-and-stage", "job-and-stage"],
)
def test_a_chain_naming_two_roots_for_one_tree_is_refused_before_any_stage(
    tmp_path: Path, ppo_assets: str, message: str
) -> None:
    text = _edited(
        CHAIN, "    experiment_name: chain_ppo\n", "    experiment_name: chain_ppo\n" + ppo_assets
    )
    path = _write(tmp_path, text)
    with pytest.raises(RecipeError, match=rf"assets.\w+: {message}; a chain reads one version"):
        load_recipe(path)


@pytest.mark.parametrize(
    "mount",
    [
        "swift://host/AUTH_x/scene/:dex/src/dextrah/assets/elsewhere",
        "swift://host/AUTH_x/other/:dex/src/dextrah/assets/scene",
        # Mounted under other names: the pinned folder, its parent folder, the dataset commit.
        f"{SCENE_V1}/:dex/legacy_scene",
        f"{SCENE_V1.rpartition('/')[0]}:dex/legacy_scene",
        f"{SCENE_V1.rsplit('/', 2)[0]}/:dex/legacy_objects",
    ],
    ids=["source", "destination", "pinned-folder", "parent-folder", "dataset"],
)
def test_a_tree_both_pinned_and_mounted_is_refused(tmp_path: Path, mount: str) -> None:
    # A dataset-wide mount overlaps both trees; robot is checked first.
    tree = "robot" if mount == f"{SCENE_V1.rsplit('/', 2)[0]}/:dex/legacy_objects" else "scene"
    with pytest.raises(RecipeError, match=rf"assets.{tree} \(\S+\) is also mounted .*never both"):
        load_recipe(_write(tmp_path, f"mounts:\n  - {mount}\n" + FLAT))
    recipe = load_recipe(_write(tmp_path, FLAT, "flat.yaml"))
    with pytest.raises(RecipeError, match=rf"--mount: assets.{tree} \(\S+\) is also mounted"):
        build_submission(_submit_args(mount=[mount]), recipe, "b64")


def test_a_mount_beside_a_tree_is_not_refused(tmp_path: Path) -> None:
    # A sibling whose name extends the tree's is another tree.
    mount = f"{SCENE_TREE}_textures/v1/:dex/legacy_textures"
    recipe = load_recipe(_write(tmp_path, f"mounts:\n  - {mount}\n" + FLAT))
    assert recipe.mounts == [mount]


def _submit_args(**kwargs: object) -> Namespace:
    fields: dict[str, object] = {
        "profile": REPO_ROOT / "configs" / "osmo" / "dex.toml",
        "workflow_name": "assets",
        "num_gpus": 1,
        "pool": None,
        "priority": None,
        "cpu": None,
        "memory": None,
        "storage": None,
        "exec_timeout": None,
        "mount": None,
        "seeds": None,
        "retries": 0,
        "allow_dirty": False,
        "hf_token": False,
        "pbt": False,
        "pbt_root": None,
        "pbt_policy_idx": None,
        "dep_commit": None,
        "stage": None,
        "passthrough": [],
    }
    fields.update(kwargs)
    return Namespace(**fields)


HF_CREDENTIAL = {"hf-token": "/tmp/hf-token"}


def _first_words(command: str, count: int) -> list[str]:
    return shlex.split(command)[:count]


def test_an_asset_job_gets_the_read_token_and_a_writable_cache(tmp_path: Path) -> None:
    recipe = load_recipe(_write(tmp_path, FLAT))
    submission = build_submission(_submit_args(hf_token=True), recipe, "b64")
    assert submission.credential_mounts == HF_CREDENTIAL
    assert _first_words(submission.jobs[0].command, 3) == [
        "HF_TOKEN_PATH=/tmp/hf-token/token",
        "HF_HUB_CACHE=/tmp/huggingface-hub",
        "python",
    ]


@pytest.mark.parametrize("scheme", ["s3", "swift"])
def test_removed_asset_stores_are_refused_before_submission(tmp_path: Path, scheme: str) -> None:
    text = _edited(FLAT, ROBOT_V1, f"{scheme}://bucket/robots/robot/v1")
    with pytest.raises(RecipeError, match=NOT_REPEATED):
        load_recipe(_write(tmp_path, text))


def test_a_job_reading_hf_roots_mounts_the_hf_token_once() -> None:
    assert [
        credential.name for credential in launch.job_credentials([ROBOT_V1, SCENE_V1], True)
    ] == [
        "hf-token",
    ]
    assert launch.job_credentials([ROBOT_V1, SCENE_V1], False) == []


@pytest.mark.parametrize("hf_token", [False, True])
def test_optional_credentials_still_validate_roots(hf_token: bool) -> None:
    assert launch.job_credentials([], hf_token) == []
    with pytest.raises(
        launch.SubmitError, match=r"gs://bucket/trees/t/v1: 'gs' is not a store scheme"
    ):
        launch.job_credentials([ROBOT_V1, "gs://bucket/trees/t/v1"], hf_token)


@pytest.mark.parametrize(
    "bundle",
    [
        "gs://bucket/teachers/t/v1",
        "swift://user:SECRET@host/AUTH_x/teachers/t/v1",
        "s3://bucket/teachers/t/v1?X-Amz-Signature=SECRET",
    ],
)
def test_a_bundle_in_no_store_scheme_is_refused_without_repeating_it(
    tmp_path: Path, bundle: str
) -> None:
    text = _edited(PLAIN, "algorithm: ppo\n", "algorithm: dagger\nteacher_ckpt: ???\n")
    recipe = load_recipe(_write(tmp_path, text))
    args = _submit_args(passthrough=[f"--teacher_ckpt={bundle}"])
    with pytest.raises(launch.SubmitError, match="--teacher_ckpt") as refused:
        build_submission(args, recipe, "b64")
    assert "bucket" not in str(refused.value)
    assert "SECRET" not in str(refused.value)


def test_a_job_consuming_an_hf_bundle_gets_the_read_token(tmp_path: Path) -> None:
    text = _edited(PLAIN, "algorithm: ppo\n", "algorithm: dagger\nteacher_ckpt: ???\n")
    recipe = load_recipe(_write(tmp_path, text))
    args = _submit_args(hf_token=True, passthrough=[f"--teacher_ckpt={ROBOT_V1}"])
    assert build_submission(args, recipe, "b64").credential_mounts == HF_CREDENTIAL


@pytest.mark.parametrize("hf_token", [False, True])
def test_a_job_without_trees_is_unchanged(tmp_path: Path, hf_token: bool) -> None:
    chain = load_recipe(_write(tmp_path, CHAIN))
    plain = load_recipe(_write(tmp_path, PLAIN, "plain.yaml"))
    submission = build_submission(_submit_args(hf_token=hf_token), plain, "b64")
    assert submission.credential_mounts == {}
    assert _first_words(submission.jobs[0].command, 1) == ["python"]
    # A chain job carries the seam when any of its stages reads a tree.
    assert build_submission(
        _submit_args(stage="ppo", hf_token=True), chain, "b64"
    ).credential_mounts


TEACHER_BUNDLE = fixture_pin("hf://datasets/test/assets/teachers/fixture_teacher")


@pytest.mark.parametrize(
    ("recipe_teacher", "passthrough"),
    [
        (TEACHER_BUNDLE, []),
        ("???", [f"--teacher_ckpt={TEACHER_BUNDLE}"]),
        ("???", ["--teacher_ckpt", TEACHER_BUNDLE]),
        ("???", [f"--init_policy_ckpt={TEACHER_BUNDLE}"]),
    ],
    ids=["recipe", "passthrough", "passthrough-spaced", "init-policy"],
)
@pytest.mark.parametrize("hf_token", [False, True])
def test_a_job_consuming_a_checkpoint_bundle_gets_the_seam_without_trees(
    tmp_path: Path, recipe_teacher: str, passthrough: list[str], hf_token: bool
) -> None:
    text = _edited(
        PLAIN, "algorithm: ppo\n", f"algorithm: dagger\nteacher_ckpt: {recipe_teacher}\n"
    )
    recipe = load_recipe(_write(tmp_path, text))
    assert recipe.assets_of(None) == {}
    submission = build_submission(
        _submit_args(hf_token=hf_token, passthrough=passthrough), recipe, "b64"
    )
    assert submission.credential_mounts == (HF_CREDENTIAL if hf_token else {})
    [job] = submission.jobs
    expected = ["HF_HUB_CACHE=/tmp/huggingface-hub", "python"]
    if hf_token:
        expected.insert(0, "HF_TOKEN_PATH=/tmp/hf-token/token")
    assert _first_words(job.command, len(expected)) == expected


WANDB_TEACHER = "wandb:<entity>/dex/teacher"


@pytest.mark.parametrize(
    ("recipe_inputs", "passthrough"),
    [
        ("teacher_ckpt: ???", [f"--teacher_ckpt={WANDB_TEACHER}"]),
        (f"teacher_ckpt: {TEACHER_BUNDLE}", [f"--teacher_ckpt={WANDB_TEACHER}"]),
        (f"teacher_ckpt: {TEACHER_BUNDLE}", ["--teacher_ckpt", WANDB_TEACHER]),
        (
            "teacher_ckpt: ???",
            [f"--teacher_ckpt={TEACHER_BUNDLE}", "--teacher_ckpt", WANDB_TEACHER],
        ),
        (
            f"teacher_ckpt: ???\ninit_policy_ckpt: {TEACHER_BUNDLE}",
            [f"--teacher_ckpt={WANDB_TEACHER}", f"--init_policy_ckpt={WANDB_TEACHER}"],
        ),
    ],
    ids=["unset", "overridden", "overridden-spaced", "repeated", "init-policy-overridden"],
)
def test_a_job_whose_last_checkpoint_overrides_name_no_bundle_gets_no_seam(
    tmp_path: Path, recipe_inputs: str, passthrough: list[str]
) -> None:
    # The last trailing value of a flag replaces the recipe's on the stage command line, so a
    # bundle it overrides is never read.
    text = _edited(PLAIN, "algorithm: ppo\n", f"algorithm: dagger\n{recipe_inputs}\n")
    recipe = load_recipe(_write(tmp_path, text))
    submission = build_submission(
        _submit_args(hf_token=True, passthrough=passthrough), recipe, "b64"
    )
    assert submission.credential_mounts == {}
    assert _first_words(submission.jobs[0].command, 1) == ["python"]


@pytest.mark.parametrize(
    ("passthrough", "message"),
    [
        (
            [f"--teacher_ckpt={WANDB_TEACHER}", f"--teacher_ck={TEACHER_BUNDLE}"],
            r"--teacher_ck abbreviates --teacher_ckpt or is ambiguous",
        ),
        (["--init_policy", TEACHER_BUNDLE], r"--init_policy abbreviates --init_policy_ckpt or"),
        (["--teacher_ckpt"], r"--teacher_ckpt ends the passthrough without a value"),
    ],
    ids=["abbreviated", "abbreviated-spaced-init-policy", "valueless"],
)
def test_a_checkpoint_override_the_launcher_cannot_read_is_refused(
    tmp_path: Path, passthrough: list[str], message: str
) -> None:
    # Training's argparse expands a unique prefix; a scan by full name would miss the bundle
    # it fetches and mount no credential for it.
    text = _edited(PLAIN, "algorithm: ppo\n", "algorithm: dagger\nteacher_ckpt: ???\n")
    recipe = load_recipe(_write(tmp_path, text))
    with pytest.raises(launch.SubmitError, match=message):
        build_submission(_submit_args(passthrough=passthrough), recipe, "b64")


def test_a_bare_separator_is_not_read_as_an_abbreviated_checkpoint_flag() -> None:
    passthrough = ["--", f"--teacher_ckpt={TEACHER_BUNDLE}", "--=x"]
    assert launch.passthrough_inputs(passthrough) == {"teacher_ckpt": TEACHER_BUNDLE}


@pytest.mark.parametrize("hf_token", [False, True])
def test_every_pbt_policy_job_carries_the_seam(tmp_path: Path, hf_token: bool) -> None:
    text = _edited(FLAT, "hydra_args:\n", "hydra_args:\n  pbt.num_policies: 3\n")
    recipe = load_recipe(_write(tmp_path, text))
    submission = build_submission(
        _submit_args(pbt=True, pbt_root="/mnt/pbt", hf_token=hf_token), recipe, "b64"
    )
    assert submission.credential_mounts == (HF_CREDENTIAL if hf_token else {})
    assert len(submission.jobs) == 3
    expected = ["HF_HUB_CACHE=/tmp/huggingface-hub", "python"]
    if hf_token:
        expected.insert(0, "HF_TOKEN_PATH=/tmp/hf-token/token")
    for job in submission.jobs:
        assert _first_words(job.command, len(expected)) == expected


# ── local runs: fetch and verify before the first stage ──


def _run_local(recipe_path: str, monkeypatch: pytest.MonkeyPatch, *extra: str) -> list[list[str]]:
    """``main --local`` with training replaced by a recorder; returns the training commands."""
    commands: list[list[str]] = []

    def run_training(cmd: list[str], **kwargs: object) -> int:
        commands.append(list(cmd))
        return 0

    monkeypatch.setattr(launch, "run_training", run_training)
    assert main(["--local", "--num_gpus", "1", "--recipe_yaml", recipe_path, *extra]) == 0
    return commands


def test_a_local_run_fetches_and_verifies_every_tree_before_training(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    robot = published(ROBOT_TREE, cached=False)
    scene = published(SCENE_TREE, cached=False)
    cached_when_training: list[bool] = []

    def run_training(cmd: list[str], **kwargs: object) -> int:
        cached_when_training.append(all(store_for_launch.get(pin) for pin in (robot, scene)))
        return 0

    monkeypatch.setattr(launch, "run_training", run_training)
    assert main(["--local", "--num_gpus", "1", "--recipe_yaml", _write(tmp_path, FLAT)]) == 0
    assert cached_when_training == [True]
    out = capsys.readouterr().out
    assert f"assets.robot: {ROBOT_V1} fetched" in out
    assert f"assets.scene: {SCENE_V1} fetched" in out


@pytest.mark.parametrize(
    ("recipe_key", "passthrough"),
    [
        ("", ["--", "--resume_own_wandb_run"]),
        ("resume_own_wandb_run: true\n", []),
        ("", ["--", "--resume=run/nn/last.pth"]),
        ("resume: run/nn/last.pth\n", []),
    ],
)
def test_a_launch_that_may_resume_leaves_the_fetch_to_training(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    recipe_key: str,
    passthrough: list[str],
) -> None:
    robot = published(ROBOT_TREE, cached=False)
    scene = published(SCENE_TREE, cached=False)
    text = _edited(FLAT, "algorithm: ppo\n", f"algorithm: ppo\n{recipe_key}")
    [cmd] = _run_local(_write(tmp_path, text), monkeypatch, *passthrough)
    # A resumed checkpoint's pins decide what training binds; it refuses a differing recipe root
    # before fetching it, so the launcher fetches nothing.
    assert _asset_flags(cmd) == [f"--asset_tree=robot={ROBOT_V1}", f"--asset_tree=scene={SCENE_V1}"]
    for pin in (robot, scene):
        assert store_for_launch.get(pin) is None


def test_a_recipe_key_that_renders_no_resume_keeps_the_fetch(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = published(ROBOT_TREE, cached=False)
    text = _edited(FLAT, "algorithm: ppo\n", "algorithm: ppo\nresume_own_wandb_run: false\n")
    published(SCENE_TREE, cached=False)
    [_] = _run_local(_write(tmp_path, text), monkeypatch)
    assert store_for_launch.get(robot) is not None


def test_a_download_failure_stops_the_launch_before_training(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published(ROBOT_TREE)
    published(SCENE_TREE)

    def unavailable(root: str) -> Path:
        raise OSError("download failed")

    monkeypatch.setattr(trees, "tree_dir", unavailable)
    monkeypatch.setattr(launch, "run_training", lambda *args, **kwargs: pytest.fail("trained"))
    with pytest.raises(OSError, match="download failed"):
        main(["--local", "--num_gpus", "1", "--recipe_yaml", _write(tmp_path, FLAT)])


def test_a_later_commit_does_not_change_the_recipe_pin(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    published(ROBOT_TREE)
    published(SCENE_TREE)
    newer = published(SCENE_TREE, {"data/readme.txt": b"v2"}, cached=False)
    assert newer == SCENE_V2
    [cmd] = _run_local(_write(tmp_path, FLAT), monkeypatch)
    assert SCENE_V1 in capsys.readouterr().out
    assert f"--asset_tree=scene={SCENE_V1}" in cmd
    # Only the pinned version was fetched.
    assert store_for_launch.get(newer) is None


def test_a_dry_run_touches_no_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_dir: Path
) -> None:
    monkeypatch.setattr(trees, "tree_dir", lambda root: pytest.fail("download reached"))
    assert (
        main(["--local", "--dry-run", "--num_gpus", "1", "--recipe_yaml", _write(tmp_path, FLAT)])
        == 0
    )
    assert not cache_dir.exists()


def test_rendering_a_recipe_with_trees_imports_no_torch(tmp_path: Path) -> None:
    path = _write(tmp_path, CHAIN)
    probe = (
        "import sys\n"
        "from dextrah.training.launch import build_command, load_recipe\n"
        f"recipe = load_recipe({path!r})\n"
        "build_command(recipe, 1, [], stage=recipe.stages[0])\n"
        "print([m for m in ('torch', 'dex_rl', 'gymnasium') if m in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, env=os.environ
    )
    assert result.stdout.strip() == "[]"


def test_the_pin_a_launch_verifies_is_the_one_training_binds(
    published: Publish, store_for_launch: dict[str, Path]
) -> None:
    robot = published(ROBOT_TREE, cached=False)
    launch.fetch_asset_trees({"robot": robot}, pinned_by="recipe.yaml")
    assert trees.tree_root("robot") == store_for_launch[robot]


# ── a trailing --asset_tree wins last-wins, like every passthrough flag ──


@pytest.mark.parametrize(
    "spelling", [[f"--asset_tree=scene={SCENE_V2}"], ["--asset_tree", f"scene={SCENE_V2}"]]
)
def test_a_trailing_asset_tree_replaces_the_recipe_pin_before_the_fetch(
    tmp_path: Path,
    published: Publish,
    store_for_launch: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    spelling: list[str],
) -> None:
    published(ROBOT_TREE, cached=False)
    recipe_scene = published(SCENE_TREE, cached=False)
    passthrough_scene = published(SCENE_TREE, {"data/readme.txt": b"v2"}, cached=False)
    [cmd] = _run_local(_write(tmp_path, FLAT), monkeypatch, "--", *spelling, "--seed=3")
    # Training takes each tree once: the merged map, and the other passthrough flags as given.
    assert _asset_flags(cmd) == [f"--asset_tree=robot={ROBOT_V1}", f"--asset_tree=scene={SCENE_V2}"]
    assert "--asset_tree" not in cmd
    assert "--seed=3" in cmd
    # The launcher fetched the version training binds, never the recipe's.
    assert store_for_launch.get(passthrough_scene) is not None
    assert store_for_launch.get(recipe_scene) is None


def test_a_trailing_asset_tree_reaches_every_stage_and_may_add_a_tree(tmp_path: Path) -> None:
    recipe, passthrough = launch.apply_passthrough_assets(
        load_recipe(_write(tmp_path, CHAIN)),
        [f"--asset_tree=robot={ROBOT_V2}", f"--asset_tree=robot={ROBOT_V3}", "x=1"],
        None,
    )
    assert passthrough == ["x=1"]
    bc, ppo = recipe.stages
    assert bc.assets == {"robot": ROBOT_V3, "scene": SCENE_V1}
    assert ppo.assets == {"robot": ROBOT_V3}
    # A recipe without trees gains the one named, so its job gets the asset seam.
    plain, _ = launch.apply_passthrough_assets(
        load_recipe(_write(tmp_path, PLAIN, "plain.yaml")),
        [f"--asset_tree=robot={ROBOT_V1}"],
        None,
    )
    assert plain.single_stage.assets == {"robot": ROBOT_V1}
    assert (
        build_submission(_submit_args(hf_token=True), plain, "b64").credential_mounts
        == HF_CREDENTIAL
    )


@pytest.mark.parametrize(
    ("passthrough", "message"),
    [
        ([f"--asset_tree=scene={SCENE_TREE}"], NOT_REPEATED),
        (["--asset_tree=scene"], "--asset_tree takes <tree>=<root>"),
        (["--asset_tree"], "--asset_tree takes <tree>=<root>"),
        (["--asset_tree=hf://u:SECRET@h/a/v1"], "the value is not repeated here"),
        (["--asset_tree=hf://u:SECRET@h/a/v1?x=y"], "the value is not repeated here"),
        (["--asset_tree=scene=hf://u:SECRET@h/a/v1"], NOT_REPEATED),
        (
            ["--asset_tree=scene=sk-SECRET"],
            NOT_REPEATED,
        ),
        ([f"--asset_tree=scene={SCENE_V1}"], r"assets.scene \(\S+\) is also mounted"),
    ],
)
def test_a_bad_trailing_asset_tree_is_refused_before_any_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passthrough: list[str], message: str
) -> None:
    monkeypatch.setattr(trees, "tree_dir", lambda root: pytest.fail("store reached"))
    text = _edited(PLAIN, "hydra_args:\n", "mounts:\n  - s3://bucket/data:scene\nhydra_args:\n")
    with pytest.raises(RecipeError, match=message) as refusal:
        main(
            [
                "--local",
                "--num_gpus",
                "1",
                "--recipe_yaml",
                _write(tmp_path, text),
                "--",
                *passthrough,
            ]
        )
    assert "SECRET" not in str(refusal.value)


def test_a_submitted_trailing_asset_tree_reaches_the_job_and_its_seam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submitted = []
    monkeypatch.setattr(
        launch, "submit_to_osmo", lambda submission, dry_run: submitted.append(submission) or 0
    )
    flag = f"--asset_tree=robot={ROBOT_V1}"
    recipe_path = _write(tmp_path, PLAIN)
    profile = str(REPO_ROOT / "configs" / "osmo" / "dex.toml")
    submit = [
        "--profile",
        profile,
        "--workflow_name",
        "w",
        "--num_gpus",
        "1",
        "--hf_token",
        "--dry-run",
    ]
    assert main([*submit, "--recipe_yaml", recipe_path, "--", flag]) == 0
    [submission] = submitted
    assert submission.credential_mounts == HF_CREDENTIAL
    # The job's own launch applies it again, after its recipe.
    [job] = submission.jobs
    assert job.command.endswith(f"-- {flag}")
