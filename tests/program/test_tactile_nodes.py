"""Program tactile sensing with fixed byte maps on CPU.

The real sensor cfg and setup path run over FakeTacmap; independent per-finger
sensor blur and Isaac Lab rotations provide expected values. The GPU probe checks
the real ray cast, target mesh and simulator poses.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from dex_tensors.engine import Tick, build, external

import dextrah.tacmap_sensor
from dextrah.nodes.tactile import (
    IsaacTacmapSensor,
    SharpaTactileSourceNode,
    SharpaTactileSourceNodeCfg,
    TactilePreprocNodeCfg,
)
from dextrah.physics.backend import PhysicsBackend
from dextrah.program.bases import Info
from dextrah.robots.base import RobotProfile
from dextrah.robots.cell import active_hand
from dextrah.robots.rizon_sharpa.cell import RIZON_SHARPA_CELL
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG
from tests.program.fakes import (
    fake_tacmap_module,
    fixed_tactile_maps,
    sensor_blurred,
    tactile_bodies_without,
)

N = 4
INFO = Info(N, "cpu")
tactile_rig = active_hand(RIZON_SHARPA_CELL.profile_cfg).tactile
assert tactile_rig is not None
RIG = tactile_rig
ROBOT = "Robot"
CHANNELS = (
    "sharpa_tactile_deform_raw",
    "sharpa_tactile_deform_max",
    "sharpa_tactile_deform_mean",
    "sharpa_tactile_contact",
)
_SENSOR_MODULE = "dextrah.tacmap_sensor.sharpa_tacmap"
_SENSOR_CFG_MODULE = "dextrah.tacmap_sensor.sharpa_tacmap_cfg"

# (resolution_step, target mesh expression, map side): two strides and target paths.
CASES = {
    "step4_fmb_peg": (4, "/World/envs/env_.*/object/peg", 60),
    "step2_reorient_obj": (2, "/World/envs/env_.*/object/reorient_obj", 120),
}


@pytest.fixture(scope="module")
def profile() -> RobotProfile:
    return RobotProfile(RIZON_SHARPA_PROFILE_CFG)


@pytest.fixture
def fake_tacmap(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The Kit-only sensor module replaced by the fake; the real cfg module is
    imported over it inside the test and forgotten after it."""
    monkeypatch.setitem(sys.modules, _SENSOR_MODULE, fake_tacmap_module())
    monkeypatch.delitem(sys.modules, _SENSOR_CFG_MODULE, raising=False)
    monkeypatch.delattr(dextrah.tacmap_sensor, "sharpa_tacmap_cfg", raising=False)
    monkeypatch.delattr(dextrah.tacmap_sensor, "sharpa_tacmap", raising=False)
    yield
    sys.modules.pop(_SENSOR_CFG_MODULE, None)
    for name in ("sharpa_tacmap_cfg", "sharpa_tacmap"):
        if hasattr(dextrah.tacmap_sensor, name):
            delattr(dextrah.tacmap_sensor, name)


@contextmanager
def no_host_sync() -> Iterator[None]:
    """Forbid explicit and implicit tensor-to-host conversions during a stage."""

    def refused(self: torch.Tensor, *args, **kwargs) -> None:
        raise AssertionError("tensor-to-host synchronization")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("item", "cpu", "tolist", "numpy", "__bool__", "__float__", "__int__"):
            patch.setattr(torch.Tensor, name, refused)
        yield


def source_cfg(**overrides) -> SharpaTactileSourceNodeCfg:
    values = dict(
        finger_bodies=dict(RIG.finger_bodies),
        finger_order=tuple(RIG.finger_order),
        blur=RIG.blur,
        max_distance=RIG.max_distance,
        cpd_max_dist=RIG.cpd_max_dist,
        correction_scale=RIG.correction_scale,
        pts_offsets=RIG.pts_offsets,
        offset_pos=RIG.offset_pos,
        offset_rot_xyzw=RIG.offset_rot_xyzw,
        pattern_resolution=RIG.pattern_resolution,
        pattern_size=RIG.pattern_size,
        robot_prim_name=ROBOT,
        resolution_step=4,
        target_mesh_prim_expr="/World/envs/env_.*/object/peg",
        contact_threshold_uint8=1.0,
    )
    values.update(overrides)
    return SharpaTactileSourceNodeCfg(**values)


def _load(sensors: dict, maps: torch.Tensor) -> None:
    """Serve finger ``i`` of the (N, F, H, W) maps to the sensor of ``finger_order[i]``."""
    for index, finger in enumerate(RIG.finger_order):
        sensors[f"sharpa_tactile_{finger}"].load(maps[:, index].clone())


def tactile_outputs(maps: torch.Tensor, step: int) -> dict[str, torch.Tensor]:
    """Expected (N, F) summaries from independently blurred (N, F, H, W) maps."""
    blurred = sensor_blurred(maps, step).float()
    maximum = blurred.amax(dim=(2, 3))
    return {
        "sharpa_tactile_deform_raw": maps,
        "sharpa_tactile_deform_max": maximum / 255,
        "sharpa_tactile_deform_mean": blurred.mean(dim=(2, 3)) / 255,
        "sharpa_tactile_contact": (maximum >= 1).float(),
    }


def rotated_basis_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Return the rotated x/y basis as (..., 6), from (..., 4) XYZW quaternions."""
    from isaaclab.utils.math import quat_apply  # type: ignore[reportMissingImports]

    unit = torch.nn.functional.normalize(quat, dim=-1)
    shape = (*quat.shape[:-1], 3)
    x = quat.new_tensor([1.0, 0.0, 0.0]).expand(shape)
    y = quat.new_tensor([0.0, 1.0, 0.0]).expand(shape)
    return torch.cat((quat_apply(unit, x), quat_apply(unit, y)), dim=-1)


def program_tactile_graph(
    cfg: SharpaTactileSourceNodeCfg, profile: RobotProfile, maps: torch.Tensor, *, sim_io=None
):
    """Build, run setup_scene against the fake, load the maps, reset, tick and pull once."""
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with build("tactile", profile=profile, info=INFO) as graph:
        tick = Tick()
        pos = external("object_root_pos", shape=(N, 3))
        quat = external("object_root_quat", shape=(N, 4))
        node = cfg.make(
            env, object_root_pos=pos, object_root_quat=quat, sim_io=sim_io, refresh_on=tick.tick
        )
    pose = (
        torch.arange(N * 3, dtype=torch.float32).view(N, 3),
        torch.nn.functional.normalize(
            torch.arange(1, N * 4 + 1, dtype=torch.float32).view(N, 4), dim=-1
        ),
    )
    pos.set(pose[0])
    quat.set(pose[1])
    node.setup_scene()
    _load(env.scene.sensors, maps)
    with no_host_sync():
        graph.reset()
        tick.step()
        outputs = {name: getattr(node, name).clone() for name in CHANNELS}
    return graph, node, env.scene.sensors, tick, pose, outputs


def _assert_equal_outputs(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0, msg=name)


# ── source maps and sensor configuration ────────────────────────────────────


def _preproc(maps: torch.Tensor, cfg: TactilePreprocNodeCfg) -> torch.Tensor:
    """The program preproc's output for (N, F, H, W) uint8 ``maps``."""
    with build("preproc", info=INFO):
        raw = external("raw", shape=tuple(maps.shape), dtype=torch.uint8)
        preproc = cfg.make(deform_raw=raw)
    raw.set(maps)
    with no_host_sync():
        return preproc.sharpa_tactile_deform.clone()


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.asset_trees("rizon_sharpa_tactile")
def test_source_sensor_configuration_and_maps(case: str, profile, fake_tacmap) -> None:
    """Source maps stay raw; summaries and policy maps use per-finger sensor blur."""
    step, target, side = CASES[case]
    maps = fixed_tactile_maps(N, len(RIG.finger_order), side, side, seed=step)
    expected = tactile_outputs(maps, step)
    _, _, sensors, _, _, actual = program_tactile_graph(
        source_cfg(resolution_step=step, target_mesh_prim_expr=target), profile, maps
    )

    assert sorted(sensors) == sorted(f"sharpa_tactile_{finger}" for finger in RIG.finger_order)
    for finger in RIG.finger_order:
        cfg = sensors[f"sharpa_tactile_{finger}"].cfg
        assert cfg.blur is False
        assert cfg.prim_path == f"/World/envs/env_.*/{ROBOT}/{RIG.finger_bodies[finger]}"
        assert cfg.mesh_prim_paths == [target]
        assert cfg.resolution_step == step
        assert cfg.update_period == 0.0
        assert cfg.data_types == ["distance_along_normal"]
        assert cfg.debug_vis is False
        assert cfg.max_distance == RIG.max_distance
        assert cfg.cpd_max_dist == RIG.cpd_max_dist
        assert cfg.correction_scale == RIG.correction_scale
        assert cfg.pts_offsets == RIG.pts_offsets
        assert cfg.offset.pos == RIG.offset_pos
        assert cfg.offset.rot == RIG.offset_rot_xyzw
        assert cfg.pattern_cfg.resolution == RIG.pattern_resolution
        assert cfg.pattern_cfg.size == RIG.pattern_size
    assert sensors["sharpa_tactile_thumb"].cfg.points_npy.endswith("tactileSensor_map_TH_point.npy")
    assert sensors["sharpa_tactile_index"].cfg.points_npy.endswith(
        "tactileSensor_map_4F_point_origin.npy"
    )

    _assert_equal_outputs(actual, expected)
    raw = actual["sharpa_tactile_deform_raw"]
    blurred = sensor_blurred(maps, step)
    assert not torch.equal(blurred, maps)
    torch.testing.assert_close(
        _preproc(raw, TactilePreprocNodeCfg(blur=True, resolution_step=step)),
        blurred.float() / 255,
        rtol=0,
        atol=0,
    )
    f = len(RIG.finger_order)
    assert actual["sharpa_tactile_deform_raw"].shape == (N, f, side, side)
    assert actual["sharpa_tactile_deform_raw"].dtype == torch.uint8
    for name in CHANNELS[1:]:
        assert actual[name].shape == (N, f) and actual[name].dtype == torch.float32, name
    torch.testing.assert_close(actual["sharpa_tactile_deform_raw"], maps, rtol=0, atol=0)
    contact = actual["sharpa_tactile_contact"]
    assert (contact == 0).any() and (contact == 1).any()


@pytest.mark.asset_trees("rizon_sharpa_tactile")
def test_sensor_model_cfg_reaches_every_sensor(profile: RobotProfile, fake_tacmap: None) -> None:
    cfg = source_cfg(
        max_distance=0.02,
        cpd_max_dist=0.4,
        correction_scale=0.002,
        pts_offsets=0.001,
        offset_pos=(0.01, 0.02, 0.03),
        offset_rot_xyzw=(0.0, 0.0, 1.0, 0.0),
        pattern_resolution=0.02,
        pattern_size=(0.3, 0.4),
    )
    maps = fixed_tactile_maps(N, len(RIG.finger_order), 60, 60, seed=1)
    _, _, sensors, _, _, _ = program_tactile_graph(cfg, profile, maps)
    for sensor in sensors.values():
        assert sensor.cfg.max_distance == 0.02
        assert sensor.cfg.cpd_max_dist == 0.4
        assert sensor.cfg.correction_scale == 0.002
        assert sensor.cfg.pts_offsets == 0.001
        assert sensor.cfg.offset.pos == (0.01, 0.02, 0.03)
        assert sensor.cfg.offset.rot == (0.0, 0.0, 1.0, 0.0)
        assert sensor.cfg.pattern_cfg.resolution == 0.02
        assert sensor.cfg.pattern_cfg.size == (0.3, 0.4)


@pytest.mark.asset_trees("rizon_sharpa_tactile")
def test_source_node_poses_the_target_mesh_from_the_wired_object_root_pose(
    profile, fake_tacmap
) -> None:
    """Every sensor is bound to the wired object root pose, not an ``env.object``
    side channel: inside the node's read, each sensor's target reads exactly the
    ``object_root_pos`` / ``object_root_quat`` the graph was given."""
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []

    class RecordingRead:
        def read_sim(self, node: SharpaTactileSourceNode) -> None:
            for sensor in node.env.scene.sensors.values():
                seen.append(
                    (sensor.target.data.root_pos_w.clone(), sensor.target.data.root_quat_w.clone())
                )
            IsaacTacmapSensor().read_sim(node)

    maps = fixed_tactile_maps(N, len(RIG.finger_order), 60, 60, seed=1)
    _, _, sensors, _, (pos, quat), _ = program_tactile_graph(
        source_cfg(), profile, maps, sim_io=RecordingRead()
    )
    assert len(seen) == 2 * len(sensors)  # one reset read, one tick read
    for seen_pos, seen_quat in seen:
        torch.testing.assert_close(seen_pos, pos, rtol=0, atol=0)
        torch.testing.assert_close(seen_quat, quat, rtol=0, atol=0)


@pytest.mark.asset_trees("rizon_sharpa_tactile")
def test_source_node_reset_zeros_the_reset_envs_and_rereads_the_rest(profile, fake_tacmap) -> None:
    """A reset publishes the current maps for every env and zeros the reset envs:
    their read ray-casts from the pre-reset fingertip poses, so the first post-reset
    observation sees no contact there; the untouched envs carry their current
    reading, and the next tick re-reads every env."""
    maps = fixed_tactile_maps(N, len(RIG.finger_order), 60, 60, seed=2)
    graph, node, sensors, tick, _, before = program_tactile_graph(source_cfg(), profile, maps)
    reset_ids, kept_ids = torch.tensor([1, 3]), torch.tensor([0, 2])
    assert (
        torch.count_nonzero(before["sharpa_tactile_deform_raw"][reset_ids]) > 0
    )  # the stale maps to clear

    moved = fixed_tactile_maps(N, len(RIG.finger_order), 60, 60, seed=3)
    _load(sensors, moved)
    with no_host_sync():
        graph.reset(reset_ids)
        after = {name: getattr(node, name).clone() for name in CHANNELS}
    for name in CHANNELS:
        assert torch.count_nonzero(after[name][reset_ids]) == 0, name
    expected = tactile_outputs(moved, step=4)
    for name in CHANNELS:
        torch.testing.assert_close(
            after[name][kept_ids], expected[name][kept_ids], rtol=0, atol=0, msg=name
        )

    with no_host_sync():
        tick.step()
        ticked = {name: getattr(node, name).clone() for name in CHANNELS}
    _assert_equal_outputs(ticked, expected)


# ── construction refusals, in words ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("overrides", "words"),
    [
        (
            dict(finger_bodies=tactile_bodies_without("ring")),
            r"finger_order and finger_bodies name different fingers.*without a body: \['ring'\]",
        ),
        (
            dict(finger_bodies={**RIG.finger_bodies, "ring": "right_ring_nail"}),
            r"finger_bodies: \{'ring': 'right_ring_nail'\} is not a link of the profile's kinematic model.*right_ring_elastomer",
        ),
        (
            dict(
                finger_order=(*RIG.finger_order, "palm"),
                finger_bodies={**RIG.finger_bodies, "palm": "right_hand_C_MC"},
            ),
            r"no TacMap map for finger\(s\) \['palm'\]",
        ),
        (
            dict(finger_order=(*RIG.finger_order, "thumb")),
            r"finger_order must name each finger once",
        ),
        (
            dict(target_mesh_prim_expr="/World/object/peg"),
            r"target_mesh_prim_expr: tactile paths are per env and must start with '/World/envs/env_\.\*/'",
        ),
        (dict(resolution_step=0), r"resolution_step must be a positive int; got 0"),
    ],
    ids=[
        "missing_body",
        "body_not_in_urdf",
        "finger_without_map",
        "repeated_finger",
        "target_without_env_regex",
        "step_zero",
    ],
)
def test_source_node_refuses_at_construction(overrides: dict, words: str, profile) -> None:
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        physics_backend=PhysicsBackend.PHYSX,
        scene=SimpleNamespace(sensors={}),
    )
    with pytest.raises(ValueError, match=words):
        with build("tactile", profile=profile, info=INFO):
            pos = external("object_root_pos", shape=(N, 3))
            quat = external("object_root_quat", shape=(N, 4))
            source_cfg(**overrides).make(env, object_root_pos=pos, object_root_quat=quat)


@pytest.mark.parametrize(
    "field", ["resolution_step", "target_mesh_prim_expr", "contact_threshold_uint8", "blur"]
)
def test_source_cfg_refuses_none_for_required_fields(field: str) -> None:
    with pytest.raises(
        TypeError, match=f"SharpaTactileSourceNodeCfg.{field}: expected .*got NoneType None"
    ):
        source_cfg(**{field: None})


def test_source_node_refuses_float_resolution_at_construction() -> None:
    with pytest.raises(
        TypeError, match=r"SharpaTactileSourceNodeCfg.resolution_step: expected .*got float 2.0"
    ):
        source_cfg(resolution_step=2.0)


# --- anchors and preprocessing ---


def test_anchor_matches_fk_at_multiple_joint_states(profile: RobotProfile) -> None:
    from dextrah.nodes.kinematics import FKBodyPoseNodeCfg
    from dextrah.nodes.tactile import TactileAnchorNodeCfg

    with build("anchors", profile=profile, info=INFO):
        q = external("q", shape=(N, profile.num_joints))
        fk = FKBodyPoseNodeCfg(link_names=RIG.anchor_link_names).make(joint_pos=q)
        anchor = TactileAnchorNodeCfg(finger_order=RIG.finger_order).make(pos=fk.pos, quat=fk.quat)
    generator = torch.Generator().manual_seed(198)
    home = torch.tensor(profile.cfg.home_position).expand(N, -1)
    for _ in range(3):
        joints = home + 0.15 * torch.randn(home.shape, generator=generator)
        q.set(joints)
        with no_host_sync():
            xyz = anchor.sharpa_tactile_anchor_xyz.clone()
            pose = anchor.sharpa_tactile_anchor_pose6d.clone()
        assert xyz.shape == (N, len(RIG.finger_order), 3)
        assert pose.shape == (N, len(RIG.finger_order), 9)
        torch.testing.assert_close(xyz, fk.pos, rtol=0, atol=0)
        torch.testing.assert_close(
            pose, torch.cat((fk.pos, rotated_basis_xyzw(fk.quat)), dim=-1), atol=2e-7, rtol=0
        )


def test_anchor_normalizes_nonunit_quaternions() -> None:
    from dextrah.nodes.tactile import TactileAnchorNodeCfg

    with build("anchors", info=INFO):
        pos = external("pos", shape=(N, 1, 3))
        quat = external("quat", shape=(N, 1, 4))
        anchor = TactileAnchorNodeCfg(finger_order=("index",)).make(pos=pos, quat=quat)
    xyz = torch.arange(N * 3, dtype=torch.float32).reshape(N, 1, 3)
    pos.set(xyz)
    quat.set(torch.tensor([0.0, 0.0, 2.0, 2.0]).repeat(N, 1, 1))
    expected_rot6d = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0]).repeat(N, 1, 1)
    torch.testing.assert_close(
        anchor.sharpa_tactile_anchor_pose6d,
        torch.cat((xyz, expected_rot6d), dim=-1),
        atol=2e-7,
        rtol=0,
    )


@pytest.mark.parametrize("bad_input", ["pos", "quat"])
def test_anchor_refuses_wrong_finger_axis(bad_input: str) -> None:
    from dextrah.nodes.tactile import TactileAnchorNodeCfg

    pos_shape = (N, 4 if bad_input == "pos" else 5, 3)
    quat_shape = (N, 4 if bad_input == "quat" else 5, 4)
    with build("anchors", info=INFO):
        pos = external("pos", shape=pos_shape)
        quat = external("quat", shape=quat_shape)
        anchor = TactileAnchorNodeCfg(finger_order=RIG.finger_order).make(pos=pos, quat=quat)
    pos.set(torch.zeros(pos_shape))
    quat.set(torch.ones(quat_shape))
    with pytest.raises(ValueError, match="finger_order"):
        _ = anchor.sharpa_tactile_anchor_pose6d


@pytest.mark.parametrize("side", [60, 120])
def test_preproc_normalizes_bytes_and_preserves_shape(side: int) -> None:
    """Unblurred byte maps normalize to the unit interval."""
    maps = fixed_tactile_maps(N, len(RIG.finger_order), side, side, seed=side)
    with build("preproc", info=INFO):
        raw = external("raw", shape=tuple(maps.shape), dtype=torch.uint8)
        preproc = TactilePreprocNodeCfg(blur=False, resolution_step=240 // side).make(
            deform_raw=raw
        )
    raw.set(maps)
    with no_host_sync():
        actual = preproc.sharpa_tactile_deform.clone()
    assert actual.shape == maps.shape and actual.dtype == torch.float32
    assert actual.min() == 0 and actual.max() == 1
    torch.testing.assert_close(actual, maps.float() / 255, rtol=0, atol=0)
    raw.set(255 - maps)
    torch.testing.assert_close(
        preproc.sharpa_tactile_deform, (255 - maps).float() / 255, rtol=0, atol=0
    )


@pytest.mark.parametrize(("step", "kernel"), [(1, 9), (2, 5), (4, 3), (8, None)])
def test_preproc_blurs_each_finger_with_the_sensor_kernel(step: int, kernel: int | None) -> None:
    """Blurred, each finger's (N, H, W) maps go through the sensor's Gaussian of ``step``
    (no kernel at a coarse step) before the division, finger by finger, never across
    fingers or envs."""
    from dextrah.tacmap_sensor.torch_jit_utils import tacmap_blur, tacmap_blur_kernel

    side = 240 // step
    maps = fixed_tactile_maps(N, len(RIG.finger_order), side, side, seed=step)
    blur = tacmap_blur_kernel(step, device="cpu")
    assert (None if blur is None else blur[0].shape[-1]) == kernel
    expected = (
        maps
        if blur is None
        else torch.stack([tacmap_blur(maps[:, f], *blur) for f in range(maps.shape[1])], dim=1)
    )
    actual = _preproc(maps, TactilePreprocNodeCfg(blur=True, resolution_step=step))
    torch.testing.assert_close(actual, expected.float() / 255, rtol=0, atol=0)
    if blur is not None:
        assert not torch.equal(expected, maps)
        lone = torch.zeros_like(maps)
        lone[1, 2, side // 2, side // 2] = 255
        spread = _preproc(lone, TactilePreprocNodeCfg(blur=True, resolution_step=step))
        assert spread[1, 2].count_nonzero() > 1
        assert (
            spread[[0, 2, 3]].count_nonzero() == 0 and spread[1, [0, 1, 3, 4]].count_nonzero() == 0
        )


@pytest.mark.parametrize(
    "shape,dtype", [((N, 5, 60), torch.uint8), ((N, 5, 60, 60), torch.float32)]
)
def test_preproc_refuses_non_byte_or_non_bfhw_maps(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    with build("preproc", info=INFO):
        raw = external("raw", shape=shape, dtype=dtype)
        preproc = TactilePreprocNodeCfg(blur=False, resolution_step=4).make(deform_raw=raw)
    raw.set(torch.zeros(shape, dtype=dtype))
    with pytest.raises(ValueError, match="uint8"):
        _ = preproc.sharpa_tactile_deform


@pytest.mark.gpu
@pytest.mark.parametrize("missing_target", [False, True], ids=["contact_episode", "missing_target"])
@pytest.mark.asset_trees("rizon_sharpa_tactile")
def test_source_rs_tactile_rig_live_scene_gpu(missing_target: bool) -> None:
    """Real TacMap mesh loading and raycast in a child owning Kit; the preproc blurs the raw map."""
    import importlib.util
    import os
    import subprocess
    from pathlib import Path

    if importlib.util.find_spec("isaaclab.app") is None or not torch.cuda.is_available():
        reason = "The live tactile probe requires Isaac Lab and CUDA"
        if os.environ.get("DEXTRAH_REQUIRE_GPU_TESTS") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    bootstrap = (
        "from isaaclab.app import AppLauncher; "
        "app = AppLauncher(headless=True, device='cuda:0').app; "
        "from tests.program.test_tactile_nodes import rs_tactile_rig_probe; "
        f"rs_tactile_rig_probe(app, missing_target={missing_target!r})"
    )
    result = subprocess.run(
        [sys.executable, "-c", bootstrap],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
        check=False,
    )
    print(result.stdout[-6000:], flush=True)
    if missing_target:
        assert result.returncode != 0, "a missing target must prevent the episode from starting"
        assert (
            "RS_TACTILE_EXCEPTION: RuntimeError: SharpaTacmap found no target prims for expression: "
            "/World/envs/env_.*/object/missing"
        ) in result.stdout, result.stdout[-6000:]
        assert "RS_TACTILE_FIRST_STEP" not in result.stdout
        return
    assert result.returncode == 0, result.stdout[-6000:]
    assert "RS_TACTILE_RIG_PROBE_OK" in result.stdout, "probe exited before its verdict"


def rs_tactile_rig_probe(
    app, num_envs: int = 4, steps: int = 90, *, missing_target: bool = False
) -> None:
    """One local RS episode with a cuboid pressed against a thumb taxel.

    A kinematic cuboid is moved from clear space into 2 mm penetration at a
    measured elastomer surface point. Its pose follows the real articulation;
    collision is disabled so the press tests raycast/blur without pushing the
    hand away. The robot holds its home arm pose with an open hand; the thumb
    is separated from the other pads so their maps must remain zero.
    The first ten steps are clear, the rest contact; all five sensors run.
    """
    import os
    import traceback

    import isaaclab.sim as sim_utils
    import numpy as np
    from isaaclab.assets import (
        Articulation,
        ArticulationCfg,
        RigidObject,
        RigidObjectCfg,
    )
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    from dextrah.assets.tree_paths import RIZON_SHARPA_TACTILE_TREE, local_path
    from dextrah.nodes.kinematics import FKBodyPoseNodeCfg
    from dextrah.nodes.scene.cloning import (
        clone_environments,
        filter_scene_collisions,
        prepare_scene_clone_roots,
        resolve_clone_paths,
    )
    from dextrah.nodes.tactile import TactileAnchorNodeCfg, TactilePreprocNodeCfg
    from dextrah.physics.reads import isaaclab_array_to_torch
    from tests.conftest import bind_library_trees, suite_tree_pins

    device, dt, cube = "cuda:0", 1 / 120, 0.006
    cell, rig = RIZON_SHARPA_CELL, RIG
    target_path = "/World/envs/env_.*/object/probe"
    # The trees the parent test binds: a child process inherits no binding.
    bind_library_trees(
        {RIZON_SHARPA_TACTILE_TREE: suite_tree_pins()[RIZON_SHARPA_TACTILE_TREE]},
        "tests/program/test_tactile_nodes.py live-scene probe",
    )
    try:
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=device))
        # As the released PhysX tasks: a replicated PhysX scene parses only the clone sources,
        # so the per-env cuboids authored after cloning would get no rigid body.
        scene = InteractiveScene(
            InteractiveSceneCfg(num_envs=num_envs, env_spacing=2.5, replicate_physics=False)
        )
        env = SimpleNamespace(
            num_envs=num_envs,
            device=device,
            physics_backend=PhysicsBackend.PHYSX,
            sim=sim,
            scene=scene,
        )
        prepare_scene_clone_roots(scene, num_envs)
        pcfg = cell.profile_cfg
        initial_joints = dict(zip(pcfg.joint_names, pcfg.home_position, strict=True))
        for name in pcfg.joint_names[pcfg.arm_configs[0].hand_joint_slice]:
            initial_joints[name] = 0.0
        # The probe spawns the articulation itself, so it resolves the cell's tree reference
        # as ArticulationSourceNode does.
        robot_cfg = cell.robot_cfg.replace(
            prim_path=f"/World/envs/env_.*/{ROBOT}",
            spawn=cell.robot_cfg.spawn.replace(usd_path=local_path(cell.robot_cfg.spawn.usd_path)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=pcfg.robot_base_pos, rot=pcfg.robot_base_rot, joint_pos=initial_joints
            ),
        )
        spawn_path, destination = resolve_clone_paths(
            robot_cfg.prim_path, scene.cloner_cfg.clone_template
        )
        robot_cfg.spawn.spawn_path = spawn_path
        robot = Articulation(robot_cfg)
        scene.articulations["robot"] = robot
        robot_spawn = SimpleNamespace(clone_groups=lambda: [([spawn_path], destination)])
        profile = RobotProfile(pcfg)
        with build("rs_tactile", info=Info(num_envs, device), profile=profile) as graph:
            tick = Tick()
            root_pos = external("root_pos", shape=(num_envs, 3))
            root_quat = external("root_quat", shape=(num_envs, 4))
            joint_pos = external("joint_pos", shape=(num_envs, profile.num_joints))
            source_target = "/World/envs/env_.*/object/missing" if missing_target else target_path
            source = source_cfg(target_mesh_prim_expr=source_target).make(
                env, object_root_pos=root_pos, object_root_quat=root_quat, refresh_on=tick.tick
            )
            fk = FKBodyPoseNodeCfg(link_names=rig.anchor_link_names).make(joint_pos=joint_pos)
            anchor = TactileAnchorNodeCfg(finger_order=rig.finger_order).make(
                pos=fk.pos, quat=fk.quat
            )
            preproc = TactilePreprocNodeCfg(
                blur=rig.blur, resolution_step=source.cfg.resolution_step
            ).make(deform_raw=source.sharpa_tactile_deform_raw)
        source.setup_scene()
        clone_environments(scene, [robot_spawn], num_envs)
        # An asset does not author its prim, so each env's probe cuboid is spawned directly.
        probe_cfg = sim_utils.CuboidCfg(
            size=(cube, cube, cube),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        )
        for index in range(num_envs):
            sim_utils.create_prim(f"/World/envs/env_{index}/object", "Xform")
            probe_cfg.func(
                f"/World/envs/env_{index}/object/probe", probe_cfg, translation=(0.0, 0.0, 2.0)
            )
        target = RigidObject(RigidObjectCfg(prim_path=target_path, spawn=None))
        scene.rigid_objects["object"] = target
        filter_scene_collisions(scene, [robot_spawn])
        sim.reset()
        scene.update(dt)
        joint_indices = [robot.joint_names.index(name) for name in pcfg.joint_names]
        body_index = robot.body_names.index(rig.finger_bodies["thumb"])
        anchor_indices = [robot.body_names.index(name) for name in rig.anchor_link_names]
        sensor = scene.sensors["sharpa_tactile_thumb"]
        surface = (
            torch.tensor(np.load(sensor.cfg.points_npy)[120, 120], device=device)
            * sensor.cfg.correction_scale
        )
        normal = torch.nn.functional.normalize(
            torch.tensor(np.load(sensor.cfg.normals_npy)[120, 120], device=device), dim=0
        )
        contact_center = surface + normal * (cube / 2 / normal.abs().max() - 0.002)
        ids = torch.arange(num_envs, device=device)

        def feed() -> None:
            root_pos.set(isaaclab_array_to_torch(target.data.root_pos_w))
            root_quat.set(isaaclab_array_to_torch(target.data.root_quat_w))
            joint_pos.set(isaaclab_array_to_torch(robot.data.joint_pos)[:, joint_indices])

        feed()
        graph.reset()
        peak = torch.zeros(num_envs, len(rig.finger_order), device=device)
        clear_peak = torch.zeros_like(peak)
        pose = torch.zeros(num_envs, 7, device=device)
        print("RS_TACTILE_FIRST_STEP", flush=True)
        for step in range(steps):
            body_pos = isaaclab_array_to_torch(robot.data.body_pos_w)[:, body_index]
            body_quat = isaaclab_array_to_torch(robot.data.body_quat_w)[:, body_index]
            center = contact_center if step >= 10 else contact_center + normal * 0.1
            pose[:, :3] = body_pos + quat_apply(body_quat, center.expand(num_envs, -1))
            pose[:, 3:] = body_quat
            target.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            robot.set_joint_position_target(isaaclab_array_to_torch(robot.data.default_joint_pos))
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(dt)
            feed()
            tick.step()
            values = {name: getattr(source, name) for name in CHANNELS}
            assert values[CHANNELS[0]].shape == (num_envs, len(rig.finger_order), 60, 60)
            assert values[CHANNELS[0]].dtype == torch.uint8
            for name in CHANNELS[1:]:
                assert values[name].shape == (num_envs, len(rig.finger_order))
                assert torch.isfinite(values[name]).all(), name
            blurred = sensor_blurred(values[CHANNELS[0]], source.cfg.resolution_step).float()
            torch.testing.assert_close(preproc.sharpa_tactile_deform, blurred / 255, rtol=0, atol=0)
            torch.testing.assert_close(
                values["sharpa_tactile_deform_max"], blurred.amax(dim=(2, 3)) / 255, rtol=0, atol=0
            )
            torch.testing.assert_close(anchor.sharpa_tactile_anchor_xyz, fk.pos, rtol=0, atol=0)
            torch.testing.assert_close(
                anchor.sharpa_tactile_anchor_pose6d,
                torch.cat((fk.pos, rotated_basis_xyzw(fk.quat)), dim=-1),
                rtol=0,
                atol=2e-7,
            )
            sim_anchor_pos = isaaclab_array_to_torch(robot.data.body_pos_w)[:, anchor_indices]
            base_pos = isaaclab_array_to_torch(robot.data.root_pos_w)
            base_quat = isaaclab_array_to_torch(robot.data.root_quat_w)
            sim_anchor_local = quat_apply_inverse(
                base_quat[:, None].expand(-1, len(anchor_indices), -1),
                sim_anchor_pos - base_pos[:, None],
            )
            torch.testing.assert_close(
                anchor.sharpa_tactile_anchor_xyz, sim_anchor_local, rtol=0, atol=1e-3
            )
            if step < 10:
                clear_peak = torch.maximum(clear_peak, values["sharpa_tactile_deform_max"])
            else:
                peak = torch.maximum(peak, values["sharpa_tactile_deform_max"])
        print(
            f"[ok] {steps} steps: finite maps, shapes and FK anchors; contact peaks {peak.tolist()}",
            flush=True,
        )
        assert (clear_peak == 0).all(), f"clear-space maps were nonzero: {clear_peak}"
        thumb_finger = rig.finger_order.index("thumb")
        assert (peak[:, thumb_finger] > 0).all(), f"no thumb contact in some envs: {peak}"
        untouched = [i for i, finger in enumerate(rig.finger_order) if finger != "thumb"]
        assert (peak[:, untouched] == 0).all(), f"untouched fingers read contact: {peak}"
        print("RS_TACTILE_RIG_PROBE_OK", flush=True)
    except BaseException as exc:
        print(f"RS_TACTILE_EXCEPTION: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        os._exit(1)
    app.close()
