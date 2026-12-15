import copy
import math
from pathlib import Path
from typing import cast

import pytest
import torch

from dextrah.deployment.fabric_collision_visualizer import (
    build_fabric_obstacle_marker_data,
    build_fabric_wall_arrow_line_data,
)
from dextrah.fabric.world import (
    CAMERA_COLLISION_SIDE_M,
    ONE_SIDED_BOUNDARY_DEBUG_KEY,
    CameraPose,
    FabricWorld,
    add_camera_collisions,
    build_fabric_world,
    camera_mount_collision_name,
    configure_kuka_camera_collisions,
    is_camera_mount_collision,
    load_fabric_table_geometry,
    make_kuka_walls_one_sided,
    validate_camera_collision_specs,
)

_WORLD: FabricWorld = {
    "left_wall": {
        "scaling": "1.7 .03 1.1",
        "transform": "-0.45 -.45 .75 0. 0. 0. 1.",
    },
    "right_wall": {
        "scaling": "1.7 .03 1.1",
        "transform": "-0.45 .60 .75 0. 0. 0. 1.",
    },
    "back_wall": {
        "scaling": ".03 1.1 1.1",
        "transform": ".4 .075 .75 0. 0. 0. 1.",
    },
    "top_wall": {
        "scaling": "1.7 1.1 .03",
        "transform": "-.45 .08 1.30 0. 0. 0. 1.",
    },
}


def test_table_geometry_rejects_non_identity_rotation(tmp_path, monkeypatch) -> None:
    world_path = tmp_path / "rotated_table.yaml"
    world_path.write_text(
        "table:\n"
        "  env_index: all\n"
        "  type: box\n"
        "  scaling: 1.0 2.0 0.1\n"
        "  transform: 0.0 0.0 0.5 0.0 0.7071068 0.0 0.7071068\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "fabrics_sim.utils.path_utils.get_world_path",
        lambda _world_name: str(world_path),
    )

    with pytest.raises(ValueError, match="table rotation must be identity"):
        load_fabric_table_geometry("rotated_table")


def _geometry(world: FabricWorld, name: str) -> tuple[list[float], list[float]]:
    wall = world[name]
    scale = [float(value) for value in wall["scaling"].split()]
    center = [float(value) for value in wall["transform"].split()[:3]]
    return center, scale


def test_one_sided_wall_proxies_preserve_workspace_faces() -> None:
    world = make_kuka_walls_one_sided(copy.deepcopy(_WORLD))

    expected_faces = {
        "left_wall": (1, 1.0, -0.435),
        "right_wall": (1, -1.0, 0.585),
        "back_wall": (0, -1.0, 0.385),
        "top_wall": (2, -1.0, 1.285),
    }
    for name, (axis, valid_sign, expected_boundary) in expected_faces.items():
        center, scale = _geometry(world, name)
        boundary = center[axis] + valid_sign * scale[axis] * 0.5
        assert abs(boundary - expected_boundary) < 1.0e-9
        assert scale == [20.0, 20.0, 20.0]


def test_one_sided_wall_proxies_extend_only_into_forbidden_side() -> None:
    world = make_kuka_walls_one_sided(copy.deepcopy(_WORLD))

    # The robot-base origin is on the valid side of every boundary and must not
    # lie within any proxy box.
    origin = (0.0, 0.0, 0.0)
    for name in _WORLD:
        center, scale = _geometry(world, name)
        inside = all(abs(origin[axis] - center[axis]) <= scale[axis] * 0.5 for axis in range(3))
        assert not inside, name


def test_a_mount_collision_name_is_recognised_by_its_inverse_only() -> None:
    assert is_camera_mount_collision(camera_mount_collision_name("basler_center"))
    assert not is_camera_mount_collision("camera_left")
    assert not is_camera_mount_collision("camera_mount_")
    with pytest.raises(ValueError, match="empty key"):
        camera_mount_collision_name("")


def test_camera_collisions_replace_stale_yaml_obstacle() -> None:
    world = {
        "camera2": {
            "env_index": "all",
            "type": "box",
            "scaling": "0.50 0.45 0.6",
            "transform": "-0.75 -0.425 1.15 0 0 0 1",
        }
    }
    camera_collisions = {
        "camera_left": {
            "nominal_transform": (-0.65, -0.57, 0.58, 0.1, 0.2, 0.3, 0.9),
        },
        "camera_center": {
            "nominal_transform": (-1.18, 0.17, 0.63, 0.0, 0.0, 0.0, 1.0),
        },
    }

    configure_kuka_camera_collisions(world, camera_collisions)

    assert "camera2" not in world
    for object_name, spec in camera_collisions.items():
        camera = world[object_name]
        assert [float(value) for value in camera["scaling"].split()] == [
            CAMERA_COLLISION_SIDE_M
        ] * 3
        assert (
            tuple(float(value) for value in camera["transform"].split())
            == spec["nominal_transform"]
        )


def test_camera_collisions_are_omitted_without_scene_cameras() -> None:
    world = {"camera2": {}}

    configure_kuka_camera_collisions(world, None)

    assert world == {}


def test_camera_collisions_are_added_to_a_world_without_a_stale_obstacle() -> None:
    """A non-Kuka world still needs the camera objects."""
    world = {"table": {}}
    camera_collisions = {
        "camera_left": {
            "nominal_transform": (0.4, -0.3, 0.7, 0.0, 0.0, 0.0, 1.0),
        },
    }

    add_camera_collisions(world, camera_collisions)

    camera = world["camera_left"]
    assert [float(value) for value in camera["scaling"].split()] == [CAMERA_COLLISION_SIDE_M] * 3
    assert (
        tuple(float(value) for value in camera["transform"].split())
        == (camera_collisions["camera_left"]["nominal_transform"])
    )
    assert world["table"] == {}


def test_camera_collisions_reject_a_name_already_in_the_world() -> None:
    with pytest.raises(ValueError, match="conflicts with existing"):
        add_camera_collisions(
            {"camera_left": {}},
            {
                "camera_left": {
                    "nominal_transform": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                }
            },
        )


def test_camera_collisions_require_the_expected_stale_obstacle() -> None:
    with pytest.raises(ValueError, match="missing required obstacle 'camera2'"):
        configure_kuka_camera_collisions({}, None)


def test_camera_collision_specs_validate_nominal_poses() -> None:
    with pytest.raises(ValueError, match=r"XYZ \+ XYZW"):
        validate_camera_collision_specs(
            {
                "camera_left": {
                    "nominal_transform": cast(CameraPose, (1.0, 2.0, 3.0, 0.0, 0.0, 1.0)),
                }
            }
        )


def test_one_sided_walls_require_all_expected_kuka_boundaries() -> None:
    world = copy.deepcopy(_WORLD)
    del world["top_wall"]

    with pytest.raises(ValueError, match="missing required walls.*top_wall"):
        make_kuka_walls_one_sided(world)


_RIZON_SHARPA_WORLD_YAML = (
    "table:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: 0.735 1.22 0.03\n"
    "  transform: 0.585 0.0 0.215 0. 0. 0. 1.\n"
    "left_wall:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: 1.3 .03 1.1\n"
    "  transform: 0.2 .53 .75 0. 0. 0. 1.\n"
    "right_wall:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: 1.3 .03 1.1\n"
    "  transform: 0.2 -0.7 .75 0. 0. 0. 1.\n"
    "back_wall:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: .03 1.1 1.1\n"
    "  transform: -0.45 0.0 .75 0. 0. 0. 1.\n"
    "front_wall:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: .03 1.1 1.1\n"
    "  transform: 0.885 0.0 .75 0. 0. 0. 1.\n"
    "floor:\n"
    "  env_index: all\n"
    "  type: box\n"
    "  scaling: 1.7 1.1 .03\n"
    "  transform: 0. 0. 0. 0. 0. 0. 1.\n"
)


def _write_world(tmp_path, monkeypatch, name: str, contents: str) -> None:
    world_path = tmp_path / f"{name}.yaml"
    world_path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        "fabrics_sim.utils.path_utils.get_world_path",
        lambda _world_name: str(world_path),
    )


def _build_rizon_sharpa_world(tmp_path, monkeypatch) -> FabricWorld:
    _write_world(tmp_path, monkeypatch, "rizon4s_sharpa_boxes", _RIZON_SHARPA_WORLD_YAML)
    return build_fabric_world(
        world_name="rizon4s_sharpa_boxes",
        table_transforms=torch.tensor([[0.585, 0.0, 0.215, 0.0, 0.0, 0.0, 1.0]]),
        env_origins=torch.zeros(1, 3),
        robot_base_pos=(0.0, 0.0, 0.0),
        table_height_delta=0.0,
        camera_collisions=None,
    )


def test_table_transform_is_expressed_in_the_full_robot_base_frame(tmp_path, monkeypatch) -> None:
    _write_world(tmp_path, monkeypatch, "rizon4s_sharpa_boxes", _RIZON_SHARPA_WORLD_YAML)
    world = build_fabric_world(
        world_name="rizon4s_sharpa_boxes",
        # A translated environment and a nonzero robot base must still express
        # the table at the YAML's robot-relative x=+0.585.
        table_transforms=torch.tensor([[2.0, 0.0, 0.215, 0.0, 0.0, 0.0, 1.0]]),
        env_origins=torch.tensor([[2.0, 0.0, 0.0]]),
        robot_base_pos=(-0.585, 0.0, 0.0),
        table_height_delta=0.0,
        camera_collisions=None,
    )

    position, _ = _geometry(world, "table_0")
    assert position == pytest.approx([0.585, 0.0, 0.215])


def test_fabric_tables_follow_each_randomized_physical_pose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_world(tmp_path, monkeypatch, "rizon4s_sharpa_boxes", _RIZON_SHARPA_WORLD_YAML)
    half_yaw = math.radians(10.0) / 2.0
    relative_poses = torch.tensor(
        [
            [0.610, 0.020, 0.240, 0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)],
            [0.560, -0.020, 0.190, 0.0, 0.0, -math.sin(half_yaw), math.cos(half_yaw)],
        ]
    )
    origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 3.0, 0.0]])
    robot_base = (-0.585, 0.0, 0.0)
    world_poses = relative_poses.clone()
    world_poses[:, :3] += origins + torch.tensor(robot_base)
    world = build_fabric_world(
        world_name="rizon4s_sharpa_boxes",
        table_transforms=world_poses,
        env_origins=origins,
        robot_base_pos=robot_base,
        table_height_delta=0.0,
        camera_collisions=None,
    )
    assert "table" not in world
    for index, expected in enumerate(relative_poses):
        table = world[f"table_{index}"]
        assert table["env_index"] == index
        actual = torch.tensor([float(value) for value in table["transform"].split()])
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1.0e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_table_export_batches_host_reads_without_mutating_inputs(
    tmp_path, monkeypatch, dtype
) -> None:
    _write_world(
        tmp_path,
        monkeypatch,
        "tables",
        (
            "table:\n  env_index: all\n  type: box\n  scaling: 1.0 2.0 0.1\n"
            "  transform: 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        ),
    )
    poses = torch.tensor(
        [
            [11.5, -4.0, 2.0, 0.0, 0.0, 0.0, 1.0],
            [3.0, 2.0, 4.0, 0.0, 0.0, 0.6, 0.8],
            [-3.0, 4.0, 6.0, 0.0, 0.8, 0.0, 0.6],
        ],
        dtype=dtype,
    ).repeat_interleave(2, dim=0)
    transforms = poses[::2]  # Callers may pass a non-contiguous view.
    origins = torch.tensor([[10, -5, 0], [-2, 1, 1], [-4, 2, 3]], dtype=dtype)
    original_poses, original_origins = poses.clone(), origins.clone()

    def scalar_read(*args, **kwargs):
        raise AssertionError(
            "Per-element Tensor.item() synchronizes once per table coordinate on CUDA"
        )

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", scalar_read)
        world = build_fabric_world(
            world_name="tables",
            table_transforms=transforms,
            env_origins=origins,
            robot_base_pos=(0.5, 0.25, 0.75),
            table_height_delta=0.25,
            camera_collisions=None,
        )

    expected = [
        [1.0, 0.75, 1.0, 0.0, 0.0, 0.0, 1.0],
        [4.5, 0.75, 2.0, 0.0, 0.0, 0.6, 0.8],
        [0.5, 1.75, 2.0, 0.0, 0.8, 0.0, 0.6],
    ]
    assert list(world) == ["table_0", "table_1", "table_2"]
    for index, pose in enumerate(expected):
        table = world[f"table_{index}"]
        assert table["env_index"] == index
        assert table["scaling"] == "1.0 2.0 0.1"
        assert [float(value) for value in table["transform"].split()] == pytest.approx(pose)
    torch.testing.assert_close(poses, original_poses, rtol=0, atol=0)
    torch.testing.assert_close(origins, original_origins, rtol=0, atol=0)


def test_rizon_sharpa_boundary_proxies_preserve_workspace_faces(tmp_path, monkeypatch) -> None:
    world = _build_rizon_sharpa_world(tmp_path, monkeypatch)

    expected_faces = {
        "left_wall": (1, -1.0, 0.515),
        "right_wall": (1, 1.0, -0.685),
        "back_wall": (0, 1.0, -0.435),
        "front_wall": (0, -1.0, 0.87),
        "floor": (2, 1.0, 0.015),
    }
    for name, (axis, valid_sign, expected_boundary) in expected_faces.items():
        center, scale = _geometry(world, name)
        boundary = center[axis] + valid_sign * scale[axis] * 0.5
        assert abs(boundary - expected_boundary) < 1.0e-9, name
        assert scale == [20.0, 20.0, 20.0]


def test_rizon_sharpa_boundaries_extend_only_into_forbidden_side(tmp_path, monkeypatch) -> None:
    world = _build_rizon_sharpa_world(tmp_path, monkeypatch)

    # Reachable points above the table and beside it at base height are on the
    # valid side of every boundary, so no proxy may contain them.
    for probe in ((0.0, 0.0, 0.5), (0.0, 0.0, 0.1)):
        for name in ("left_wall", "right_wall", "back_wall", "front_wall", "floor"):
            center, scale = _geometry(world, name)
            inside = all(abs(probe[axis] - center[axis]) <= scale[axis] * 0.5 for axis in range(3))
            assert not inside, f"{name} contains {probe}"


def test_rizon_sharpa_tabletop_keeps_both_faces(tmp_path, monkeypatch) -> None:
    world = _build_rizon_sharpa_world(tmp_path, monkeypatch)

    _, scale = _geometry(world, "table_0")
    assert scale == [0.735, 1.22, 0.03]
    assert ONE_SIDED_BOUNDARY_DEBUG_KEY not in world["table_0"]


def test_collision_visualizer_uses_boundary_planes_instead_of_large_proxies() -> None:
    world = copy.deepcopy(_WORLD)
    for wall in world.values():
        wall["type"] = "box"
        wall["env_index"] = "all"
    make_kuka_walls_one_sided(world)

    env_origins = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    marker_data = build_fabric_obstacle_marker_data(
        world, env_origins, robot_base_pos=(0.0, 0.0, 0.0)
    )

    # Four planes and four two-piece arrows in each of two environments.
    assert marker_data["positions"].shape == (8, 3)
    assert marker_data["arrow_positions"].shape == (16, 3)
    assert marker_data["marker_indices"].tolist() == [1] * 8
    assert marker_data["arrow_marker_indices"].tolist() == [0, 1] * 8

    # First marker is the left wall in env 0. It retains the original wall
    # footprint, with only its normal-axis thickness reduced for display.
    assert torch.allclose(marker_data["scales"][0], torch.tensor([1.7, 0.006, 1.1]))
    assert torch.allclose(marker_data["positions"][0], torch.tensor([-0.45, -0.438, 0.75]))
    assert torch.allclose(marker_data["arrow_positions"][0], torch.tensor([-0.45, -0.385, 0.75]))
    assert torch.allclose(marker_data["arrow_positions"][1], torch.tensor([-0.45, -0.325, 0.75]))

    # The second instance is the same wall translated to env 1.
    assert torch.allclose(marker_data["positions"][1], torch.tensor([2.55, -0.438, 0.75]))


def test_collision_visualizer_draws_wall_normal_arrows() -> None:
    world = copy.deepcopy(_WORLD)
    for wall in world.values():
        wall["type"] = "box"
        wall["env_index"] = "all"
    make_kuka_walls_one_sided(world)

    arrow_data = build_fabric_wall_arrow_line_data(
        world,
        torch.tensor([[0.0, 0.0, 0.0]]),
        robot_base_pos=(0.0, 0.0, 0.0),
    )
    assert len(arrow_data["starts"]) == 4 * 3


# ---------------------------------------------------------------------------
# world_signed_distance: the sampler-side feasibility query
# ---------------------------------------------------------------------------

_WSD_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _box_sdf(points: torch.Tensor, center: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Exact signed distance to an axis-aligned box (any leading shape)."""
    q = (points - center).abs() - half
    outside = q.clamp(min=0.0).norm(dim=-1)
    inside = q.max(dim=-1).values.clamp(max=0.0)
    return outside + inside


def _analytic_world_sdf(
    world: FabricWorld, env: int, points: torch.Tensor, max_depth: float
) -> torch.Tensor:
    """Min over every box in ``world`` present in ``env`` of the analytic box SDF."""
    best = torch.full(points.shape[:-1], max_depth, dtype=points.dtype)
    for obj in world.values():
        if obj.get("env_index", "all") not in ("all", env):
            continue
        if obj["type"] != "box":
            raise AssertionError("test worlds are box-only")
        center = torch.tensor([float(v) for v in obj["transform"].split()[:3]], dtype=points.dtype)
        half = torch.tensor([float(v) for v in obj["scaling"].split()], dtype=points.dtype) / 2.0
        best = torch.minimum(best, _box_sdf(points, center, half))
    return best


def _kuka_world(num_envs: int) -> FabricWorld:
    """Kuka world with a slightly different table pose per env (env frame == base frame)."""
    nominal = torch.tensor([-0.5725, 0.088, 0.235, 0.0, 0.0, 0.0, 1.0])
    env_origins = torch.arange(num_envs, dtype=torch.float32)[:, None] * torch.tensor(
        [3.0, 0.0, 0.0]
    )
    table_transforms = nominal.repeat(num_envs, 1)
    table_transforms[:, :3] += env_origins
    table_transforms[:, 0] += 0.05 * torch.arange(num_envs, dtype=torch.float32)  # per-env x jitter
    return build_fabric_world(
        world_name="kuka_allegro_boxes",
        table_transforms=table_transforms,
        env_origins=env_origins,
        robot_base_pos=(0.0, 0.0, 0.0),
        table_height_delta=0.0,
        camera_collisions=None,
    )


def test_world_signed_distance_matches_the_analytic_box_sdf_per_env() -> None:
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from dextrah.fabric.world import (
        WORLD_SIGNED_DISTANCE_MAX_DEPTH,
        make_world_model,
        world_signed_distance,
    )

    num_envs = 3
    world = _kuka_world(num_envs)
    model = make_world_model(world, num_envs, _WSD_DEVICE)
    gen = torch.Generator().manual_seed(0)
    # Span the reach sampler's shell and a bit beyond every boundary face.
    points = torch.rand(num_envs, 512, 3, generator=gen) * torch.tensor(
        [2.2, 2.0, 1.6]
    ) + torch.tensor([-1.6, -1.0, -0.2])
    got = world_signed_distance(model, points.to(_WSD_DEVICE)).cpu()
    expected = torch.stack(
        [
            _analytic_world_sdf(world, env, points[env], WORLD_SIGNED_DISTANCE_MAX_DEPTH)
            for env in range(num_envs)
        ]
    )
    assert got.shape == (num_envs, 512)
    torch.testing.assert_close(got, expected, atol=2e-3, rtol=0.0)
    # The per-env tables differ, so the per-env answers must differ too.
    assert not torch.allclose(got[0], got[1])
    # The radius is a uniform shift.
    shifted = world_signed_distance(model, points.to(_WSD_DEVICE), radius=0.02).cpu()
    torch.testing.assert_close(shifted, got - 0.02, atol=1e-6, rtol=0.0)


def test_world_signed_distance_forbids_the_kuka_half_spaces() -> None:
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from dextrah.fabric.world import make_world_model, world_signed_distance

    world = _kuka_world(1)
    model = make_world_model(world, 1, _WSD_DEVICE)
    # Faces of kuka_allegro_boxes (box center ± half thickness .015): back x=.385,
    # left y=-.435, right y=.585 are ONE-SIDED (make_kuka_walls_one_sided), so 5 cm
    # beyond each face is 5 cm inside the proxy. The floor (top face z=.215) is NOT in
    # the one-sided set: it stays a 3 cm slab, so 5 cm below its top is 2 cm clear of
    # its underside — the fabric does not forbid the space under the floor, only the slab.
    # fmt: off
    probes = torch.tensor([
        [0.385 + 0.05, 0.075, 0.6], [0.385 - 0.05, 0.075, 0.6],      # back wall
        [-0.45, -0.435 - 0.05, 0.6], [-0.45, -0.435 + 0.05, 0.6],    # left wall
        [-0.45, 0.585 + 0.05, 0.6], [-0.45, 0.585 - 0.05, 0.6],      # right wall
        [-0.1, 0.3, 0.215 - 0.05], [-0.1, 0.3, 0.215 + 0.05],        # floor slab
    ])[None]
    # fmt: on
    got = world_signed_distance(model, probes.to(_WSD_DEVICE)).cpu()[0]
    expected = torch.tensor([-0.05, 0.05] * 3 + [0.02, 0.05])
    torch.testing.assert_close(got, expected, atol=2e-3, rtol=0.0)
    # A fingertip sphere (r=.02) plus a 2 cm standoff makes the free-side probes
    # infeasible once the margin exceeds their 5 cm clearance.
    with_margin = world_signed_distance(model, probes.to(_WSD_DEVICE), radius=0.02).cpu()[0]
    assert bool((with_margin[1::2] > 0.02).all())
    assert bool((with_margin[1::2] < 0.04).all())


def test_world_signed_distance_sees_per_env_tables_and_camera_mounts() -> None:
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from dextrah.fabric.world import make_world_model, world_signed_distance

    num_envs = 2
    world = _kuka_world(num_envs)
    # Above the nominal table top (.235 + .015 = .25) by 3 cm at its center: table_0 is
    # at x=-.5725, table_1 shifted +.05, so the same env-frame point sits over both.
    over_table = torch.tensor([[[-0.55, 0.088, 0.28]]] * num_envs)
    model = make_world_model(world, num_envs, _WSD_DEVICE)
    got = world_signed_distance(model, over_table.to(_WSD_DEVICE)).cpu()
    torch.testing.assert_close(got, torch.full((num_envs, 1), 0.03), atol=2e-3, rtol=0.0)

    # A camera mount added to the world becomes an obstacle for the query too.
    spec = {"camera_left": {"nominal_transform": (-0.6, 0.3, 0.9, 0.0, 0.0, 0.0, 1.0)}}
    with_camera = build_fabric_world(
        world_name="kuka_allegro_boxes",
        table_transforms=torch.tensor([[-0.5725, 0.088, 0.235, 0.0, 0.0, 0.0, 1.0]] * num_envs),
        env_origins=torch.zeros(num_envs, 3),
        robot_base_pos=(0.0, 0.0, 0.0),
        table_height_delta=0.0,
        camera_collisions=spec,
    )
    assert "camera_left" in with_camera
    at_camera = torch.tensor([[[-0.6, 0.3, 0.9]]] * num_envs)
    plain = world_signed_distance(model, at_camera.to(_WSD_DEVICE)).cpu()
    cam_model = make_world_model(with_camera, num_envs, _WSD_DEVICE)
    blocked = world_signed_distance(cam_model, at_camera.to(_WSD_DEVICE)).cpu()
    assert bool((plain > 0.1).all())
    assert bool((blocked < 0.0).all())


def test_world_signed_distance_applies_the_robot_base_offset_and_validates_shapes() -> None:
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from dextrah.fabric.world import make_world_model, world_signed_distance

    world = _kuka_world(1)
    model = make_world_model(world, 1, _WSD_DEVICE)
    probe = torch.tensor([[[-0.1, 0.3, 0.215 + 0.05]]])
    base = world_signed_distance(model, probe.to(_WSD_DEVICE)).cpu()
    # A robot base .75 m above the env origin puts the same env-frame point .75 m
    # lower in the fabric world; the answer must be the analytic SDF of the shifted point.
    lifted = world_signed_distance(
        model, probe.to(_WSD_DEVICE), robot_base_pos=(0.0, 0.0, 0.75)
    ).cpu()
    torch.testing.assert_close(base, torch.tensor([[0.05]]), atol=2e-3, rtol=0.0)
    from dextrah.fabric.world import WORLD_SIGNED_DISTANCE_MAX_DEPTH

    shifted = probe[0] - torch.tensor([0.0, 0.0, 0.75])
    torch.testing.assert_close(
        lifted[0],
        _analytic_world_sdf(world, 0, shifted, WORLD_SIGNED_DISTANCE_MAX_DEPTH),
        atol=2e-3,
        rtol=0.0,
    )
    with pytest.raises(ValueError, match="num_envs, num_points, 3"):
        world_signed_distance(model, torch.zeros(1, 3, device=_WSD_DEVICE))
    with pytest.raises(ValueError, match="envs"):
        world_signed_distance(model, torch.zeros(2, 4, 3, device=_WSD_DEVICE))


def test_world_signed_distance_flat_matches_the_batched_form() -> None:
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from dextrah.fabric.world import (
        make_world_model,
        world_signed_distance,
        world_signed_distance_flat,
    )

    num_envs = 3
    world = _kuka_world(num_envs)
    model = make_world_model(world, num_envs, _WSD_DEVICE)
    gen = torch.Generator().manual_seed(1)
    m = 300
    points = torch.rand(m, 3, generator=gen) * torch.tensor([2.2, 2.0, 1.6]) + torch.tensor(
        [-1.6, -1.0, -0.2]
    )
    env_ids = torch.randint(0, num_envs, (m,), generator=gen)
    flat = world_signed_distance_flat(
        model, points.to(_WSD_DEVICE), env_ids.to(_WSD_DEVICE), radius=0.02
    ).cpu()
    # Gather the same answers from the batched form.
    batched = world_signed_distance(
        model, points[None].repeat(num_envs, 1, 1).to(_WSD_DEVICE), radius=0.02
    ).cpu()
    torch.testing.assert_close(flat, batched[env_ids, torch.arange(m)], atol=1e-6, rtol=0.0)
    assert flat.shape == (m,)
    with pytest.raises(ValueError, match=r"\(m, 3\)"):
        world_signed_distance_flat(
            model,
            torch.zeros(1, 2, 3, device=_WSD_DEVICE),
            torch.zeros(1, dtype=torch.long, device=_WSD_DEVICE),
        )
    with pytest.raises(ValueError, match="env_ids"):
        world_signed_distance_flat(
            model,
            torch.zeros(4, 3, device=_WSD_DEVICE),
            torch.zeros(3, dtype=torch.long, device=_WSD_DEVICE),
        )
    with pytest.raises(ValueError, match="out of range"):
        world_signed_distance_flat(
            model,
            torch.zeros(2, 3, device=_WSD_DEVICE),
            torch.tensor([0, num_envs], device=_WSD_DEVICE),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GlobalFabric needs CUDA")
def test_world_signed_distance_matches_the_fabric_repulsion_term() -> None:
    """Parity with the fabric: build kuka_allegro GlobalFabric on the same world,
    evaluate once, and compare our query at the collision-sphere centers with the
    fabric's own ``signed_distance`` (which is ``|closest - center| - r_i`` minimised
    over the world meshes AND the active self-collision pairs). Ours must never be
    smaller than the fabric's (we lack the pair term), and must match wherever the
    world is the closer obstacle."""
    pytest.importorskip("warp")
    pytest.importorskip("fabrics_sim")
    from fabrics_sim.fabrics.global_fabric import GlobalFabric
    from fabrics_sim.utils.utils import initialize_warp

    from dextrah.fabric.world import make_world_model, world_signed_distance

    initialize_warp("0")
    device = "cuda:0"
    num_envs = 4
    world = _kuka_world(num_envs)
    model = make_world_model(world, num_envs, device)
    object_ids, object_indicator, object_transforms, object_velocities = model.get_object_ids()

    fabric = GlobalFabric("kuka_allegro.yaml", num_envs, device, 1.0 / 60.0, graph_capturable=False)
    fabric.set_action_mode("cspace_pos")
    gen = torch.Generator(device="cpu").manual_seed(2)
    q = fabric.default_config.clone()
    q += (torch.rand(q.shape, generator=gen) * 0.3 - 0.15).to(device)  # wiggle the arm a little
    qd = torch.zeros_like(q)
    targets = {}
    for body_part in fabric.body_parts:
        targets[body_part["name"] + "_cspace"] = q[:, body_part["joint_indices"]].clone()
    for arm_part in fabric.arm_parts:
        targets[arm_part["name"] + "_pose"] = (
            fabric.get_palm_pose(q, "euler_zyx", arm_name=arm_part["name"]).detach().clone()
        )
    targets["torque"] = torch.zeros_like(q)
    fabric.set_features(
        targets,
        batched_cspace_position=q,
        batched_cspace_velocity=qd,
        object_ids=object_ids,
        object_indicator=object_indicator,
        object_transforms=object_transforms,
        object_velocities=object_velocities,
        sphere_repulsion_weights=fabric.create_sphere_repulsion_weights(),
    )
    fabric.eval_natural(q, qd, 1.0 / 60.0)
    torch.cuda.synchronize()

    centers = fabric.get_taskmap_position("body_points")
    radii = torch.tensor(fabric.get_sphere_radii(), device=device, dtype=torch.float32)
    centers = centers.reshape(num_envs, radii.numel(), 3)
    fabric_sd = fabric.base_fabric_repulsion.signed_distance.reshape(num_envs, radii.numel())

    ours = world_signed_distance(model, centers) - radii[None]
    # Never below the fabric's minimum (it may include a closer self-collision pair) ...
    assert bool((ours >= fabric_sd - 2e-3).all()), (ours - fabric_sd).min().item()
    # ... and identical wherever the world is the closer obstacle: that is the large
    # majority of spheres at a near-home posture.
    same = (ours - fabric_sd).abs() <= 2e-3
    assert same.float().mean().item() >= 0.9, same.float().mean().item()
    # Sanity: the hand spheres (r=.02) are well clear of the walls near home (> 10 cm);
    # the r=.12 base-link sphere legitimately hugs the floor slab, so it is excluded.
    hand = radii <= 0.021
    assert bool((ours[:, hand] > 0.10).all()), ours[:, hand].min().item()
