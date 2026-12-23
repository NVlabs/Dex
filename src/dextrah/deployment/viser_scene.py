"""Robot Viser scene for the deployment observer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from dextrah.deployment.fabric_collision_visualizer import (
    FabricObstacleMarkerData,
    build_fabric_obstacle_marker_data,
    build_fabric_wall_arrow_line_data,
)
from dextrah.deployment.tactile_image import tactile_maps_to_rgb
from dextrah.deployment.viser_streams import (
    collision_sphere_colors,
    collision_sphere_opacities,
    policy_stereo_to_rgb,
    select_fabric_world_environment,
    select_policy_stereo_environment,
)
from dextrah.fabric.world import (
    CAMERA_COLLISION_OBJECTS,
    CameraCollisionSpecs,
    FabricWorld,
    is_camera_mount_collision,
)
from dextrah.robots.base import RobotProfile
from dextrah.robots.kuka_allegro.camera_calibration import (
    policy_camera_pose_xyzw,
    vertical_fov_and_aspect,
)

if TYPE_CHECKING:
    import viser
    from viser.extras import ViserUrdf


_SUPPORTED_VISER_PROFILE_NAMES = frozenset(("kuka_allegro", "rizon4s_sharpa"))
_TACTILE_CAMERA_PANEL_WIDTH = 0.60
_TACTILE_CAMERA_PANEL_GAP = 0.25
_TACTILE_CAMERA_PANEL_DEPTH_OFFSET = 0.10
_CAMERA_FRUSTUM_SCALE = (0.25, 0.25, 0.07)
_TACTILE_CAMERA_PANEL_WXYZ = (1.0, 0.0, 0.0, 0.0)


def tactile_camera_panel_position(
    panel_height: float,
    camera_vertical_fov: float,
) -> tuple[float, float, float]:
    """Place the tactile panel just above the right frustum's image plane."""
    camera_image_height = 2.0 * math.tan(camera_vertical_fov * 0.5) * _CAMERA_FRUSTUM_SCALE[1]
    return (
        0.0,
        -0.5 * (camera_image_height + panel_height) - _TACTILE_CAMERA_PANEL_GAP,
        _CAMERA_FRUSTUM_SCALE[2] + _TACTILE_CAMERA_PANEL_DEPTH_OFFSET,
    )


def tactile_camera_panel_orientation() -> tuple[float, float, float, float]:
    """Keep the tactile panel aligned with the right camera image plane."""
    return _TACTILE_CAMERA_PANEL_WXYZ


def tactile_scene_maps_to_rgb(
    tactile_maps: np.ndarray,
    *,
    finger_names: Sequence[str],
    contact_force_magnitudes: Sequence[float] | None,
) -> np.ndarray:
    """Render scene finger columns right-to-left while keeping labels readable."""
    reversed_forces = None
    if contact_force_magnitudes is not None:
        reversed_forces = tuple(reversed(contact_force_magnitudes))
    return tactile_maps_to_rgb(
        tactile_maps[::-1],
        finger_names=tuple(reversed(finger_names)),
        contact_force_magnitudes=reversed_forces,
        scale=2,
    )


def _validate_viser_profile_name(profile_name: str) -> None:
    if profile_name not in _SUPPORTED_VISER_PROFILE_NAMES:
        raise ValueError(
            f"Viser scene received unsupported profile {profile_name!r}; "
            f"expected one of {sorted(_SUPPORTED_VISER_PROFILE_NAMES)}"
        )


def _xyzw_to_wxyz(
    quaternion: torch.Tensor | np.ndarray | tuple[float, ...],
) -> tuple[float, float, float, float]:
    x, y, z, w = (float(value) for value in quaternion)
    return w, x, y, z


def policy_camera_poses_from_collision_specs(
    camera_collisions: CameraCollisionSpecs,
    camera_flip_side: str,
) -> dict[str, tuple[float, ...]]:
    """Nominal policy-frame camera poses from a run's camera collision specs.

    The specs carry each active camera's physical optical pose from the
    training run's camera rig. The flip realigns a pose with its
    postprocessed policy image, mirroring the live-stream update in
    ``update_collision_components``. A mount box of an unrendered cell camera
    stays a world obstacle and yields no pose, since no image comes from it.

    Raises:
        ValueError: If a spec name is neither a known camera collision object
            nor a camera mount.
    """
    side_by_object = {name: side for side, name in CAMERA_COLLISION_OBJECTS.items()}
    rendered = [name for name in camera_collisions if not is_camera_mount_collision(name)]
    unknown = set(rendered) - set(side_by_object)
    if unknown:
        raise ValueError(
            f"Unknown camera collision object names {sorted(unknown)}; "
            f"expected a subset of {sorted(side_by_object)} or camera mounts."
        )
    poses: dict[str, tuple[float, ...]] = {}
    for object_name in rendered:
        spec = camera_collisions[object_name]
        side = side_by_object[object_name]
        poses[side] = policy_camera_pose_xyzw(
            spec["nominal_transform"],
            rotate_180=camera_flip_side == side,
        )
    return poses


def _load_robot(
    server: viser.ViserServer,
    profile: RobotProfile,
) -> tuple[ViserUrdf, list[int]]:
    try:
        import yourdfpy
        from fabrics_sim.utils.path_utils import get_robot_urdf_path
        from viser.extras import ViserUrdf
    except ImportError as error:
        raise RuntimeError(
            "Robot visualization requires the 'viser' optional dependencies: "
            "pip install -e '.[viser]'"
        ) from error

    urdf_path = get_robot_urdf_path(
        profile.cfg.asset_tree, profile.cfg.urdf_dir, profile.cfg.urdf_model
    )
    urdf = yourdfpy.URDF.load(str(urdf_path))
    joint_names = [joint.name for joint in urdf.actuated_joints]
    missing = [name for name in profile.cfg.joint_names if name not in joint_names]
    if missing:
        raise RuntimeError(f"URDF is missing profile joints: {missing}")
    profile_to_urdf = [profile.cfg.joint_names.index(name) for name in joint_names]
    print(f"[viser] Loading robot URDF: {urdf_path}")
    return ViserUrdf(server, urdf, root_node_name="/robot"), profile_to_urdf


def _marker_data(
    world: FabricWorld,
    robot_base_pos: tuple[float, float, float],
) -> FabricObstacleMarkerData:
    return build_fabric_obstacle_marker_data(
        world,
        torch.zeros((1, 3)),
        robot_base_pos,
    )


def _add_reference_table(
    server: viser.ViserServer,
    world: FabricWorld,
    robot_base_pos: tuple[float, float, float],
) -> viser.BoxHandle | None:
    marker_data = _marker_data(world, robot_base_pos)
    names = list(world)
    try:
        table_index = names.index("table_0")
    except ValueError:
        return None
    return server.scene.add_box(
        "/table",
        dimensions=tuple(float(value) for value in marker_data["scales"][table_index]),
        position=tuple(float(value) for value in marker_data["positions"][table_index]),
        wxyz=_xyzw_to_wxyz(marker_data["orientations"][table_index]),
        color=(115, 86, 58),
    )


def _update_reference_table(
    handle: viser.BoxHandle | None,
    world: FabricWorld,
    robot_base_pos: tuple[float, float, float],
) -> None:
    if handle is None:
        return
    marker_data = _marker_data(world, robot_base_pos)
    table_index = list(world).index("table_0")
    handle.position = tuple(float(value) for value in marker_data["positions"][table_index])
    handle.wxyz = _xyzw_to_wxyz(marker_data["orientations"][table_index])


def _add_collision_scene(
    server: viser.ViserServer,
    world: FabricWorld,
    robot_base_pos: tuple[float, float, float],
) -> tuple[viser.FrameHandle, list[viser.BoxHandle]]:
    root = server.scene.add_frame("/fabric_collisions", show_axes=False, visible=False)
    marker_data = _marker_data(world, robot_base_pos)
    obstacle_handles = []
    for index in range(marker_data["positions"].shape[0]):
        is_wall = int(marker_data["marker_indices"][index]) == 1
        obstacle_handles.append(
            server.scene.add_box(
                f"/fabric_collisions/obstacles/{index}",
                dimensions=tuple(float(value) for value in marker_data["scales"][index]),
                position=tuple(float(value) for value in marker_data["positions"][index]),
                wxyz=_xyzw_to_wxyz(marker_data["orientations"][index]),
                color=(0, 205, 230) if is_wall else (35, 90, 255),
                opacity=0.08 if is_wall else 0.12,
            )
        )

    arrow_data = build_fabric_wall_arrow_line_data(world, torch.zeros((1, 3)), robot_base_pos)
    if arrow_data["starts"]:
        points = np.stack(
            (np.asarray(arrow_data["starts"]), np.asarray(arrow_data["ends"])),
            axis=1,
        )
        server.scene.add_line_segments(
            "/fabric_collisions/wall_normals",
            points=points,
            colors=(25, 255, 51),
            line_width=2.0,
        )
    return root, obstacle_handles


def _update_collision_obstacles(
    handles: list[viser.BoxHandle],
    world: FabricWorld,
    robot_base_pos: tuple[float, float, float],
    overrides: dict[str, torch.Tensor],
) -> None:
    marker_data = build_fabric_obstacle_marker_data(
        world,
        torch.zeros((1, 3)),
        robot_base_pos,
        transform_overrides=overrides,
    )
    if marker_data["positions"].shape[0] != len(handles):
        raise RuntimeError("Selected Fabric environment changed obstacle count")
    for index, handle in enumerate(handles):
        handle.position = tuple(float(value) for value in marker_data["positions"][index])
        handle.wxyz = _xyzw_to_wxyz(marker_data["orientations"][index])


class RobotViserScene:
    """Render one selected environment from batched robot state."""

    def __init__(
        self,
        *,
        profile: RobotProfile,
        world: FabricWorld,
        policy_camera_poses: dict[str, tuple[float, ...]],
        camera_flip_side: str,
        num_envs: int,
        host: str,
        port: int,
        image_shape: tuple[int, int] | None,
        tactile_shape: tuple[int, int, int] | None,
        tactile_finger_names: tuple[str, ...] | None,
        object_truth: bool,
        server: viser.ViserServer | None = None,
    ) -> None:
        _validate_viser_profile_name(profile.cfg.name)
        if num_envs <= 0:
            raise ValueError(f"Number of environments must be positive, got {num_envs}")
        if camera_flip_side not in ("left", "right", "none"):
            raise ValueError(
                f"Camera flip side must be 'left', 'right', or 'none'; got {camera_flip_side!r}"
            )
        if image_shape is not None and set(policy_camera_poses) != {"left", "right"}:
            raise ValueError(
                "Stereo camera images require policy camera poses for both eyes; "
                f"got {sorted(policy_camera_poses)}"
            )
        if (tactile_shape is None) != (tactile_finger_names is None):
            raise ValueError(
                "Tactile shape and finger names must either both be configured or both be absent"
            )
        if tactile_shape is not None and tactile_finger_names is not None:
            if any(size <= 0 for size in tactile_shape):
                raise ValueError(f"Tactile dimensions must be positive, got {tactile_shape}")
            if len(tactile_finger_names) != tactile_shape[0]:
                raise ValueError(
                    f"Tactile finger count {tactile_shape[0]} does not match "
                    f"the {len(tactile_finger_names)} configured names"
                )
        try:
            import viser
        except ImportError as error:
            raise RuntimeError("Viser is not installed. Run: pip install -e '.[viser]'") from error

        self.profile = profile
        self.num_envs = num_envs
        self._policy_camera_poses = dict(policy_camera_poses)
        self._camera_flip_side = camera_flip_side
        self._worlds = tuple(
            select_fabric_world_environment(world, num_envs, index) for index in range(num_envs)
        )
        self._rendered_environment = 0
        if server is None:
            server = viser.ViserServer(host=host, port=port)
            print(f"[viser] Open http://<this-machine>:{port}")
        self.server = server
        self.server.scene.add_frame("/world", axes_length=0.12, axes_radius=0.005)
        self.server.scene.add_grid("/floor", width=2.0, height=2.0, cell_size=0.1)
        self._table = _add_reference_table(self.server, self._worlds[0], profile.cfg.robot_base_pos)
        self._robot, self._profile_to_urdf = _load_robot(self.server, profile)

        self._collision_root, self._obstacle_handles = _add_collision_scene(
            self.server, self._worlds[0], profile.cfg.robot_base_pos
        )
        collision_toggle = self.server.gui.add_checkbox(
            "Fabric collision geometry", initial_value=False
        )

        @collision_toggle.on_update
        def _toggle_collisions(_) -> None:
            self._collision_root.visible = bool(collision_toggle.value)

        self._pred_marker = self.server.scene.add_icosphere(
            "/pred_obj_pos",
            radius=0.02,
            color=(255, 45, 45),
            position=(0.0, 0.0, 0.0),
            visible=False,
        )

        # The sim plant's object pose beside the prediction, hidden until its first frame.
        self._truth_pose = None
        if object_truth:
            self._truth_root = self.server.scene.add_frame(
                "/object_truth", show_axes=False, visible=False
            )
            self._truth_pose = self.server.scene.add_frame(
                "/object_truth/pose", axes_length=0.08, axes_radius=0.003
            )
            self.server.scene.add_icosphere(
                "/object_truth/pose/center", radius=0.018, color=(40, 220, 255)
            )
            self._truth_toggle = self.server.gui.add_checkbox(
                "Simulation ground truth", initial_value=True
            )
            self._truth_seen = False

            @self._truth_toggle.on_update
            def _toggle_truth(_) -> None:
                self._truth_root.visible = bool(self._truth_toggle.value and self._truth_seen)

        self._tactile_finger_names = tactile_finger_names
        self._tactile_image = None
        self._tactile_scene_image = None
        self._tactile_scene_placeholder = None
        self._tactile_scene_panel_height = None
        if tactile_shape is not None and tactile_finger_names is not None:
            tactile_placeholder = tactile_maps_to_rgb(
                np.zeros(tactile_shape, dtype=np.uint8),
                finger_names=tactile_finger_names,
                contact_force_magnitudes=None,
                scale=2,
            )
            with self.server.gui.add_folder("Policy tactile input"):
                self._tactile_image = self.server.gui.add_image(
                    tactile_placeholder,
                    label="TacMap deformation and contact",
                    format="jpeg",
                    jpeg_quality=90,
                )
            self._tactile_scene_placeholder = tactile_scene_maps_to_rgb(
                np.zeros(tactile_shape, dtype=np.uint8),
                finger_names=tactile_finger_names,
                contact_force_magnitudes=None,
            )
            self._tactile_scene_panel_height = (
                _TACTILE_CAMERA_PANEL_WIDTH
                * tactile_placeholder.shape[0]
                / tactile_placeholder.shape[1]
            )
        self._left_policy_image = None
        self._right_policy_image = None
        if image_shape is not None:
            camera_placeholder = np.zeros((*image_shape, 3), dtype=np.uint8)
            with self.server.gui.add_folder("Policy camera inputs"):
                self._left_policy_image = self.server.gui.add_image(
                    camera_placeholder,
                    label="Left (postprocessed)",
                    format="jpeg",
                    jpeg_quality=80,
                )
                self._right_policy_image = self.server.gui.add_image(
                    camera_placeholder,
                    label="Right (postprocessed)",
                    format="jpeg",
                    jpeg_quality=80,
                )
        self._environment_slider = None
        if num_envs > 1:
            self._environment_slider = self.server.gui.add_slider(
                "Environment",
                min=0,
                max=num_envs - 1,
                step=1,
                initial_value=0,
                hint="Only the selected environment is rendered.",
            )
        self.status = self.server.gui.add_markdown("Waiting for visualization data.")
        self._sphere_handles: list[viser.IcosphereHandle] = []

    @property
    def selected_environment(self) -> int:
        if self._environment_slider is None:
            return 0
        return int(self._environment_slider.value)

    def _select_batch_row(self, tensor: torch.Tensor, name: str) -> torch.Tensor:
        if tensor.ndim == 0 or tensor.shape[0] != self.num_envs:
            raise ValueError(
                f"{name} must have batch size {self.num_envs}, got {tuple(tensor.shape)}"
            )
        return tensor[self.selected_environment]

    def _update_selected_world(
        self,
        overrides: dict[str, torch.Tensor] | None = None,
    ) -> None:
        environment_index = self.selected_environment
        world = self._worlds[environment_index]
        if environment_index != self._rendered_environment:
            _update_reference_table(self._table, world, self.profile.cfg.robot_base_pos)
            self._rendered_environment = environment_index
        _update_collision_obstacles(
            self._obstacle_handles,
            world,
            self.profile.cfg.robot_base_pos,
            {} if overrides is None else overrides,
        )

    def update_robot(self, robot_q: torch.Tensor) -> None:
        q = self._select_batch_row(robot_q, "robot_q")
        configuration = q.detach().cpu().numpy()[self._profile_to_urdf]
        self._robot.update_cfg(configuration)

    def update_prediction(self, prediction: torch.Tensor | None) -> None:
        if prediction is None:
            self._pred_marker.visible = False
            return
        prediction = self._select_batch_row(prediction, "object prediction").detach().cpu()
        self._pred_marker.position = tuple(float(value) for value in prediction[:3])
        self._pred_marker.visible = True

    def update_truth(self, position: torch.Tensor, rotation_xyzw: torch.Tensor) -> None:
        """Move the truth frame to the sim plant's object pose: ``position`` (N, 3) and
        ``rotation_xyzw`` (N, 4) in the prediction's frame."""
        if self._truth_pose is None:
            raise RuntimeError("Object truth was not enabled for this Viser scene")
        position = self._select_batch_row(position, "object position").detach().cpu()
        rotation_xyzw = self._select_batch_row(rotation_xyzw, "object rotation").detach().cpu()
        with self.server.atomic():
            self._truth_pose.position = tuple(float(value) for value in position[:3])
            self._truth_pose.wxyz = _xyzw_to_wxyz(rotation_xyzw[:4])
            self._truth_seen = True
            self._truth_root.visible = bool(self._truth_toggle.value)

    def update_policy_stereo(self, stereo: torch.Tensor) -> None:
        if self._left_policy_image is None or self._right_policy_image is None:
            raise RuntimeError("Policy camera images were not enabled for this Viser scene")
        stereo = select_policy_stereo_environment(stereo, self.selected_environment)
        left, right = policy_stereo_to_rgb(stereo)
        left_rgb = left.numpy()
        right_rgb = right.numpy()
        self._left_policy_image.image = left_rgb
        self._right_policy_image.image = right_rgb
        self._draw_camera_frustum("left", left_rgb)
        self._draw_camera_frustum("right", right_rgb)

    def update_tactile(
        self,
        tactile: torch.Tensor,
        contact_force_magnitudes: torch.Tensor | None,
    ) -> None:
        """Render the selected environment's policy-facing TacMaps."""
        if self._tactile_image is None or self._tactile_finger_names is None:
            raise RuntimeError("Tactile input was not enabled for this Viser scene")
        selected_tactile = self._select_batch_row(tactile, "tactile input").detach().cpu()
        selected_forces = None
        if contact_force_magnitudes is not None:
            selected_forces = (
                self._select_batch_row(contact_force_magnitudes, "contact-force magnitudes")
                .detach()
                .cpu()
                .tolist()
            )
        selected_tactile_numpy = selected_tactile.numpy()
        self._tactile_image.image = tactile_maps_to_rgb(
            selected_tactile_numpy,
            finger_names=self._tactile_finger_names,
            contact_force_magnitudes=selected_forces,
            scale=2,
        )
        if self._tactile_scene_image is not None:
            self._tactile_scene_image.image = tactile_scene_maps_to_rgb(
                selected_tactile_numpy,
                finger_names=self._tactile_finger_names,
                contact_force_magnitudes=selected_forces,
            )

    def _draw_camera_frustum(self, side: str, image: np.ndarray) -> None:
        pose = self._policy_camera_poses[side]
        fov, aspect = vertical_fov_and_aspect(image.shape[1], image.shape[0])
        self.server.scene.add_camera_frustum(
            f"/policy_cameras/{side}",
            fov=fov,
            aspect=aspect,
            scale=_CAMERA_FRUSTUM_SCALE,
            line_width=2.0,
            color=(80, 220, 120) if side == "left" else (80, 150, 255),
            image=image,
            format="jpeg",
            jpeg_quality=80,
            position=tuple(pose[:3]),
            wxyz=_xyzw_to_wxyz(pose[3:]),
        )
        if (
            side == "right"
            and self._tactile_scene_image is None
            and self._tactile_scene_placeholder is not None
            and self._tactile_scene_panel_height is not None
        ):
            self._tactile_scene_image = self.server.scene.add_image(
                "/policy_cameras/right/tactile_panel",
                self._tactile_scene_placeholder,
                render_width=_TACTILE_CAMERA_PANEL_WIDTH,
                render_height=self._tactile_scene_panel_height,
                format="jpeg",
                jpeg_quality=90,
                cast_shadow=False,
                receive_shadow=False,
                position=tactile_camera_panel_position(
                    self._tactile_scene_panel_height,
                    fov,
                ),
                wxyz=tactile_camera_panel_orientation(),
            )

    def update_collision_components(
        self,
        positions: torch.Tensor,
        radii: torch.Tensor,
        distances: torch.Tensor,
        engage_depth: float,
        overrides: dict[str, torch.Tensor],
    ) -> None:
        positions = positions.reshape(-1, 3).detach().cpu()
        radii = radii.reshape(-1).detach().cpu()
        distances = distances.reshape(-1).detach().cpu()
        colors = collision_sphere_colors(distances, engage_depth)
        opacities = collision_sphere_opacities(distances, engage_depth)
        if len(self._sphere_handles) != positions.shape[0]:
            for handle in self._sphere_handles:
                handle.remove()
            self._sphere_handles = [
                self.server.scene.add_icosphere(
                    f"/fabric_collisions/spheres/{index}",
                    radius=float(radii[index]),
                    color=tuple(int(value) for value in colors[index]),
                    opacity=float(opacities[index]),
                    cast_shadow=False,
                )
                for index in range(positions.shape[0])
            ]
        for index, handle in enumerate(self._sphere_handles):
            handle.position = tuple(float(value) for value in positions[index])
            handle.color = tuple(int(value) for value in colors[index])
            handle.opacity = float(opacities[index])
        cpu_overrides = {name: transforms.detach().cpu() for name, transforms in overrides.items()}
        for side, name in CAMERA_COLLISION_OBJECTS.items():
            if name not in cpu_overrides:
                continue
            physical_pose = tuple(float(value) for value in cpu_overrides[name].reshape(-1, 7)[0])
            self._policy_camera_poses[side] = policy_camera_pose_xyzw(
                physical_pose,
                rotate_180=self._camera_flip_side == side,
            )
        self._update_selected_world(cpu_overrides)

    def update_deployment_policy_frame(
        self,
        *,
        robot_q: torch.Tensor,
        policy_stereo: torch.Tensor,
        prediction: torch.Tensor | None,
        tactile: torch.Tensor | None,
    ) -> None:
        """Atomically render one deployment frame."""
        with self.server.atomic():
            self.update_robot(robot_q)
            self.update_policy_stereo(policy_stereo)
            self.update_prediction(prediction)
            if tactile is not None:
                self.update_tactile(tactile, None)

    def close(self) -> None:
        self.server.stop()


KukaAllegroViserScene = RobotViserScene
