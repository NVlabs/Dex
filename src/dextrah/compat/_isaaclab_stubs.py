"""Inert stand-ins for Isaac Lab cfg types on Kit-free deploy machines.

These exist so the env cfg modules can IMPORT and CONSTRUCT their config
trees without Isaac Lab installed (the robot-side deploy container), and so
a served run's recorded ``env.*`` overrides replay onto those trees exactly
as they replay natively: every stub below is a ``configclass`` dataclass
carrying the SAME fields as its Isaac Lab counterpart, with the native
defaults (a field a recorded token addresses must exist here, or the strict
replay refuses it; a field that genuinely does not exist is still refused).
The Isaac Lab objects they replace only populate sim-side cfg fields —
fields no robot-process member reads (scene/privileged nodes construct as
InertNode under a DeployBuild) — so value-holding shells are sufficient; the
one exception, ``renderer_cfg.renderer_type``, is a plain field the
construction-time renderer gate reads, and it is carried like every other.

Field lists mirror the native dataclasses in name and default — the Isaac
Lab at the deps.toml pin, which can be newer than a long-lived dev
container's — and are pinned by
tests/test_kit_free_deploy_surface.py (compared against the real classes
wherever Isaac Lab is installed). A default that is a native type or
function (a window class, a clone strategy) has no Kit-free counterpart and
is ``None`` here; an annotation naming only Isaac Lab types is ``object``; a
``class_type`` / ``func`` string is the native module path a default instance
carries (nothing here resolves it).

Anything beyond construction raises loudly: calling a stubbed function
(an ``mdp`` event term, ``string_to_callable``) or instantiating the
stubbed ``DirectRLEnv`` is real Isaac Lab work and means the caller is
not on the Kit-free path it thought it was.

Never import this module directly — go through
``dextrah.compat.isaaclab_cfg`` (``dextrah.compat.isaaclab_presets`` for the
preset holders), which prefer the real Isaac Lab.
"""

import copy
import os
import tempfile
from collections.abc import Callable
from dataclasses import MISSING
from typing import Any, ClassVar, Literal, NoReturn, Self

from dextrah.compat import configclass


class StubCfg:
    """Value shell for a ``sim_utils`` class minted on demand — the spawner,
    material and sensor cfgs node code constructs at Isaac build time, which
    no cfg tree holds and no recorded ``env.*`` token can address (the one a
    tree does hold, ``UsdFileCfg``, is mirrored below). That rule is pinned,
    not assumed: tests/test_kit_free_deploy_surface.py builds every task cfg
    that constructs without Isaac Lab and asserts no instance of this class
    is reachable from it. Stores kwargs as attributes; missing attributes
    raise AttributeError as usual."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._stub_args = args
        for key, value in kwargs.items():
            setattr(self, key, value)

    def replace(self, **kwargs: Any) -> Self:
        new = copy.copy(self)
        for key, value in kwargs.items():
            setattr(new, key, value)
        return new

    def copy(self) -> Self:
        return copy.copy(self)

    def __repr__(self) -> str:
        return f"<isaaclab-stub {type(self).__name__}>"


def stub_callable(name: str) -> Callable[..., NoReturn]:
    """A named callable that fails loudly when actually invoked."""

    def _raise(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError(
            f"isaaclab stub: {name} was called — this code path needs "
            f"real Isaac Lab (it is not Kit-free)"
        )

    _raise.__name__ = name.rsplit(".", 1)[-1]
    return _raise


class StubModule:
    """Attribute-access shim for module-style imports (``mdp``,
    ``sim_utils``). ``mirrored`` names resolve to the field-carrying stubs
    below; every other attribute resolves to a freshly-minted value so cfg
    construction (``sim_utils.SphereCfg(...)``) and function references
    (``EventTerm(func=mdp.reset_joints_by_offset)``) both work; the
    results only fail if executed by something other than Isaac Lab."""

    def __init__(self, name: str, *, attrs_are_cfgs: bool, mirrored: dict[str, type]) -> None:
        self._name = name
        self._attrs_are_cfgs = attrs_are_cfgs
        self._mirrored = mirrored

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__"):
            raise AttributeError(attr)
        if attr in self._mirrored:
            return self._mirrored[attr]
        if self._attrs_are_cfgs:
            return type(attr, (StubCfg,), {})
        return stub_callable(f"{self._name}.{attr}")


class DirectRLEnv:
    """Import-time base class only; running it requires Isaac Lab."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "isaaclab stub: DirectRLEnv cannot be instantiated without "
            "Isaac Lab — the sim process does not run on this machine"
        )


# ── renderers (isaaclab.renderers, isaaclab_isaacsim / isaaclab_ov / isaaclab_newton) ──


@configclass
class RendererCfg:
    """isaaclab.renderers.renderer_cfg.RendererCfg."""

    class_type: object | None = None
    renderer_type: str = "default"
    launcher_type: ClassVar[str | None] = None
    cloning_contexts: tuple = ()


@configclass
class IsaacRtxRendererGlobalSettingsCfg:
    """isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg.IsaacRtxRendererGlobalSettingsCfg."""

    enable_translucency: bool | None = None
    enable_reflections: bool | None = None
    enable_global_illumination: bool | None = None
    antialiasing_mode: object | None = None
    enable_dlssg: bool | None = None
    enable_dl_denoiser: bool | None = None
    dlss_mode: Literal[0, 1, 2, 3] | None = None
    enable_direct_lighting: bool | None = None
    samples_per_pixel: int | None = None
    enable_shadows: bool | None = None
    enable_ambient_occlusion: bool | None = None
    dome_light_upper_lower_strategy: Literal[0, 3, 4] | None = None
    max_bounces: int | None = None
    split_glass: bool | None = None
    split_clearcoat: bool | None = None
    split_rough_reflection: bool | None = None
    ambient_light_intensity: float | None = None
    ambient_occlusion_denoiser_mode: Literal[0, 1] | None = None
    subpixel_mode: int | None = None
    enable_cached_raytracing: bool | None = None
    max_samples_per_launch: int | None = None
    view_tile_limit: int | None = None
    show_all_partitions_by_default: bool | None = None
    carb_settings: object | None = None


@configclass
class IsaacRtxRendererCfg(RendererCfg):
    """isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg.IsaacRtxRendererCfg."""

    class_type: str = "isaaclab_isaacsim.renderers.isaac_rtx_renderer:IsaacRtxRenderer"
    renderer_type: str = "isaac_rtx"
    global_settings: IsaacRtxRendererGlobalSettingsCfg = IsaacRtxRendererGlobalSettingsCfg()
    enable_scene_partitioning: bool = True
    semantic_filter: str = "*:*"
    colorize_semantic_segmentation: bool = True
    colorize_instance_id_segmentation: bool = True
    colorize_instance_segmentation: bool = True
    semantic_segmentation_mapping: dict = {}
    depth_clipping_behavior: str = "none"


@configclass
class OVRTXRendererCfg(RendererCfg):
    """isaaclab_ov.renderers.ovrtx_renderer_cfg.OVRTXRendererCfg."""

    class_type: str = "isaaclab_ov.renderers.ovrtx_renderer:OVRTXRenderer"
    renderer_type: str = "ovrtx"
    launcher_type: ClassVar[str] = "isaaclab_ov.app:OvrtxLauncher"
    cloning_contexts: tuple[str | type, ...] = ("isaaclab_ov.cloner:OvrtxReplicateContext",)
    _minimal_only: bool = False
    async_rendering: bool = False
    temp_usd_dir: str | None = None
    log_level: str = "error"
    log_file_path: str = os.path.join(tempfile.gettempdir(), "ovrtx_renderer.log")
    log_to_terminal: bool = False
    enable_shadows: bool = False
    colorize_semantic_segmentation: bool = True
    colorize_instance_segmentation: bool = True
    colorize_instance_id_segmentation: bool = True
    semantic_segmentation_mapping: dict[str, tuple[int, int, int, int]] = {}
    motion_bvh: Literal["disable", "enable", "auto"] | None = None


@configclass
class NewtonWarpRendererCfg(RendererCfg):
    """isaaclab_newton.renderers.newton_warp_renderer_cfg.NewtonWarpRendererCfg."""

    class_type: str = "isaaclab_newton.renderers.newton_warp_renderer:NewtonWarpRenderer"
    renderer_type: str = "newton_warp"
    launcher_type: str | None = None
    cloning_contexts: tuple = ("isaaclab_newton.cloner:NewtonReplicateContext",)
    use_cuda_graph: bool = True
    enable_textures: bool = True
    enable_shadows: bool = False
    enable_ambient_lighting: bool = True
    enable_backface_culling: bool = False
    max_distance: float = 1000.0
    depth_clipping_behavior: str = "none"
    create_default_light: bool = True
    semantic_filter: str = "*:*"
    colorize_semantic_segmentation: bool = True
    colorize_instance_segmentation: bool = True
    semantic_segmentation_mapping: dict = {}
    render_order: str = "tiled"
    tile_rendering_width: int = 8
    tile_rendering_height: int = 8
    kernel_block_dim: int = 64


@configclass
class NewtonOptixRendererCfg(NewtonWarpRendererCfg):
    """isaaclab_newton.renderers.newton_warp_renderer_cfg.NewtonOptixRendererCfg."""

    renderer_type: str = "newton_optix"


# ── physics (isaaclab_isaacsim, isaaclab_newton) ──────────────────────────


@configclass
class PhysicsCfg:
    """isaaclab.physics.PhysicsCfg: the base the backends share."""

    class_type: object = MISSING
    mesh_variant_source_root: str | None = None
    deterministic: bool = False


@configclass
class PhysxCfg(PhysicsCfg):
    """isaaclab_isaacsim.physics.physx_manager_cfg.PhysxCfg."""

    class_type: str = "isaaclab_isaacsim.physics.physx_manager:PhysxManager"
    solver_type: int = 1
    solve_articulation_contact_last: bool = False
    min_position_iteration_count: int = 1
    max_position_iteration_count: int = 255
    min_velocity_iteration_count: int = 0
    max_velocity_iteration_count: int = 255
    enable_scene_query_support: bool = False
    enable_ccd: bool = False
    enable_stabilization: bool = False
    enable_external_forces_every_iteration: bool = True
    enable_enhanced_determinism: bool = False
    bounce_threshold_velocity: float = 0.5
    friction_offset_threshold: float = 0.04
    friction_correlation_distance: float = 0.025
    gpu_max_rigid_contact_count: int = 8388608
    gpu_max_rigid_patch_count: int = 163840
    gpu_found_lost_pairs_capacity: int = 2097152
    gpu_found_lost_aggregate_pairs_capacity: int = 33554432
    gpu_total_aggregate_pairs_capacity: int = 2097152
    gpu_collision_stack_size: int = 67108864
    gpu_heap_capacity: int = 67108864
    gpu_temp_buffer_capacity: int = 16777216
    gpu_max_num_partitions: int = 8
    gpu_max_soft_body_contacts: int = 1048576
    gpu_max_particle_contacts: int = 1048576


@configclass
class NewtonShapeCfg:
    """isaaclab_newton.physics.newton_manager_cfg.NewtonShapeCfg."""

    margin: float = 0.0
    gap: float = 0.01
    ke: float = 2500.0
    kd: float = 100.0
    mu: float = 1.0


@configclass
class NewtonSolverCfg:
    """isaaclab_newton.physics.NewtonSolverCfg: the base the Newton solvers share."""

    class_type: str = "isaaclab_newton.physics.newton_solver:NewtonSolver"
    solver_type: str = "None"


@configclass
class MJWarpSolverCfg(NewtonSolverCfg):
    """isaaclab_newton.physics.mjwarp_solver_cfg.MJWarpSolverCfg."""

    class_type: str = "isaaclab_newton.physics.mjwarp_solver:MJWarpSolver"
    solver_type: str = "mujoco_warp"
    njmax: int = 300
    nconmax: int | None = None
    iterations: int = 100
    ls_iterations: int = 50
    solver: str = "newton"
    integrator: str = "euler"
    use_mujoco_cpu: bool = False
    disable_contacts: bool = False
    disable_sensors: bool = False
    default_actuator_gear: float | None = None
    actuator_gears: dict[str, float] | None = None
    save_to_mjcf: str | None = None
    impratio: float = 1.0
    cone: str = "pyramidal"
    ccd_iterations: int = 35
    enable_multiccd: bool = False
    kinematic_root_mode: str = "mocap"
    use_mujoco_contacts: bool = True
    tolerance: float = 1e-06


@configclass
class NewtonCollisionPipelineCfg:
    """isaaclab_newton.physics.newton_collision_cfg.NewtonCollisionPipelineCfg."""

    broad_phase: str = "explicit"
    reduce_contacts: bool = True
    include_static_kinematic_pairs: bool = True
    rigid_contact_max: int | None = None
    max_triangle_pairs: int | None = None
    soft_contact_max: int | None = None
    soft_contact_gap: float = 0.01
    enable_rigid_soft_full_surface_contact: bool = False
    requires_grad: bool | None = None
    sdf_hydroelastic_config: object | None = None
    speculative_contact_gap_max: float | None = None
    sdf_all_shapes: object | None = None


@configclass
class NewtonCfg(PhysicsCfg):
    """isaaclab_newton.physics.newton_manager_cfg.NewtonCfg with its default solver."""

    class_type: str = "isaaclab_newton.physics.newton_manager:NewtonManager"
    launcher_type: str | None = None
    mesh_variant_source_root: str = "/World/IsaacLabPrototypes"
    num_substeps: int = 1
    collision_decimation: int = 0
    debug_mode: bool = False
    use_cuda_graph: bool = True
    deterministic_mode: str = "not_guaranteed"
    solver_cfg: NewtonSolverCfg = MJWarpSolverCfg()
    soft_contact_cfg: object | None = None
    collision_cfg: object | None = None
    default_shape_cfg: NewtonShapeCfg = NewtonShapeCfg()
    load_visual_shapes: bool | None = None
    sdf_mesh_reduction: float | None = None
    bvh_constructor_geometry: str = "cubql"
    bvh_constructor_scene: str = "sah"
    bvh_constructor_gaussian: str = "cubql"


# ── materials and schemas (isaaclab.sim.spawners, isaaclab_isaacsim.sim) ─────


@configclass
class RigidBodyMaterialBaseCfg:
    """isaaclab.sim.spawners.materials.physics_materials_cfg.RigidBodyMaterialBaseCfg."""

    func: str = "isaaclab.sim.spawners.materials.physics_materials:spawn_rigid_body_material"
    static_friction: float = 0.5
    dynamic_friction: float = 0.5
    restitution: float = 0.0
    density: float | None = None


@configclass
class RigidBodyMaterialCfg(RigidBodyMaterialBaseCfg):
    """isaaclab_isaacsim.sim.spawners.materials.physics_materials_cfg.PhysxRigidBodyMaterialCfg."""

    compliant_contact_stiffness: float | None = None
    compliant_contact_damping: float | None = None
    compliant_contact_acceleration_spring: bool | None = None
    friction_combine_mode: object | None = None
    restitution_combine_mode: object | None = None
    damping_combine_mode: object | None = None


@configclass
class ArticulationRootPropertiesCfg:
    """isaaclab_isaacsim.sim.schemas.schemas_cfg.PhysxArticulationRootPropertiesCfg."""

    articulation_enabled: bool | None = None
    fix_root_link: bool | None = None
    enabled_self_collisions: bool | None = None
    solver_position_iteration_count: int | None = None
    solver_velocity_iteration_count: int | None = None
    sleep_threshold: float | None = None
    stabilization_threshold: float | None = None


@configclass
class CollisionPropertiesCfg:
    """isaaclab_isaacsim.sim.schemas.schemas_cfg.PhysxCollisionPropertiesCfg."""

    collision_enabled: bool | None = None
    contact_offset: float | None = None
    rest_offset: float | None = None
    mesh_collision_property: object | None = None
    torsional_patch_radius: float | None = None
    min_torsional_patch_radius: float | None = None


@configclass
class JointDrivePropertiesCfg:
    """isaaclab_isaacsim.sim.schemas.schemas_cfg.PhysxJointDrivePropertiesCfg."""

    drive_type: object | None = None
    max_force: float | None = None
    max_effort: float | None = None
    stiffness: float | None = None
    damping: float | None = None
    ensure_drives_exist: bool = False
    max_joint_velocity: float | None = None
    max_velocity: float | None = None


@configclass
class RigidBodyPropertiesCfg:
    """isaaclab_isaacsim.sim.schemas.schemas_cfg.PhysxRigidBodyPropertiesCfg."""

    rigid_body_enabled: bool | None = None
    kinematic_enabled: bool | None = None
    disable_gravity: bool | None = None
    linear_damping: float | None = None
    angular_damping: float | None = None
    max_linear_velocity: float | None = None
    max_angular_velocity: float | None = None
    max_depenetration_velocity: float | None = None
    max_contact_impulse: float | None = None
    enable_gyroscopic_forces: bool | None = None
    retain_accelerations: bool | None = None
    solver_position_iteration_count: int | None = None
    solver_velocity_iteration_count: int | None = None
    sleep_threshold: float | None = None
    stabilization_threshold: float | None = None


# ── spawners (isaaclab.sim.spawners): the one a cfg tree holds ────────────


@configclass
class UsdFileCfg:
    """isaaclab.sim.spawners.from_files.from_files_cfg.UsdFileCfg (natively FileCfg over the
    rigid- and deformable-object spawner bases; flat here). The robot's ``spawn`` in every
    program task, so a recorded ``env.robot_cfg.spawn.*`` token addresses it."""

    func: str = "isaaclab.sim.spawners.from_files.from_files:spawn_from_usd"
    visible: bool = True
    semantic_tags: list[tuple[str, str]] | None = None
    copy_from_source: bool = True
    spawn_path: str | None = None
    mass_props: object | None = None
    deformable_props: object | None = None
    volume_deformable_props: object | None = None
    surface_deformable_props: object | None = None
    mass_props_create_if_missing: bool = False
    rigid_props: RigidBodyPropertiesCfg | None = None
    collision_props: CollisionPropertiesCfg | None = None
    mesh_collision_props: object | None = None
    activate_contact_sensors: bool = False
    scale: tuple[float, float, float] | None = None
    articulation_props: ArticulationRootPropertiesCfg | None = None
    articulation_props_create_if_missing: bool = False
    fix_root_link: bool | None = None
    fixed_tendons_props: object | None = None
    spatial_tendons_props: object | None = None
    joint_drive_props: JointDrivePropertiesCfg | None = None
    joint_drive_props_create_if_missing: bool = False
    ensure_drives_exist: bool = False
    visual_material_path: str = "material"
    visual_material: object | None = None
    visual_material_bindings: dict[str, str] = {}
    physics_material_path: str = "material"
    physics_material: RigidBodyMaterialCfg | None = None
    usd_path: str = MISSING
    variants: object | dict[str, str] | None = None
    make_uninstanceable: bool = False
    move_rigid_body_to_root: bool = False


# ── simulation, scene and env (isaaclab.sim, isaaclab.scene, isaaclab.envs) ─


@configclass
class ViewerCfg:
    """isaaclab.envs.common.ViewerCfg."""

    eye: tuple = (7.5, 7.5, 7.5)
    lookat: tuple = (0.0, 0.0, 0.0)
    cam_prim_path: str = "/OmniverseKit_Persp"
    resolution: tuple = (1280, 720)
    origin_type: str = "world"
    env_index: int = 0
    asset_name: str | None = None
    body_name: str | None = None


@configclass
class WindowCfg:
    """isaaclab.visualizers.visualizer_cfg.WindowCfg."""

    size: tuple[int, int] = (1920, 1080)
    fps: float = 30.0


@configclass
class VisualizerCfg:
    """isaaclab.visualizers.visualizer_cfg.VisualizerCfg."""

    backend: object = []
    view: object | None = None
    window: WindowCfg = WindowCfg()
    headless: bool = False
    cameras: list[object] | None = None
    eye: tuple[float, float, float] = (4.0, -4.0, 3.0)
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    focal_length: float = 12.0
    background_color: tuple[float, float, float] | None = None
    streaming_view: bool = False
    streaming_sensor_prim_path: str | None = None
    streaming_envs: int | list[int] = 32
    streaming_gt_types: tuple[str, ...] = ("rgb",)
    streaming_depth_min: float = 0.1
    streaming_depth_max: float = 10.0
    max_visible_envs: int | None = None
    visible_env_indices: list[int] | None = None
    randomly_sample_visible_envs: bool = True
    enable_markers: bool = True
    enable_live_plots: bool = True
    live_plots_update_interval: int = 5


@configclass
class SimulationCfg:
    """isaaclab.sim.simulation_cfg.SimulationCfg."""

    device: str = "cuda:0"
    dt: float = 1 / 60
    gravity: tuple = (0.0, 0.0, -9.81)
    physics_prim_path: str = "/physicsScene"
    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    use_fabric: bool = True
    render_interval: int = 1
    # Added by dex-scale's patches/isaaclab-stage-reuse.patch, which dex-scale applies after dex's patches.
    enable_stage_reuse: bool = False
    enable_scene_query_support: bool = False
    use_newton_actuators: bool = True
    physics: PhysicsCfg | None = None
    create_stage_in_memory: bool = False
    logging_level: str = "WARNING"
    save_logs_to_file: bool = True
    log_dir: str | None = None
    visualizer_cfgs: list[VisualizerCfg] | VisualizerCfg = VisualizerCfg()
    default_visualizer_cfg: object | None = None


@configclass
class CloneCfg:
    """isaaclab.cloner.cloner_cfg.CloneCfg (the native default strategy is a function)."""

    clone_strategy: Callable[..., object] | None = None
    clone_combinations: list = []
    clone_template: str = "/World/envs/env_{}"
    replicate_physics: bool | None = None


@configclass
class InteractiveSceneCfg:
    """isaaclab.scene.interactive_scene_cfg.InteractiveSceneCfg."""

    class_type: str = "isaaclab.scene.interactive_scene:InteractiveScene"
    num_envs: int = MISSING
    env_spacing: float = MISSING
    lazy_sensor_update: bool = True
    replicate_physics: bool | None = None
    filter_collisions: bool = True
    clone_cfg: CloneCfg = CloneCfg()
    export_usd_path: str | None = None
    export_usd_localize_assets: bool = False


@configclass
class DirectRLEnvCfg:
    """isaaclab.envs.direct_rl_env_cfg.DirectRLEnvCfg."""

    sim: SimulationCfg = SimulationCfg()
    ui_window_class_type: str = "isaaclab.envs.ui.base_env_window:BaseEnvWindow"
    seed: int | None = None
    decimation: int = MISSING
    is_finite_horizon: bool = False
    compute_final_obs: bool = False
    episode_length_s: float = MISSING
    scene: InteractiveSceneCfg = MISSING
    events: object | None = None
    observation_space: object = MISSING
    num_observations: int | None = None
    state_space: object | None = None
    num_states: int | None = None
    observation_noise_model: object | None = None
    action_space: object = MISSING
    num_actions: int | None = None
    action_noise_model: object | None = None
    rerender_on_reset: bool = False
    num_rerenders_on_reset: int = 0
    wait_for_textures: bool = True
    xr: object | None = None
    log_dir: str | None = None
    video_recorders: list = []
    viewer: ViewerCfg = ViewerCfg()


# ── assets, actuators, managers (isaaclab.assets, .actuators, .managers) ────


@configclass
class ArticulationCfg:
    """isaaclab.assets.articulation.articulation_cfg.ArticulationCfg."""

    @configclass
    class InitialStateCfg:
        """isaaclab.assets.articulation.articulation_cfg.InitialStateCfg."""

        pos: tuple = (0.0, 0.0, 0.0)
        rot: tuple = (0.0, 0.0, 0.0, 1.0)
        lin_vel: tuple = (0.0, 0.0, 0.0)
        ang_vel: tuple = (0.0, 0.0, 0.0)
        joint_pos: dict = {".*": 0.0}
        joint_vel: dict = {".*": 0.0}

    class_type: str = "isaaclab.assets.articulation.articulation:Articulation"
    cloning_contexts: tuple[str | type, ...] | None = None
    prim_path: str = MISSING
    spawn: object | None = None
    init_state: InitialStateCfg = InitialStateCfg()
    enable_joint_wrench: bool = False
    collision_group: int = 0
    debug_vis: bool = False
    disable_shape_checks: bool | None = None
    articulation_root_prim_path: str | None = None
    soft_joint_pos_limit_factor: float = 1.0
    joint_ordering: list[str] | None = None
    body_ordering: list[str] | None = None
    actuators: dict = MISSING
    actuator_value_resolution_debug_print: bool = False


@configclass
class ImplicitActuatorCfg:
    """isaaclab.actuators.actuator_pd_cfg.ImplicitActuatorCfg."""

    class_type: str = "isaaclab.actuators.actuator_pd:ImplicitActuator"
    joint_names_expr: list[str] = MISSING
    actuator_effort_limit: dict[str, float] | float | None = None
    actuator_velocity_limit: dict[str, float] | float | None = None
    joint_effort_limit: dict[str, float] | float | None = None
    joint_velocity_limit: dict[str, float] | float | None = None
    stiffness: dict[str, float] | float | None = MISSING
    damping: dict[str, float] | float | None = MISSING
    armature: dict[str, float] | float | None = None
    friction: dict[str, float] | float | None = None
    dynamic_friction: dict[str, float] | float | None = None
    viscous_friction: dict[str, float] | float | None = None


@configclass
class EventTermCfg:
    """isaaclab.managers.manager_term_cfg.EventTermCfg.

    ``func`` also admits a ``"module:attr"`` import path: the native annotation is narrower
    than what the EventManager accepts (it resolves a str ``func`` with
    ``string_to_callable``), and the program env sets material terms to one so the robot
    side never imports Isaac Lab."""

    func: Callable[..., None] | str = MISSING
    params: dict = {}
    mode: str = MISSING
    interval_range_s: tuple[float, float] | None = None
    is_global_time: bool = False
    resample_interval_on_reset: bool = True
    min_step_count_between_reset: int = 0


@configclass
class SceneEntityCfg:
    """isaaclab.managers.scene_entity_cfg.SceneEntityCfg."""

    name: str = MISSING
    joint_names: str | list[str] | None = None
    joint_ids: slice = slice(None, None, None)
    fixed_tendon_names: str | list[str] | None = None
    fixed_tendon_ids: slice = slice(None, None, None)
    body_names: str | list[str] | None = None
    body_ids: slice = slice(None, None, None)
    object_collection_names: str | list[str] | None = None
    object_collection_ids: slice = slice(None, None, None)
    preserve_order: bool = False


# ── preset holders (isaaclab_tasks.utils) ──────────────────────────────


@configclass
class PresetCfg:
    """isaaclab_tasks.utils.hydra.PresetCfg: the holder base the Kit-free resolver finds by
    isinstance; its alternatives are the subclasses' fields."""


@configclass
class _AutoRtxRendererCfg(RendererCfg):
    """isaaclab_tasks.utils.presets._AutoRtxRendererCfg."""

    renderer_type: str = "auto_rtx"
    global_settings: IsaacRtxRendererGlobalSettingsCfg = IsaacRtxRendererGlobalSettingsCfg()


@configclass
class MultiBackendRendererCfg(PresetCfg):
    """isaaclab_tasks.utils.presets.MultiBackendRendererCfg."""

    rtx: _AutoRtxRendererCfg = _AutoRtxRendererCfg()
    ovrtx: OVRTXRendererCfg = OVRTXRendererCfg()
    isaacsim_rtx: IsaacRtxRendererCfg = IsaacRtxRendererCfg()
    newton_warp: NewtonWarpRendererCfg = NewtonWarpRendererCfg()
    newton_optix: NewtonOptixRendererCfg = NewtonOptixRendererCfg()
    default: NewtonWarpRendererCfg = NewtonWarpRendererCfg()
