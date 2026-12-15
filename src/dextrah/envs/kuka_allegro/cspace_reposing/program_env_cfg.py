"""Kuka-Allegro reposing teacher cfgs.

The variants select immutable specs for spawn, goal, error and action facts.
Curriculum tables live in curricula.py; each cfg names its observation layout.
"""

from __future__ import annotations

from typing import Any

from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    InteractiveSceneCfg,
    RigidBodyMaterialCfg,
    SimulationCfg,
    configclass,
)
from dextrah.envs.kuka_allegro.common import KA_PHYSICS_DR
from dextrah.envs.kuka_allegro.cspace_reposing.curricula import (
    KA_REPOSING_ADR,
    KA_REPOSING_GRAVITY_ADR,
    KA_REPOSING_PHYSICS_ADR,
)
from dextrah.envs.kuka_allegro.cspace_reposing.obs_layouts import KA_REPOSING_TEACHER
from dextrah.envs.kuka_allegro.cspace_reposing.spec import (
    KA_REPOSING_CONTACT_GATED,
    KA_REPOSING_CONTACT_GATED_GRAVITY_ANNEAL,
    KA_REPOSING_GRAVITY_ANNEAL,
    KUKA_ALLEGRO_REPOSING,
)
from dextrah.envs.physics_cfg import DextrahPhysicsCfg
from dextrah.envs.program_env_cfg import (
    GoalCfg,
    PhysicsDRCfg,
    ProgramEnvCfg,
    TableCfg,
    WrenchCfg,
    physics_dr_initial_ranges,
    program_physics_backend,
)
from dextrah.envs.renderer_cfg import DextrahRendererCfg
from dextrah.program.obs_layout import RoleObs
from dextrah.program.specs.reposing import (
    REPOSING_STATIC,
    ReposingSpec,
    at_full_arm_speed,
)
from dextrah.robots.kuka_allegro.cell import KUKA_ALLEGRO_CELL


@configclass
class DextrahKukaAllegroCspaceReposingProgramEnvCfg(ProgramEnvCfg):
    """Primitive-object reposing with relative joint actions."""

    # Physics timestep in seconds; policy timing also depends on decimation.
    sim_dt = 1 / 120.0
    # Physics steps per policy action; together with sim_dt sets the control period.
    decimation = 2
    # Episode horizon in seconds, converted to control steps by the env.
    episode_length_s = 10.0
    # Minimum env steps between reset-time physics randomizations.
    physics_reset_dwell = 0
    # Simulator timing, contact material and selectable physics backend.
    sim: SimulationCfg = SimulationCfg(
        dt=sim_dt,
        render_interval=4,
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
        physics=DextrahPhysicsCfg(),
    )
    # Batched env count, spacing and physics-cloning policy.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    # Renderer preset selected before camera construction.
    renderer_cfg: DextrahRendererCfg = DextrahRendererCfg()

    # ── Cameras: a teacher renders none ──
    cameras = {}

    # Robot kinematics and action mode consumed by the program builder.
    profile_cfg = KUKA_ALLEGRO_CELL.profile_cfg.replace(action_mode="cspace")
    # Robot articulation with contact sensing enabled for the task contact nodes.
    robot_cfg: ArticulationCfg = KUKA_ALLEGRO_CELL.robot_cfg.replace(
        prim_path="/World/envs/env_.*/Robot",
        spawn=KUKA_ALLEGRO_CELL.robot_cfg.spawn.replace(activate_contact_sensors=True),
    )

    # Geometry, start pose, object and action facts reach the sources through the spec;
    # the spawn mode is an explicit run knob beside the table jitter.

    # Fixed table; a pretraining recipe can enable pose jitter.
    table: TableCfg = TableCfg(max_trans=0.0, max_z_rotation=0.0)
    # Separate object prims allow independent per-env randomization.
    spawn_objects_per_env: bool = True
    # Success tolerance in metres on the spec's goal error (mean keypoint distance).
    goal: GoalCfg = GoalCfg(tolerance=0.1)
    # Whether a completed goal ends the episode before its horizon.
    truncate_episodes_on_success = False
    # Wrench proximity gate in metres and trigger interval in control steps.
    wrench: WrenchCfg = WrenchCfg(dist_threshold=0.3, trigger_every=60)
    # Number of increments from the initial to terminal ADR windows.
    num_adr_increments = 50
    # Success-rate threshold for advancing the ADR curriculum.
    success_for_adr = 0.4
    # Minimum control steps between ADR changes, independent of episode timing.
    min_steps_for_dr_change = 1000
    # The physics_dr terms' own ranges at ADR level 0.
    physics_adr_initial_ranges = physics_dr_initial_ranges(KA_PHYSICS_DR)
    # Terminal randomization windows for the scene physics event terms.
    physics_adr_ranges = KA_REPOSING_PHYSICS_ADR
    # Scalar parameter start/end pairs interpolated by the ADR nodes.
    adr_custom_cfg_dict = KA_REPOSING_ADR
    # Non-curriculum reward parameters read by the task program.
    static_params_dict = REPOSING_STATIC

    def physics_dr(self) -> dict[str, PhysicsDRCfg]:
        # Reset-mode events start at the ranges declared by the shared physics terms.
        return KA_PHYSICS_DR

    def spawns_objects_per_env(self) -> bool:
        self.reposing_spec().spawn.validate_spawn_mode(
            self.spawn_objects_per_env, program_physics_backend(self)
        )
        return self.spawn_objects_per_env

    def reposing_spec(self) -> ReposingSpec:
        """The registered variant's immutable task facts."""
        return KUKA_ALLEGRO_REPOSING

    PROGRAM: str = "cspace_reposing"

    def obs_layouts(self) -> RoleObs:
        return KA_REPOSING_TEACHER

    def program_inputs(self) -> dict[str, Any]:
        return {
            "spec": self.reposing_spec(),
            "obs": self.obs_layouts(),
        }


@configclass
class DextrahKukaAllegroCspaceReposingGravityAnnealProgramEnvCfg(
    DextrahKukaAllegroCspaceReposingProgramEnvCfg
):
    """Reposing with gravity ramped from zero to Earth gravity and a four-second horizon."""

    # Episode horizon in seconds, converted to control steps by the env.
    episode_length_s = 4.0
    # Scalar parameter start/end pairs interpolated by the ADR nodes.
    adr_custom_cfg_dict = KA_REPOSING_GRAVITY_ADR

    def reposing_spec(self) -> ReposingSpec:
        return KA_REPOSING_GRAVITY_ANNEAL


@configclass
class DextrahKukaAllegroCspaceReposingContactGatedProgramEnvCfg(
    DextrahKukaAllegroCspaceReposingProgramEnvCfg
):
    """Reposing with contact-gated goal reward, zero curl and lift weights."""

    # Scalar parameter start/end pairs interpolated by the ADR nodes.
    adr_custom_cfg_dict = KA_REPOSING_ADR

    def reposing_spec(self) -> ReposingSpec:
        return KA_REPOSING_CONTACT_GATED


@configclass
class DextrahKukaAllegroCspaceReposingContactGatedGravityAnnealProgramEnvCfg(
    DextrahKukaAllegroCspaceReposingContactGatedProgramEnvCfg
):
    """Contact-gated reposing with gravity annealing, full arm speed and a four-second horizon."""

    # Episode horizon in seconds, converted to control steps by the env.
    episode_length_s = 4.0
    # Scalar parameter start/end pairs interpolated by the ADR nodes.
    adr_custom_cfg_dict = at_full_arm_speed(KA_REPOSING_GRAVITY_ADR)

    def reposing_spec(self) -> ReposingSpec:
        return KA_REPOSING_CONTACT_GATED_GRAVITY_ANNEAL
