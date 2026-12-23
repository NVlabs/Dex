"""Rizon4s + Sharpa asset configuration for Isaac Lab.

Uses the rizon4s_sharpa_no_spheres USD from fabrics-sim.
PD gains are copied from robot-control's driver configs so sim actuation
matches the real robot; armature and friction come from MuJoCo Menagerie
(sharpa_wave, flexiv_rizon4).
"""

from dextrah.assets.tree_paths import tree_reference

# Deploy-safe Isaac Lab surface: real when installed, inert cfg stubs on
# Kit-free robot machines (see src/dextrah/compat/isaaclab_cfg.py).
from dextrah.compat.isaaclab_cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    ImplicitActuatorCfg,
    JointDrivePropertiesCfg,
    RigidBodyPropertiesCfg,
    sim_utils,
)
from dextrah.robots.rizon_sharpa import constants as C
from dextrah.robots.rizon_sharpa.profile import RIZON_SHARPA_PROFILE_CFG

_FABRICS_SIM_USD = tree_reference(
    RIZON_SHARPA_PROFILE_CFG.asset_tree,
    "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres/rizon4s_sharpa_no_spheres_generated.usd",
)
# The same robot with its visual meshes instanced: the envs share one copy of them where the
# file above gives every env its own (about 0.72M points). Bodies, masses, joints and drives
# are that file's.
RIZON4S_SHARPA_INSTANCEABLE_USD = tree_reference(
    RIZON_SHARPA_PROFILE_CFG.asset_tree,
    "urdf/rizon4s_sharpa/rizon4s_sharpa_no_spheres/"
    "rizon4s_sharpa_no_spheres_visual_instanceable_compact_generated.usd",
)

# Per-joint reflected rotor inertia (kg*m^2) from MuJoCo Menagerie.
# Arm: flexiv_rizon4.xml (joints 1/2=3.17, 3/4=1.38, 5/6/7=0.13).
# Hand: sharpa_wave/right_hand.xml default classes.
RIZON4S_SHARPA_ARMATURE = {
    "joint(1|2)": 3.17,
    "joint(3|4)": 1.38,
    "joint(5|6|7)": 0.13,
    "right_thumb_CMC_(FE|AA)": 0.0032,
    "right_pinky_CMC": 0.00012,
    "right_(thumb|index|middle|ring|pinky)_MCP_(FE|AA)": 0.00265,
    "right_thumb_IP": 0.0006,
    "right_(index|middle|ring|pinky)_PIP": 0.0006,
    "right_(index|middle|ring|pinky)_DIP": 0.00042,
}

# Joint dry friction (frictionloss) from MuJoCo Menagerie sharpa_wave right_hand.xml.
# Arm: flexiv_rizon4.xml has no frictionloss; kept at 1.0.
RIZON4S_SHARPA_FRICTION = {
    "joint(1|2|3|4|5|6|7)": 1.0,
    "right_thumb_CMC_(FE|AA)": 0.132,
    "right_pinky_CMC": 0.012,
    "right_(thumb|index|middle|ring|pinky)_MCP_(FE|AA)": 0.07456,
    "right_thumb_IP": 0.01276,
    "right_(index|middle|ring|pinky)_PIP": 0.01276,
    "right_(index|middle|ring|pinky)_DIP": 0.00378738,
}

# Hand PD gains copied from robot-control config/sharpa/sharpa_pd_params.yaml
# (MIT-mode impedance gains; the firmware closes the same per-joint PD law
# tau = kp*(q_des - q) + kd*(qd_des - qd) that the implicit actuator applies).
RIZON4S_SHARPA_HAND_STIFFNESS = {
    "right_thumb_CMC_(FE|AA)": 20.0,
    "right_thumb_MCP_FE": 8.0,
    "right_thumb_MCP_AA": 25.0,
    "right_thumb_IP": 4.0,
    "right_(index|middle|ring|pinky)_MCP_FE": 5.0,
    "right_(index|middle|ring|pinky)_MCP_AA": 20.0,
    "right_(index|middle|ring|pinky)_PIP": 4.0,
    "right_(index|middle|ring|pinky)_DIP": 1.0,
    "right_pinky_CMC": 2.0,
}
RIZON4S_SHARPA_HAND_DAMPING = {
    "right_thumb_CMC_(FE|AA)": 0.5,
    "right_thumb_MCP_FE": 0.2,
    "right_thumb_MCP_AA": 0.25,
    "right_thumb_IP": 0.1,
    "right_(index|middle|ring|pinky)_MCP_FE": 0.2,
    "right_(index|middle|ring|pinky)_MCP_AA": 0.25,
    "right_(index|middle|ring|pinky)_PIP": 0.1,
    "right_(index|middle|ring|pinky)_DIP": 0.01,
    "right_pinky_CMC": 0.01,
}

# Per-joint velocity limits from the URDF (rizon4s_sharpa_no_spheres.urdf).
# Required for Newton: IsaacLab reads joint_velocity_limit first; no fallback.
RIZON4S_SHARPA_VELOCITY_LIMITS = {
    "joint(1|2)": 2.0944,
    "joint(3|4)": 2.4435,
    "joint(5|6|7)": 4.8869,
    "right_thumb_CMC_(FE|AA)": 11.84076833,
    "right_thumb_MCP_(FE|AA)": 16.07692878,
    "right_thumb_IP": 11.61831603,
    "right_index_MCP_(FE|AA)": 16.07692878,
    "right_index_PIP": 11.61831603,
    "right_index_DIP": 14.66594768,
    "right_middle_MCP_(FE|AA)": 16.07692878,
    "right_middle_PIP": 11.61831603,
    "right_middle_DIP": 14.66594768,
    "right_ring_MCP_(FE|AA)": 16.07692878,
    "right_ring_PIP": 11.61831603,
    "right_ring_DIP": 14.66594768,
    "right_pinky_CMC": 35.07416159,
    "right_pinky_MCP_(FE|AA)": 16.07692878,
    "right_pinky_PIP": 11.61831603,
    "right_pinky_DIP": 14.66594768,
}


RIZON4S_SHARPA_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_FABRICS_SIM_USD,
        activate_contact_sensors=False,
        rigid_props=RigidBodyPropertiesCfg(
            disable_gravity=True,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1000.0,
        ),
        articulation_props=ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.0005,
        ),
        joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
        # Spawn where episodes reset to. Derived rather than restated: a
        # second copy of this pose drifts silently when the home moves.
        joint_pos=dict(zip(C.JOINT_NAMES, C.HOME_POSITION)),
    ),
    actuators={
        "rizon4s_sharpa_actuators": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint(1|2|3|4|5|6|7)",
                "right_thumb_CMC_FE",
                "right_thumb_CMC_AA",
                "right_thumb_MCP_FE",
                "right_thumb_MCP_AA",
                "right_thumb_IP",
                "right_index_MCP_FE",
                "right_index_MCP_AA",
                "right_index_PIP",
                "right_index_DIP",
                "right_middle_MCP_FE",
                "right_middle_MCP_AA",
                "right_middle_PIP",
                "right_middle_DIP",
                "right_ring_MCP_FE",
                "right_ring_MCP_AA",
                "right_ring_PIP",
                "right_ring_DIP",
                "right_pinky_CMC",
                "right_pinky_MCP_FE",
                "right_pinky_MCP_AA",
                "right_pinky_PIP",
                "right_pinky_DIP",
            ],
            joint_effort_limit={
                "joint(1|2)": 123.0,
                "joint(3|4)": 64.0,
                "joint(5|6|7)": 39.0,
                "right_thumb_CMC_(FE|AA)": 3.3,
                "right_thumb_MCP_(FE|AA)": 1.864,
                "right_thumb_IP": 0.638,
                "right_index_MCP_(FE|AA)": 1.864,
                "right_index_PIP": 0.638,
                "right_index_DIP": 0.189369,
                "right_middle_MCP_(FE|AA)": 1.864,
                "right_middle_PIP": 0.638,
                "right_middle_DIP": 0.189369,
                "right_ring_MCP_(FE|AA)": 1.864,
                "right_ring_PIP": 0.638,
                "right_ring_DIP": 0.189369,
                "right_pinky_CMC": 0.5285,
                "right_pinky_MCP_(FE|AA)": 1.864,
                "right_pinky_PIP": 0.638,
                "right_pinky_DIP": 0.189369,
            },
            actuator_velocity_limit=RIZON4S_SHARPA_VELOCITY_LIMITS,
            joint_velocity_limit=RIZON4S_SHARPA_VELOCITY_LIMITS,
            # Arm PD gains from robot-control config/flexiv/flexiv_pd_params.yaml.
            stiffness={
                "joint(1|2|3|4)": 300.0,
                "joint5": 100.0,
                "joint6": 50.0,
                "joint7": 25.0,
                **RIZON4S_SHARPA_HAND_STIFFNESS,
            },
            damping={
                "joint(1|2|3|4)": 45.0,
                "joint5": 20.0,
                "joint6": 15.0,
                "joint7": 15.0,
                **RIZON4S_SHARPA_HAND_DAMPING,
            },
            armature=RIZON4S_SHARPA_ARMATURE,
            friction=RIZON4S_SHARPA_FRICTION,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of Rizon4s-Sharpa robot."""
