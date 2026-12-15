"""Droid FR3 (Franka FR3 arm, Robotiq 2F-85 gripper) articulation configuration for Isaac Sim.

The robot spawns the spawn USD of fabrics-sim's ``droid`` asset tree
(USD/droid_sim/droid_fr3_spawn.usd): the stock Droid geometry and drives with the FR3 plant over it. That plant is
the FR3 joint limits and link inertials, PhysX mimic constraints on the five Robotiq mimic joints,
and the articulation root on the world fixed joint. Its drives carry the FR3's rated 87 / 12 N m
arm torques. The actuators below add the franka_ros PD gains and the FR3 armature and friction.

13 simulated joints: the seven arm joints, the Robotiq master joint and its five mimics.
"""

from __future__ import annotations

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
from dextrah.robots.droid import constants as C
from dextrah.robots.droid.profile import DROID_FR3_PROFILE_CFG

_SPAWN_USD = tree_reference(DROID_FR3_PROFILE_CFG.asset_tree, "USD/droid_sim/droid_fr3_spawn.usd")

_ROBOTIQ_MASTER_JOINT = "robotiq_finger_joint"
# Reflected rotor inertia on the six Robotiq joints: it damps the light finger links in contact
# with fixtures (the Allegro fingers carry 1e-4).
_ROBOTIQ_ARMATURE = 1e-3

# MuJoCo menagerie franka_fr3 reflected rotor inertia (armature). From
# https://github.com/google-deepmind/mujoco_menagerie/blob/main/franka_fr3/fr3.xml
_FR3_ARMATURE = {"panda_joint[1-4]": 0.195, "panda_joint[5-7]": 0.074}


DROID_FR3_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=_SPAWN_USD,
        activate_contact_sensors=False,
        rigid_props=RigidBodyPropertiesCfg(
            # Gravity off on the arm: the geometric fabric is gravity-free and expects the
            # low-level controller to compensate, so with gravity on the arm sagged about 0.8 rad
            # off the commanded home. The object still falls under gravity.
            disable_gravity=True,
            max_depenetration_velocity=5.0,
            # Far above the arm's reach (joint limits give the tip about 3 m/s and 20 rad/s).
            # They bound how far a link a fixture contact destabilizes can move per step, so a
            # finger excursion stays within a few radians instead of leaving the scene.
            max_linear_velocity=10.0,
            max_angular_velocity=2000.0,
        ),
        articulation_props=ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            # The placement families raise this to 32: against their kinematic fixtures the
            # Robotiq master joint leaves its range more often at 12. Lift and clutter keep 12.
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=1,
        ),
        joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos=dict(zip(C.JOINT_NAMES, C.HOME_JOINT_POSITIONS, strict=True)),
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity
    ),
    actuators={
        # franka_ros PD gains, with the menagerie franka_fr3 armature and friction on the arm.
        # Isaac Lab snapshots friction at env init, so the baseline the domain randomization
        # scales lives here.
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"],
            stiffness={f"panda_joint{i}": C.FRANKA_ROS_ARM_STIFFNESS[i - 1] for i in range(1, 5)},
            damping={f"panda_joint{i}": C.FRANKA_ROS_ARM_DAMPING[i - 1] for i in range(1, 5)},
            armature=_FR3_ARMATURE["panda_joint[1-4]"],
            friction={f"panda_joint{i}": C.DOF_FRICTION[i - 1] for i in range(1, 5)},
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"],
            stiffness={f"panda_joint{i}": C.FRANKA_ROS_ARM_STIFFNESS[i - 1] for i in range(5, 8)},
            damping={f"panda_joint{i}": C.FRANKA_ROS_ARM_DAMPING[i - 1] for i in range(5, 8)},
            armature=_FR3_ARMATURE["panda_joint[5-7]"],
            friction={f"panda_joint{i}": C.DOF_FRICTION[i - 1] for i in range(5, 8)},
        ),
        "robotiq": ImplicitActuatorCfg(
            joint_names_expr=[_ROBOTIQ_MASTER_JOINT],
            joint_effort_limit=5.0,
            joint_velocity_limit=2.0,
            stiffness=200.0,
            damping=10.0,
            armature=_ROBOTIQ_ARMATURE,
            friction=C.ROBOTIQ_DOF_FRICTION,
        ),
        # The mimics follow the master through the PhysX mimic constraints. A drive on them
        # would pull them back to zero and hold the gripper open.
        "robotiq_mimics": ImplicitActuatorCfg(
            joint_names_expr=list(C.MIMIC_JOINT_NAMES),
            stiffness=0.0,
            damping=0.0,
            armature=_ROBOTIQ_ARMATURE,
            friction=C.ROBOTIQ_DOF_FRICTION,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of the Droid FR3 robot. The task sets ``prim_path``."""
