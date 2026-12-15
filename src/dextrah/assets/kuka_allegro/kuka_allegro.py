"""Defines the Kuka-Allegro robot configuration for simulation with Isaac Sim.

Single-arm robot: KUKA LBR iiwa 7 (7 DOF) + Allegro hand (16 DOF).
23 total actuated joints.
"""

from dextrah.assets.tree_paths import KUKA_ALLEGRO_USD_TREE, tree_reference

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

##
# Configuration
##

# Portable references into the kuka_allegro_usd tree: the env cfg records them, and the
# articulation node resolves its copy through the run's binding at scene setup.
kuka_allegro_usd_path = tree_reference(KUKA_ALLEGRO_USD_TREE, "kuka_allegro_colored.usd")
# Same robot with convex-decomposition fingertip collisions (vs convex hulls in
# the default USD). Higher contact fidelity for insertion tasks, at a sim FPS
# cost — opt in per env via spawn.replace(usd_path=...).
kuka_allegro_biotac_usd_path = tree_reference(
    KUKA_ALLEGRO_USD_TREE, "kuka_allegro_convexdecomp_fingertip_biotac.usd"
)


KUKA_ALLEGRO_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=kuka_allegro_usd_path,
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
        rot=(0.0, 0.0, 0.0, 1.0),  # XYZW identity (IsaacLab 3.0)
        joint_pos={
            "iiwa7_joint_(1|2|3|4|5|6|7)": 0.0,
            "index_joint_(0|1|2|3)": 0.0,
            "middle_joint_(0|1|2|3)": 0.0,
            "ring_joint_(0|1|2|3)": 0.0,
            "thumb_joint_0": 0.5,
            "thumb_joint_(1|2|3)": 0.0,
        },
    ),
    actuators={
        "kuka_allegro_actuators": ImplicitActuatorCfg(
            joint_names_expr=[
                "iiwa7_joint_(1|2|3|4|5|6|7)",
                "index_joint_(0|1|2|3)",
                "middle_joint_(0|1|2|3)",
                "ring_joint_(0|1|2|3)",
                "thumb_joint_(0|1|2|3)",
            ],
            joint_effort_limit={
                "iiwa7_joint_(1|2|3|4|5|6|7)": 300.0,
                "index_joint_(0|1|2|3)": 0.5,
                "middle_joint_(0|1|2|3)": 0.5,
                "ring_joint_(0|1|2|3)": 0.5,
                "thumb_joint_(0|1|2|3)": 0.5,
            },
            stiffness={
                "iiwa7_joint_(1|2|3|4)": 300.0,
                "iiwa7_joint_5": 100.0,
                "iiwa7_joint_6": 50.0,
                "iiwa7_joint_7": 25.0,
                "index_joint_(0|1|2|3)": 3.0,
                "middle_joint_(0|1|2|3)": 3.0,
                "ring_joint_(0|1|2|3)": 3.0,
                "thumb_joint_(0|1|2|3)": 3.0,
            },
            damping={
                "iiwa7_joint_(1|2|3|4)": 45.0,
                "iiwa7_joint_5": 20.0,
                "iiwa7_joint_6": 15.0,
                "iiwa7_joint_7": 15.0,
                "index_joint_(0|1|2|3)": 0.1,
                "middle_joint_(0|1|2|3)": 0.1,
                "ring_joint_(0|1|2|3)": 0.1,
                "thumb_joint_(0|1|2|3)": 0.1,
            },
            # IsaacLab 3.0: ADR joint-friction scaling snapshots actuator
            # values during env init, before ArticulationNode setup runs.
            friction={
                "iiwa7_joint_(1|2|3|4|5|6|7)": 1.0,
                "index_joint_(0|1|2|3)": 0.01,
                "middle_joint_(0|1|2|3)": 0.01,
                "ring_joint_(0|1|2|3)": 0.01,
                "thumb_joint_(0|1|2|3)": 0.01,
            },
            # maximum values to scale with ADR
            armature={
                "iiwa7_joint_(1|2|3|4|5|6|7)": 0.1,
                "index_joint_(0|1|2|3)": 1e-4,
                "middle_joint_(0|1|2|3)": 1e-4,
                "ring_joint_(0|1|2|3)": 1e-4,
                "thumb_joint_(0|1|2|3)": 1e-4,
            },
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of Kuka-Allegro robot."""
