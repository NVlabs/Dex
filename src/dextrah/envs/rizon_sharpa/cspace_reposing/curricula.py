"""Rizon-Sharpa reposing ADR parameter pairs and scene-physics ranges.

The gravity variant derives from the same table. Task cfgs select any full-speed
variant explicitly before launch overrides are applied.
"""

import copy

from dextrah.program.specs.reposing import ROBOT_PHYSICS_ADR, AdrTable, with_gravity

# ── ADR curricula ──────────────────────────────────────────────────────────────

# Robot-spawn noise stays off; object spawns and reward ramps follow difficulty.
RS_REPOSING_ADR: AdrTable = {
    "object_wrench": {"max_linear_accel": (0.0, 10.0)},
    "object_spawn": {
        "x_width_spawn": (0.0, 0.5),
        "y_width_spawn": (0.0, 0.70),
        "rotation": (0.0, 1.0),
    },
    "object_state_noise": {
        "object_pos_noise": (0.0, 0.03),
        "object_pos_bias": (0.0, 0.02),
        "object_rot_noise": (0.0, 0.1),
        "object_rot_bias": (0.0, 0.08),
    },
    "robot_spawn": {"joint_pos_noise": (0.0, 0.0), "joint_vel_noise": (0.0, 0.0)},
    "robot_state_noise": {
        "robot_joint_pos_noise": (0.0, 0.08),
        "robot_joint_pos_bias": (0.0, 0.08),
        "robot_joint_vel_noise": (0.0, 0.18),
        "robot_joint_vel_bias": (0.0, 0.08),
    },
    "reward_weights": {
        "finger_curl_reg": (0.01, 0.0),
        "object_to_goal_sharpness": (15.0, 20.0),
        "lift_weight": (0.0, 0.0),
    },
    "pd_targets": {"velocity_target_factor": (1.0, 1.0)},
    "fabric_params": {
        "damping_gain": (10.0, 10.0),
        "arm_speed_scale": (1.0, 0.5),
        "hand_speed_scale": (1.0, 1.0),
    },
    # Required at (0, 0): the declared layouts omit the velocity columns this scales.
    "observation_annealing": {"coefficient": (0.0, 0.0)},
}

RS_REPOSING_GRAVITY_ADR: AdrTable = with_gravity(RS_REPOSING_ADR)

# ── physics randomization max ranges ──────────────────────────────────────────

# Shared robot physics ranges plus the reposing object's material and mass ranges.
RS_REPOSING_PHYSICS_ADR = {
    **copy.deepcopy(ROBOT_PHYSICS_ADR),
    "object_physics_material": {
        "static_friction_range": (0.5, 1.0),
        "dynamic_friction_range": (0.5, 1.0),
        "restitution_range": (0.0, 0.0),
    },
    "object_scale_mass": {"mass_distribution_params": (0.2, 2.0)},
}
