# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

"""Configuration for Unitree robots.

The following configurations are available:

* :obj:`G1_MINIMAL_CFG`: G1 humanoid robot with minimal collision bodies

Reference: https://github.com/unitreerobotics/unitree_ros
"""
import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass
import pathlib

HERE = pathlib.Path(__file__).parent

@configclass
class UnitreeArticulationCfg(ArticulationCfg):
    """Configuration for Unitree articulations."""

    joint_sdk_names: list[str] = None

    soft_joint_pos_limit_factor = 0.9

@configclass
class UnitreeUrdfFileCfg(sim_utils.UrdfFileCfg):
    fix_base: bool = False
    activate_contact_sensors: bool = True
    replace_cylinders_with_capsules = True
    joint_drive = sim_utils.UrdfConverterCfg.JointDriveCfg(
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
    )
    articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    )
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    )

    def replace_asset(self, meshes_dir, urdf_path):
        """Replace the asset with a temporary copy to avoid modifying the original asset.

        When need to change the collisions, place the modified URDF file separately in this repository,
        and let `meshes_dir` be provided by `unitree_ros`.
        This function will auto construct a complete `robot_description` file structure in the `/tmp` directory.
        Note: The mesh references inside the URDF should be in the same directory level as the URDF itself.
        """
        tmp_meshes_dir = "/tmp/IsaacLab/u_rl/meshes"
        if os.path.exists(tmp_meshes_dir):
            os.remove(tmp_meshes_dir)
        os.makedirs("/tmp/IsaacLab/u_rl", exist_ok=True)
        os.symlink(meshes_dir, tmp_meshes_dir)

        self.asset_path = "/tmp/IsaacLab/u_rl/robot.urdf"
        if os.path.exists(self.asset_path):
            os.remove(self.asset_path)
        os.symlink(urdf_path, self.asset_path)
""" Configuration for the SLS robots."""
SLS_R11_A2_23DOF_CFG = UnitreeArticulationCfg(
    spawn=UnitreeUrdfFileCfg(
        replace_cylinders_with_capsules=True,
        asset_path=f"{HERE}/r11_a2_23dof.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.016),
        joint_pos={
            "left_hip_pitch_joint": 0.1,
            "right_hip_pitch_joint": -0.1,
            "left_knee_pitch_joint": -0.3,
            "right_knee_pitch_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            "left_shoulder_pitch_joint": 0.3,
            "right_shoulder_pitch_joint": -0.3,
            "left_shoulder_roll_joint": -0.25,
            "right_shoulder_roll_joint": 0.25,
            "left_elbow_pitch_joint": -0.97,
            "right_elbow_pitch_joint": 0.97,
            # "left_wrist_roll_joint": -0.15,
            # "right_wrist_roll_joint": 0.15,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "hip-knee-168": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*"],
            effort_limit_sim=168,
            velocity_limit_sim=26.1,
            stiffness={
                ".*_hip_.*": 260.0,
                ".*_knee_.*": 230.0,
            },
            damping={
                ".*_hip_roll_.*": 6.0,
                ".*_knee_.*": 8.0,
            },
            armature=0.01,
        ),
        "torso-96": ImplicitActuatorCfg(
            joint_names_expr=[
                "torso_yaw_joint",
                ".*_ankle_roll_.*",
                ".*_ankle_pitch_.*"
            ],
            effort_limit_sim=96,
            velocity_limit_sim=12.9,
            stiffness=200.0,
            damping=5.0,
            armature=0.01,
        ),
        "shoulder-torso-40": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*",
                "torso_roll_joint",
                "torso_pitch_joint",
            ],
            effort_limit_sim=40,
            velocity_limit_sim=4.71,
            stiffness=50.0,
            damping={
                ".*_shoulder_.*": 1.0,
                "torso_roll_joint": 5.0,
                "torso_pitch_joint": 5.0,
            },
            armature=0.01,
        ),
        "elbow-23": ImplicitActuatorCfg(
            joint_names_expr=[".*_elbow_pitch_.*"],
            effort_limit_sim=25,
            velocity_limit_sim=4.71,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        # "wrist-head-13": ImplicitActuatorCfg(
        #     joint_names_expr=[".*_wrist.*", "head_.*"],
        #     effort_limit_sim=13,
        #     velocity_limit_sim=4.71,
        #     stiffness=30.0,
        #     damping=1.0,
        #     armature=0.01,
        # ),
    },
    joint_sdk_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_pitch_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_pitch_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "torso_yaw_joint",
        "torso_roll_joint",
        "torso_pitch_joint",
        "head_roll_joint",
        "head_pitch_joint",
        "head_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_pitch_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_pitch_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
)
D3_ACTION_SCALE = {}
for a in SLS_R11_A2_23DOF_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            D3_ACTION_SCALE[n] = 0.25
            
            
         
         
         
            
SLS_R11_A2_29DOF_CFG = UnitreeArticulationCfg(
    spawn=UnitreeUrdfFileCfg(
        asset_path=f"{HERE}/r11_a2_29dof.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.016),
        joint_pos={
            "left_hip_pitch_joint": 0.1,
            "right_hip_pitch_joint": -0.1,
            "left_knee_pitch_joint": -0.3,
            "right_knee_pitch_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            "left_shoulder_pitch_joint": 0.3,
            "right_shoulder_pitch_joint": -0.3,
            "left_shoulder_roll_joint": -0.25,
            "right_shoulder_roll_joint": 0.25,
            "left_elbow_pitch_joint": -0.97,
            "right_elbow_pitch_joint": 0.97,
            "left_wrist_roll_joint": -0.15,
            "right_wrist_roll_joint": 0.15,
            
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "hip-knee-168": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_.*", ".*_knee_.*"],
            effort_limit_sim=168,
            velocity_limit_sim=26.1,
            stiffness={
                ".*_hip_.*": 260.0,
                ".*_knee_.*": 230.0,
            },
            damping={
                ".*_hip_roll_.*": 6.0,
                ".*_knee_.*": 8.0,
            },
            armature=0.01,
        ),
        "torso-96": ImplicitActuatorCfg(
            joint_names_expr=[
                "torso_yaw_joint",
                ".*_ankle_roll_.*",
                ".*_ankle_pitch_.*"
            ],
            effort_limit_sim=96,
            velocity_limit_sim=12.9,
            stiffness=200.0,
            damping=5.0,
            armature=0.01,
        ),
        "shoulder-torso-40": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_.*",
                "torso_roll_joint",
                "torso_pitch_joint",
            ],
            effort_limit_sim=40,
            velocity_limit_sim=4.71,
            stiffness=50.0,
            damping={
                ".*_shoulder_.*": 1.0,
                "torso_roll_joint": 5.0,
                "torso_pitch_joint": 5.0,
            },
            armature=0.01,
        ),
        "elbow-23": ImplicitActuatorCfg(
            joint_names_expr=[".*_elbow_pitch_.*"],
            effort_limit_sim=25,
            velocity_limit_sim=4.71,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        "wrist-head-13": ImplicitActuatorCfg(
            joint_names_expr=[".*_wrist.*"],
            effort_limit_sim=13,
            velocity_limit_sim=4.71,
            stiffness=30.0,
            damping=1.0,
            armature=0.01,
        ),
    },
    joint_sdk_names=[
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_pitch_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_pitch_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "torso_yaw_joint",
        "torso_roll_joint",
        "torso_pitch_joint",
        "head_roll_joint",
        "head_pitch_joint",
        "head_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_pitch_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_pitch_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
)
D3_ACTION_SCALE = {}
for a in SLS_R11_A2_23DOF_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            D3_ACTION_SCALE[n] = 0.25
