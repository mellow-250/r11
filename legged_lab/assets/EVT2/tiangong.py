import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# from legged_lab.assets import ASSET_DIR
from legged_lab.assets import ISAAC_ASSET_DIR

DEX_V3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ISAAC_ASSET_DIR}/EVT2/urdf_simplify_collision/tiangong2dex_locomotion_23dof.urdf",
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
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            "hip_pitch_l_joint": -0.25,   # l_hip_pitch
            "hip_roll_l_joint": 0.0,    # l_hip_roll
            "hip_yaw_l_joint": 0.0,   # l_hip_yaw
            "knee_pitch_l_joint": 0.5,  # l_knee
            "ankle_pitch_l_joint": -0.25, # l_ankle_pitch
            "ankle_roll_l_joint": 0.0,  # l_ankle_roll
            "hip_pitch_r_joint": -0.25,   # r_hip_pitch
            "hip_roll_r_joint": 0.0,    # r_hip_roll
            "hip_yaw_r_joint": 0.0,   # r_hip_yaw
            "knee_pitch_r_joint": 0.5,  # r_knee
            "ankle_pitch_r_joint": -0.25, # r_ankle_pitch
            "ankle_roll_r_joint": 0.0,  # r_ankle_roll
            "waist_yaw_joint": 0.0,     # waist_yaw
            "waist_roll_joint": 0.0,    # waist_roll
            "waist_pitch_joint": 0.0,   # waist_pitch
            "shoulder_pitch_l_joint": 0.0, # l_shoulder_pitch
            "shoulder_roll_l_joint": 0.3,  # l_shoulder_roll
            "shoulder_yaw_l_joint": 0.0,   # l_shoulder_yaw
            "elbow_pitch_l_joint": -0.3,   # l_elbow
            "shoulder_pitch_r_joint": 0.0, # r_shoulder_pitch
            "shoulder_roll_r_joint": -0.3, # r_shoulder_roll
            "shoulder_yaw_r_joint": 0.0,   # r_shoulder_yaw
            "elbow_pitch_r_joint": -0.3,   # r_elbow
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.97,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*hip_yaw.*joint",
                ".*hip_roll.*joint",
                ".*hip_pitch.*joint",
                ".*knee_pitch.*joint",
            ],
            effort_limit_sim={
                ".*hip_yaw.*joint": 150,
                ".*hip_roll.*joint": 235,
                ".*hip_pitch.*joint": 235,
                ".*knee_pitch.*joint": 400,
            },
            velocity_limit_sim={
                ".*hip_yaw.*joint": 13.823,
                ".*hip_roll.*joint": 16.76,
                ".*hip_pitch.*joint": 16.76,
                ".*knee_pitch.*joint": 11.106,
            },
            stiffness={
                ".*hip_yaw.*joint": 640,
                ".*hip_roll.*joint": 880,
                ".*hip_pitch.*joint": 880,
                ".*knee_pitch.*joint": 1240,
            },
            damping={
                ".*hip_yaw.*joint": 25,
                ".*hip_roll.*joint": 33,
                ".*hip_pitch.*joint": 33,
                ".*knee_pitch.*joint": 48,
            },
        ),

        "feet": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*ankle_pitch.*joint",
                ".*ankle_roll.*joint",
            ],
            effort_limit_sim={
                ".*ankle_pitch.*joint": 55,
                ".*ankle_roll.*joint": 55,
            },
            velocity_limit_sim={
                ".*ankle_pitch.*joint": 14.14,
                ".*ankle_roll.*joint": 14.14,
            },
            stiffness={
                ".*ankle_pitch.*joint": 53,
                ".*ankle_roll.*joint": 53,
            },
            damping={
                ".*ankle_pitch.*joint": 2.1,
                ".*ankle_roll.*joint": 2.1,
            },
        ),

        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
            ],
            effort_limit_sim={
                "waist_yaw_joint": 91,
                "waist_roll_joint": 91,
                "waist_pitch_joint": 91,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 9.2153,
                "waist_roll_joint": 9.2153,
                "waist_pitch_joint": 9.2153,
            },
            stiffness={
                "waist_yaw_joint": 410,
                "waist_roll_joint": 410,
                "waist_pitch_joint": 410,
            },  # <-- 你来填
            damping={
                "waist_yaw_joint": 41,
                "waist_roll_joint": 41,
                "waist_pitch_joint": 41,
            },    # <-- 你来填
        ),

        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*shoulder_pitch.*joint",
                ".*shoulder_roll.*joint",
                ".*shoulder_yaw.*joint",
                ".*elbow_pitch.*joint",
                # ".*elbow_yaw.*joint",
                # ".*wrist_roll.*joint",
                # ".*wrist_pitch.*joint",
            ],
            effort_limit_sim={
                ".*shoulder_pitch.*joint": 90,
                ".*shoulder_roll.*joint": 90,
                ".*shoulder_yaw.*joint": 50,
                ".*elbow_pitch.*joint": 50,
                # ".*elbow_yaw.*joint": 36,
                # ".*wrist_roll.*joint": 36,
                # ".*wrist_pitch.*joint": 36,
            },
            velocity_limit_sim={
                ".*shoulder_pitch.*joint": 7.23,
                ".*shoulder_roll.*joint": 7.23,
                ".*shoulder_yaw.*joint": 11.41,
                ".*elbow_pitch.*joint": 11.41,
                # ".*elbow_yaw.*joint": 9.739,
                # ".*wrist_roll.*joint": 9.739,
                # ".*wrist_pitch.*joint": 9.739,
            },
            stiffness={
                ".*shoulder_pitch.*joint": 100.0,
                ".*shoulder_roll.*joint": 100.0,
                ".*shoulder_yaw.*joint": 90.0,
                ".*elbow_pitch.*joint": 90.0,
                # ".*elbow_yaw.*joint": 50,
                # ".*wrist_roll.*joint": 20,
                # ".*wrist_pitch.*joint": 20,
            },
            damping={
                ".*shoulder_pitch.*joint":7.4,
                ".*shoulder_roll.*joint": 7.4,
                ".*shoulder_yaw.*joint": 5.9,
                ".*elbow_pitch.*joint": 5.9,
                # ".*elbow_yaw.*joint": 5,
                # ".*wrist_roll.*joint": 2,
                # ".*wrist_pitch.*joint": 2,
            },
            # ----------------5 times---------------
            # stiffness={
            #     ".*shoulder_pitch.*joint": 750,
            #     ".*shoulder_roll.*joint": 250,
            #     ".*shoulder_yaw.*joint": 250,
            #     ".*elbow_pitch.*joint": 750,
            #     # ".*elbow_yaw.*joint": 50,
            #     # ".*wrist_roll.*joint": 20,
            #     # ".*wrist_pitch.*joint": 20,
            # },
            # damping={
            #     ".*shoulder_pitch.*joint": 25,
            #     ".*shoulder_roll.*joint": 12.5,
            #     ".*shoulder_yaw.*joint": 12.5,
            #     ".*elbow_pitch.*joint": 25,
            #     # ".*elbow_yaw.*joint": 5,
            #     # ".*wrist_roll.*joint": 2,
            #     # ".*wrist_pitch.*joint": 2,
            # },
            # -------------10 times--------------

            # stiffness={
            #     ".*shoulder_pitch.*joint": 1500,
            #     ".*shoulder_roll.*joint": 500,
            #     ".*shoulder_yaw.*joint": 500,
            #     ".*elbow_pitch.*joint": 1500,
            #     # ".*elbow_yaw.*joint": 50,
            #     # ".*wrist_roll.*joint": 20,
            #     # ".*wrist_pitch.*joint": 20,
            # },
            # damping={
            #     ".*shoulder_pitch.*joint": 50,
            #     ".*shoulder_roll.*joint": 25,
            #     ".*shoulder_yaw.*joint": 25,
            #     ".*elbow_pitch.*joint": 50,
            #     # ".*elbow_yaw.*joint": 5,
            #     # ".*wrist_roll.*joint": 2,
            #     # ".*wrist_pitch.*joint": 2,
            # },

        ),
    },
)


D3_ACTION_SCALE = {}
for a in DEX_V3_CFG.actuators.values():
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
