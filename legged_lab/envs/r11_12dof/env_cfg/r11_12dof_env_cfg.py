from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.assets.r11_a2_12dof.r11_a2 import SLS_R11_A2_12DOF_CFG
from legged_lab.envs.base.base_env_config import BaseEnvCfg, RewardCfg
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG


@configclass
class r11_12dofRewardCfg(RewardCfg):
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"std": 0.5})
    #yaw_orientation_l2 = RewTerm(func=mdp.yaw_orientation_l2,weight=-2.0,params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},)
    #ang_vel_z_l2_gated = RewTerm(func=mdp.ang_vel_z_l2_gated, weight=-5.0)

    energy = RewTerm(func=mdp.energy, weight=-1e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="(?!.*ankle.*).*"), "threshold": 1.0},
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_euler_L2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    feet_slide_update = RewTerm(
        func=mdp.feet_slide_update,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
            ),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            "contact_force_threshold": 1.0,
            "contact_grace_time": 0.04,
            "contact_full_penalty_time": 0.08,
        },
    )
    dual_contact_penalty = RewTerm(
        func=mdp.dual_contact_penalty,
        weight=-300.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "min_contact_time": 0.5,
        },
    )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*ankle_roll.*"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*hip_yaw.*"])},
    )
    joint_deviation_hip_roll = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*hip_roll.*"])},
    )
    stand_still = RewTerm(func=mdp.stand_still, weight=-0.5, params={"std": 0.05})
    joint_deviation_ankle_roll = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle_roll.*"])},
    )
    # 【改动2】新增：零指令时惩罚关节速度，直接抑制停止时的"晃动"
    stand_dof_vel_l2 = RewTerm(func=mdp.stand_dof_vel_l2, weight=-0.1)
    
@configclass
class r11_12dofEnvCfg(BaseEnvCfg):
    amp_motion_files_display = ["legged_lab/envs/Dex/datasets/motion_visualization/walk.txt"]

    reward = r11_12dofRewardCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.prim_body_name = "pelvis"
        self.scene.robot = SLS_R11_A2_12DOF_CFG
        self.scene.terrain_type = "generator"
        self.scene.terrain_generator = GRAVEL_TERRAINS_CFG
        self.robot.terminate_contacts_body_names = [
            "pelvis",
            ".*knee_pitch.*",
        ]
        self.robot.feet_body_names = [".*ankle_roll.*"]
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = ["pelvis"]
        #self.domain_rand.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}#针对力干扰的场景

@configclass
class r11_12dofRoughEnvCfg(r11_12dofEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.enable_height_scan = True
        self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.robot.actor_obs_history_length = 1
        self.robot.critic_obs_history_length = 1
