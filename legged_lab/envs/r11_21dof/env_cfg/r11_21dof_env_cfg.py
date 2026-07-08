from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.assets.r11_a2_21dof.r11_a2 import SLS_R11_A2_21DOF_CFG
from legged_lab.envs.base.base_env_config import BaseEnvCfg, RewardCfg
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG


@configclass
class r11_21dofRewardCfg(RewardCfg):
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"std": 0.5})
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
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_yaw.*")},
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
            "min_contact_time": 0.6,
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
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*hip_yaw.*", ".*hip_roll.*"])},
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["torso.*"])},
    )
    stand_still = RewTerm(func=mdp.stand_still, weight=-0.3, params={"std": 0.0})
    joint_deviation_ankle_roll = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle_roll.*"])},
    )
    stand_dof_vel_l2 = RewTerm(func=mdp.stand_dof_vel_l2, weight=-0.1)

@configclass
class r11_21dofEnvCfg(BaseEnvCfg):
    amp_motion_files_display = ["legged_lab/envs/Dex/datasets/motion_visualization/walk.txt"]

    reward = r11_21dofRewardCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.prim_body_name = "pelvis"
        self.scene.robot = SLS_R11_A2_21DOF_CFG
        self.scene.terrain_type = "generator"
        self.scene.terrain_generator = GRAVEL_TERRAINS_CFG
        self.robot.terminate_contacts_body_names = [
            ".*torso_yaw.*",
            ".*knee_pitch.*",
            ".*shoulder_roll.*",
            ".*elbow_pitch.*",
            "pelvis",
        ]
        self.robot.feet_body_names = [".*ankle_roll.*"]
        # self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso_pitch.*"]
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso_yaw.*"]


@configclass
class r11_21dofRoughEnvCfg(r11_21dofEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.enable_height_scan = True
        self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.robot.actor_obs_history_length = 1
        self.robot.critic_obs_history_length = 1
