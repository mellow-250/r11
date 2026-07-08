from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass
import legged_lab.mdp as mdp
from legged_lab.assets.r11_a2_23dof.r11_a2 import SLS_R11_A2_23DOF_CFG
from legged_lab.envs.base.base_env_config import (  # noqa:F401
    BaseEnvCfg,
    RewardCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG

@configclass
class r11RewardCfg(RewardCfg):
    # track_lin_vel_x_exp = RewTerm(func=mdp.track_lin_vel_x_yaw_frame_exp_deadzone, weight=1.2, params={"std": 0.5, "deadzone": 0.2})
    # track_lin_vel_y_exp = RewTerm(func=mdp.track_lin_vel_y_yaw_frame_exp, weight=1.0, params={"std": 0.5})
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"std": 0.5})
    # track_small_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp_with_small_yaw_cmd_gate, weight=1.0, params={"std": 0.4})
    # track_large_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp_with_large_yaw_cmd_gate, weight=1.0, params={"std": 0.7})
    # lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
    # dof_acc_l2_arm = RewTerm(
    #     func=mdp.joint_acc_l2, 
    #     weight=-1e-5, 
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=[
    #                 "shoulder_pitch.*",
    #                 # "shoulder_roll.*",
    #                 # "shoulder_yaw.*",
    #                 "elbow_pitch.*",]),
    #     },
    # )
    # energy_arm = RewTerm(
    #     func=mdp.energy, 
    #     weight=-1e-3, 
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=[
    #                 "shoulder_pitch.*",
    #                 # "shoulder_roll.*",
    #                 # "shoulder_yaw.*",
    #                 "elbow_pitch.*",]),
    #     },
    # )
    # alive = RewTerm(func=mdp.is_alive, weight=2.0)
    # ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    energy = RewTerm(func=mdp.energy, weight=-1e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="(?!.*ankle.*).*"), "threshold": 1.0},
    )
    # fly = RewTerm(
    #     func=mdp.fly,
    #     weight=-1.0,
    #     params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 1.0},
    # )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_euler_L2,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_pitch.*")},
        weight=-1.0,
        # func=mdp.body_orientation_euler_L2, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_yaw.*")}, weight=-1.0
    )
    # flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    # feet_air_time = RewTerm(
    #     func=mdp.feet_air_time_positive_biped,
    #     weight=0.5,
    #     params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 0.5},
    # )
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
    # feet_slide = RewTerm(
    #     func=mdp.feet_slide,
    #     weight=-0.1,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #     },
    # )
    # soft_touchdown = RewTerm(
    #     func=mdp.soft_touchdown_velocity,
    #     weight=1.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "sigma_z": 0.12,
    #         "sigma_xy": 0.25,
    #         "w_z": 0.25,
    #         "w_xy": 1.0,
    #         "contact_force_threshold": 5.0,
    #         "touchdown_window": 0.06,
    #         "require_command": True,
    #     },
    # )
    # touchdown_front_knee_straighter = RewTerm(
    #     func=mdp.touchdown_front_knee_straighter_than_rear,
    #     weight=0.5,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=["knee_pitch_l_joint", "knee_pitch_r_joint"]),
    #         "contact_force_threshold": 5.0,
    #         "touchdown_window": 0.06,
    #         "min_forward_cmd": 0.2,
    #         "margin": 0.0,
    #         "sigma": 0.15,
    #     },
    # )
    
    # feet_slide_rot = RewTerm(
    #     func=mdp.feet_slide_biped_rotate_double_stance,
    #     weight=-50,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["ankle_roll_l_link", "ankle_roll_r_link"]),
    #         "yaw_only": True,
    #         "contact_force_threshold": 0.0,
    #     },
    # )
    dual_contact_penalty = RewTerm(
        func=mdp.dual_contact_penalty,
        weight=-300.0,  # 大幅降低权重，只轻微惩罚长时间双足接触
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
            "min_contact_time": 1.0,  
        },
    )
    # feet_force = RewTerm(
    #     func=mdp.body_force,
    #     weight=-3e-3,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
    #         "threshold": 700,
    #         "max_reward": 400,
    #     },
    # )
    # feet_force_walk = RewTerm(
    #     func=mdp.body_force_walk,
    #     weight=-3e-3,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
    #         "threshold": 650,
    #         "max_reward": 400,
    #     },
    # )
    # feet_force_run = RewTerm(
    #     func=mdp.body_force_run,
    #     weight=-9e-3,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"),
    #         "threshold": 800,
    #         "max_reward": 400,
    #     },
    # )
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.25},
    )
    # feet_too_near_y = RewTerm(
    #     func=mdp.feet_too_near_humanoid_y_local,
    #     weight=-3.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"]), "threshold": 0.2},
    # )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=[".*ankle_roll.*"])},
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*hip_yaw.*", ".*hip_roll.*"]
            )
        },
    )
    # joint_deviation_arms = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.2,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot", joint_names=["shoulder_roll.*", "shoulder_yaw.*"]
    #         )
    #     },
    # )
    # joint_deviation_waist = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.03,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot", joint_names=["waist_yaw.*"]
    #         )
    #     },
    # )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["torso.*"]
            )
        },
    )
    # joint_deviation_legs = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.04,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder_pitch.*", "elbow.*", ".*hip_pitch.*", ".*knee.*"])},
    # )

    # joint_deviation_feet = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.1,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle.*"])},
    # )
    # joint_deviation_stand_upper_body = RewTerm(
    #     func=mdp.stand_still,
    #     weight=-0.3,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot", joint_names=["elbow.*", "shoulder.*"]
    #         ),
    #         "std": 0.08
    #     },
    # )
    stand_still = RewTerm(func=mdp.stand_still, weight=-0.3, params={"std": 0.0})
    # stand_dof_vel_l2 = RewTerm(func=mdp.stand_dof_vel_l2, weight=-2e-3)
    
    
    joint_deviation_ankle_roll = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle_roll.*"])},
    )

@configclass
class r11EnvCfg(BaseEnvCfg):
    amp_motion_files_display = ["legged_lab/envs/Dex/datasets/motion_visualization/walk.txt"]

    reward = r11RewardCfg()

    # scene = BaseEnvCfg.scene.copy(
    #     update=dict(
    #         robot=MyBot_USD,
    #         max_episode_length_s=20.0,
    #         num_envs=4096,
    #         env_spacing=2.5,
    #         terrain_type="plane",     # 先禁地形，平地起步
    #         terrain_generator=None,
    #         height_scanner=BaseEnvCfg.scene.height_scanner.copy(update=dict(
    #             enable_height_scan=False,  # 先
    #             prim_body_name="pelvis"    # 以后开再设
    #         )),
    #     )
    # )

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.prim_body_name = "pelvis"
        self.scene.robot = SLS_R11_A2_23DOF_CFG
        # self.scene.terrain_type = "plane"
        # self.scene.terrain_generator = None

        self.scene.terrain_type = "generator"
        self.scene.terrain_generator = GRAVEL_TERRAINS_CFG
        # self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.robot.terminate_contacts_body_names = [
            ".*torso_pitch.*",
            ".*knee_pitch.*",
            ".*shoulder_roll.*",
            ".*elbow_pitch.*",
            "pelvis",
        ]
        # self.robot.terminate_contacts_body_names = [".*knee_pitch.*", ".*hip_yaw.*", ".*shoulder_roll.*", ".*hip_roll.*", ".*elbow_pitch.*", "pelvis"]
        
        self.robot.feet_body_names = [".*ankle_roll.*"]
        self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso_pitch.*"]
        # self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso_yaw.*"]


@configclass
class r11RoughEnvCfg(r11EnvCfg):

    def __post_init__(self):
        super().__post_init__()
        self.scene.height_scanner.enable_height_scan = True
        self.scene.terrain_generator = ROUGH_TERRAINS_CFG
        self.robot.actor_obs_history_length = 1
        self.robot.critic_obs_history_length = 1
        # self.reward.feet_air_time.weight = 0.25
        # self.reward.track_lin_vel_xy_exp.weight = 1.5
        # self.reward.track_ang_vel_z_exp.weight = 1.5
        # self.reward.lin_vel_z_l2.weight = -0.25
