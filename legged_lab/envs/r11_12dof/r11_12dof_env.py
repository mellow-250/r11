import torch

from legged_lab.envs.r11.r11_env import r11Env
from legged_lab.envs.r11_12dof.env_cfg.r11_12dof_env_cfg import r11_12dofEnvCfg


class r11_12dofEnv(r11Env):
    cfg: r11_12dofEnvCfg

    def init_buffers(self):
        """12-DOF: 只初始化腿部关节，跳过手臂相关（手臂在 URDF 中 type=fixed）。

        注意：不能用 super().init_buffers() 因为 r11Env.init_buffers 会查 shoulder/elbow，
        而这些关节在 12-DOF URDF 中是 fixed 类型，find_joints 会报错。
        因此用 super(r11Env, self) 跳过 r11Env，直接调用 BaseEnv.init_buffers。
        """
        print("self.robot.joint_names:", self.robot.joint_names)
        for i, name in enumerate(self.robot.data.joint_names):
            print(i, name)

        # 跳过 r11Env.init_buffers（它会查 shoulder/elbow），直接调 BaseEnv.init_buffers
        super(r11Env, self).init_buffers()

        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )

        # 踝关节
        self.ankle_joint_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_ankle_pitch_joint",
                "right_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_ankle_roll_joint",
            ],
            preserve_order=True,
        )

        # 脚 body
        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )

        # 左腿关节（6 个）
        self.left_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_pitch_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
            ],
            preserve_order=True,
        )

        # 右腿关节（6 个）
        self.right_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_pitch_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
            ],
            preserve_order=True,
        )

        # 躯干 body（用于姿态监控）
        self.trunk_index, _ = self.robot.find_bodies(
            name_keys=["pelvis"],
            preserve_order=True,
        )
        self.trunk_index = self.trunk_index[0]

    def get_amp_obs_for_expert_trans(self):
        """12-DOF AMP 观测：只含腿部 pos+vel（共 24 维）。

        返回顺序与 AMPLoader_r11_12dof 对齐：
            right_leg_pos(6) + left_leg_pos(6) + right_leg_vel(6) + left_leg_vel(6) = 24
        """
        self.left_leg_dof_pos = self.robot.data.joint_pos[:, self.left_leg_ids]    # [N, 6]
        self.right_leg_dof_pos = self.robot.data.joint_pos[:, self.right_leg_ids]  # [N, 6]
        self.left_leg_dof_vel = self.robot.data.joint_vel[:, self.left_leg_ids]    # [N, 6]
        self.right_leg_dof_vel = self.robot.data.joint_vel[:, self.right_leg_ids]  # [N, 6]

        return torch.cat((
            self.right_leg_dof_pos,
            self.left_leg_dof_pos,
            self.right_leg_dof_vel,
            self.left_leg_dof_vel,
        ), dim=-1)  # [N, 24]
