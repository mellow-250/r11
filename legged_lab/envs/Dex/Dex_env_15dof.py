import torch
from isaaclab.utils.math import quat_apply, quat_conjugate

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.Dex.Dex_env import DexEnv

class Dex_15dof_Env(DexEnv, BaseEnv):
    def init_buffers(self):
        print("self.robot.joint_names:", self.robot.joint_names)

        BaseEnv.init_buffers(self)

        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.ankle_joint_ids, _ = self.robot.find_joints(
            name_keys=["ankle_pitch_l_joint", "ankle_pitch_r_joint", "ankle_roll_l_joint", "ankle_roll_r_joint"],
            preserve_order=True,
        )
        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["ankle_roll_l_link", "ankle_roll_r_link"], preserve_order=True
        )
        self.left_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "hip_pitch_l_joint",
                "hip_roll_l_joint",
                "hip_yaw_l_joint",
                "knee_pitch_l_joint",
                "ankle_pitch_l_joint",
                "ankle_roll_l_joint",
            ],
            preserve_order=True,
        )
        self.right_leg_ids, _ = self.robot.find_joints(
            name_keys=[
                "hip_pitch_r_joint",
                "hip_roll_r_joint",
                "hip_yaw_r_joint",
                "knee_pitch_r_joint",
                "ankle_pitch_r_joint",
                "ankle_roll_r_joint",
            ],
            preserve_order=True,
        )
        self.trunk_index, _ = self.robot.find_bodies(
            name_keys=[
                "waist_pitch.*",
            ],
            preserve_order=True,
        )
        self.trunk_index = self.trunk_index[0]  # list -> int

    def get_amp_obs_for_expert_trans(self):
        """Gets amp obs from policy"""

        left_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[0], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        right_foot_pos = (
            self.robot.data.body_state_w[:, self.feet_body_ids[1], :3] - self.robot.data.root_state_w[:, 0:3]
        )
        left_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_foot_pos)
        right_foot_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_foot_pos)
        self.left_leg_dof_pos = self.robot.data.joint_pos[:, self.left_leg_ids]
        self.right_leg_dof_pos = self.robot.data.joint_pos[:, self.right_leg_ids]
        self.left_leg_dof_vel = self.robot.data.joint_vel[:, self.left_leg_ids]
        self.right_leg_dof_vel = self.robot.data.joint_vel[:, self.right_leg_ids]
        return torch.cat((
            self.left_leg_dof_pos,  # 数据集默认顺序是urdf顺序 先左腿再右腿
            self.right_leg_dof_pos,
            self.left_leg_dof_vel,
            self.right_leg_dof_vel,
            left_foot_pos,
            right_foot_pos,
            self.walk_mask.unsqueeze(-1),
        ), dim=-1)
