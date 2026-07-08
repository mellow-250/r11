# Copyright (c) 2025 Xuxin @ 747302550. 保留所有权利. 未经许可，禁止复制、修改或分发
import torch

from copy import deepcopy
from rsl_rl.utils.symmetry.sym_tiangong_23dof_matrix import sym_tiangong_23dof_matrix
import rsl_rl.utils.symmetry.mirror_info_20dof as mirror_info


class sym_tiangong_20dof_matrix(sym_tiangong_23dof_matrix):
    def __init__(self, device):
        self.device = device
        self.policy_history = 10
        self.critic_history = 10

        dof_mirror_matrix = self.mirror_rule_to_matrix(
            mirror_info.mirrored_indices, negative_flag=mirror_info.negative_flag
        )
        self.dof_mirror_matrix = torch.from_numpy(dof_mirror_matrix).to(self.device).to(torch.float32)

        # ang_vel * self.obs_scales.ang_vel, # 3
        # projected_gravity * self.obs_scales.projected_gravity, # 3
        # command * self.obs_scales.commands, # 3
        # amp_condition_onehot, # 6
        # joint_pos * self.obs_scales.joint_pos, # 20
        # joint_vel * self.obs_scales.joint_vel, # 20
        # action * self.obs_scales.actions, # 20
        # sym_flag, # 1
        policy_obs_terms = {
            "ang_vel": (False, [True, False, True]),
            "projected_gravity": (False, [False, True, False]),
            "command": (False, [False, True, True]),
            "amp_condition": (False, [False, False, False, False, False, False]),
            "joint_pos": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "joint_vel": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "action": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "sym_flag": (False, [True]),
        }

        critic_obs_terms = deepcopy(policy_obs_terms)
        critic_obs_terms.update({
            "lin_vel": (False, [False, True, False]),
            "feet_contact": ([1, 0], [False, False]),
        })
        self.policy_obs_mirror_matrix = self.get_mirror_matrix(policy_obs_terms)
        self.critic_obs_mirror_matrix = self.get_mirror_matrix(critic_obs_terms)


if __name__ == "__main__":
    s1 = sym_tiangong_20dof_matrix("cuda")
    num_envs = 1000

    num_dofs = 20
    num_policy_obs = 9 + 6 + 3 * num_dofs + 1
    num_critic_obs = num_policy_obs + 5
    history_length = 10
    policy_obs = torch.rand((num_envs, history_length, num_policy_obs), device="cuda")
    policy_obs = policy_obs.flatten(start_dim=1)
    critic_obs = torch.rand((num_envs, history_length, num_critic_obs), device="cuda")
    critic_obs = critic_obs.flatten(start_dim=1)
    actions = torch.rand((num_envs, num_dofs), device="cuda")

    m1 = s1.mirror_obs_history(critic_obs, history_length, s1.mirror_critic_obs)
    m1 = s1.mirror_obs_history(policy_obs, history_length, s1.mirror_policy_obs)
    m1 = s1.data_augmentation(None, policy_obs, actions, obs_type="policy")
    m1 = s1.data_augmentation(None, critic_obs, actions, obs_type="critic")

