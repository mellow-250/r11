# Copyright (c) 2025 Xuxin @ 747302550. 保留所有权利. 未经许可，禁止复制、修改或分发
import torch
import numpy as np

from typing import Dict
import rsl_rl.utils.symmetry.mirror_info as mirror_info
from copy import deepcopy

class sym_tiangong_23dof_matrix:
    def __init__(self, device):
        self.device = device
        self.policy_history = 10
        self.critic_history = 10

        dof_mirror_matrix = self.mirror_rule_to_matrix(mirror_info.mirrored_indices, negative_flag=mirror_info.negative_flag)
        self.dof_mirror_matrix = torch.from_numpy(dof_mirror_matrix).to(self.device).to(torch.float32)

        # ang_vel * self.obs_scales.ang_vel, # 3
        # projected_gravity * self.obs_scales.projected_gravity, # 3
        # command * self.obs_scales.commands, # 3
        # amp_condition_onehot, # 6
        # joint_pos * self.obs_scales.joint_pos, # 23
        # joint_vel * self.obs_scales.joint_vel, # 23
        # action * self.obs_scales.actions, # 23
        policy_obs_terms = {
            "ang_vel": (False, [True, False, True]),  # [-wx,wy,-wz]
            "projected_gravity": (False, [False, True, False]),  # [gx,-gy,gz]
            "command": (False, [False, True, True]),  # [vx,-vy,-wz]
            "amp_condition": (False, [False, False, False, False, False, False]),  # keep condition one-hot unchanged
            "joint_pos": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "joint_vel": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "action": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "sym_flag": (False, [True]),  # +-1
        }

        # root_lin_vel * self.obs_scales.lin_vel, # 3
        # feet_contact, # 2
        critic_obs_terms = deepcopy(policy_obs_terms)
        critic_obs_terms.update({
            "lin_vel": (False, [False, True, False]),  # [vx, -vy, vz]
            "feet_contact": ([1, 0], [False, False]),  # swap
        })
        self.policy_obs_mirror_matrix = self.get_mirror_matrix(policy_obs_terms)
        self.critic_obs_mirror_matrix = self.get_mirror_matrix(critic_obs_terms)

    def data_augmentation(self, env, obs, actions, obs_type):
        if obs is None:
            obs_batch = None
        else:
            if obs_type == "policy":
                obs_mirror = self.mirror_obs_history(obs, self.policy_history, self.mirror_policy_obs)
            elif obs_type == "critic":
                obs_mirror = self.mirror_obs_history(obs, self.policy_history, self.mirror_critic_obs)
            else:
                raise ValueError(f"Invalid observation type: {obs_type}")
            obs_batch = torch.vstack((obs, obs_mirror))

        if actions is None:
            actions_batch = None
        else:
            actions_mirror = self.mirror_action(actions)
            actions_batch = torch.vstack((actions, actions_mirror))
        return obs_batch, actions_batch

    def get_mirror_matrix(self, obs_terms: Dict):
        total_mirror_matrix = []
        for key, rule_tuple in obs_terms.items():
            swapped_indices, negative_flag = rule_tuple
            mirror_matrix = self.mirror_rule_to_matrix(swapped_indices, negative_flag)
            mirror_matrix = torch.from_numpy(mirror_matrix).to(self.device).to(torch.float32)
            total_mirror_matrix.append(mirror_matrix)
        return torch.block_diag(*total_mirror_matrix)

    @staticmethod
    def mirror_rule_to_matrix(swapped_indices: list, negative_flag: list):
        n = len(negative_flag)
        mirror_matrix = np.zeros((n, n), dtype=float)
        for i in range(n):
            if swapped_indices:
                target_idx = swapped_indices[i]
            else:
                target_idx = i
            # 如果不需要取负，系数为1；需要取负，系数为-1
            coeff = -1.0 if negative_flag[i] else 1.0
            mirror_matrix[target_idx, i] = coeff
            mirror_matrix[i, target_idx] = coeff
        return mirror_matrix

    @torch.no_grad()
    def mirror_critic_obs(self, obs: torch.Tensor):
        # [batch, time, length] * [length, length]
        mirrored_obs = torch.einsum("btl,lm->btm", obs, self.critic_obs_mirror_matrix)
        return mirrored_obs

    @torch.no_grad()
    def mirror_policy_obs(self, obs: torch.Tensor):
        # [batch, time, length] * [length, length]
        mirrored_obs = torch.einsum("btl,lm->btm", obs, self.policy_obs_mirror_matrix)
        return mirrored_obs

    @torch.no_grad()
    def check_policy_obs_symmetry_breaking(self, obs: torch.Tensor, obs_m: torch.Tensor):
        batch_num = obs.shape[0]
        obs_r = obs.reshape(batch_num, self.policy_history, -1)  # [batch, time, length]
        obs_r_m = obs_m.reshape(batch_num, self.policy_history, -1)
        sym_flag = obs_r_m[:, :, -1]
        return torch.any(sym_flag != 0, dim=-1)  # history中只要有一个就不sym

    @torch.no_grad()
    def mirror_action(self, action: torch.Tensor):
        mirrored_obs = action @ self.dof_mirror_matrix
        return mirrored_obs

    @torch.no_grad()
    def mirror_obs_history(self, obs: torch.Tensor, history_length: int, mirror_func: callable):
        "不修改原tensor"
        batch_num = obs.shape[0]
        obs = obs.reshape(batch_num, history_length, -1)  # [num_env, history, num_obs]
        mirrored_obs = mirror_func(obs)
        out = mirrored_obs.flatten(start_dim=1)
        return out


if __name__ == "__main__":
    s1 = sym_tiangong_23dof_matrix("cuda")
    num_envs = 1000

    num_dofs = 23
    num_policy_obs = 9 + 6 + 3 * num_dofs + 1
    num_critic_obs = num_policy_obs + 5
    history_length = 10
    policy_obs = torch.rand((num_envs, history_length, num_policy_obs), device="cuda")
    policy_obs = policy_obs.flatten(start_dim=1)
    critic_obs = torch.rand((num_envs, history_length, num_critic_obs), device="cuda")
    critic_obs = critic_obs.flatten(start_dim=1)
    actions = torch.rand((num_envs, num_dofs), device="cuda")

    mirror_flag = torch.ones(num_envs, dtype=bool, device="cuda")
    m1 = s1.mirror_obs_history(critic_obs, history_length, s1.mirror_critic_obs)
    m1 = s1.mirror_obs_history(policy_obs, history_length, s1.mirror_policy_obs)

    m1 = s1.data_augmentation(None, policy_obs, actions, obs_type="policy")
    m1 = s1.data_augmentation(None, critic_obs, actions, obs_type="critic")

    import time
    num_tests = 100

    time1 = 0
    for i in range(num_tests):
        policy_obs = torch.rand((num_envs, history_length, num_policy_obs), device="cuda")
        policy_obs = policy_obs.flatten(start_dim=1)
        critic_obs = torch.rand((num_envs, history_length, num_critic_obs), device="cuda")
        critic_obs = critic_obs.flatten(start_dim=1)

        start = time.time()
        m1 = s1.data_augmentation(None, policy_obs, actions, obs_type="policy")
        m1 = s1.data_augmentation(None, critic_obs, actions, obs_type="critic")
        end = time.time()
        time1 += end - start

    print(time1 / num_tests * 1000, "ms")  # 0.05
