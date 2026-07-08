import time
from copy import deepcopy
from typing import Dict

import numpy as np
import torch

import rsl_rl.utils.symmetry.mirror_info_r11_12dof as mirror_info


class sym_r11_12dof_matrix:
    def __init__(self, device):
        self.device = device
        self.policy_history = 10
        self.critic_history = 10

        dof_mirror_matrix = self.mirror_rule_to_matrix(
            mirror_info.mirrored_indices, negative_flag=mirror_info.negative_flag
        )
        self.dof_mirror_matrix = torch.from_numpy(dof_mirror_matrix).to(self.device).to(torch.float32)

        policy_obs_terms = {
            "ang_vel": (False, [True, False, True]),
            "projected_gravity": (False, [False, True, False]),
            "command": (False, [False, True, True]),
            "joint_pos": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "joint_vel": (mirror_info.mirrored_indices, mirror_info.negative_flag),
            "action": (mirror_info.mirrored_indices, mirror_info.negative_flag),
        }

        critic_obs_terms = deepcopy(policy_obs_terms)
        critic_obs_terms.update({
            "lin_vel": (False, [False, True, False]),
            "feet_contact": ([1, 0], [False, False]),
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
        for rule_tuple in obs_terms.values():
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
            coeff = -1.0 if negative_flag[i] else 1.0
            mirror_matrix[target_idx, i] = coeff
            mirror_matrix[i, target_idx] = coeff
        return mirror_matrix

    @torch.no_grad()
    def mirror_critic_obs(self, obs: torch.Tensor):
        return torch.einsum("btl,lm->btm", obs, self.critic_obs_mirror_matrix)

    @torch.no_grad()
    def mirror_policy_obs(self, obs: torch.Tensor):
        return torch.einsum("btl,lm->btm", obs, self.policy_obs_mirror_matrix)

    @torch.no_grad()
    def check_policy_obs_symmetry_breaking(self, obs: torch.Tensor, obs_m: torch.Tensor):
        batch_num = obs.shape[0]
        return torch.zeros(batch_num, dtype=torch.bool, device=obs.device)

    @torch.no_grad()
    def mirror_action(self, action: torch.Tensor):
        return action @ self.dof_mirror_matrix

    @torch.no_grad()
    def mirror_obs_history(self, obs: torch.Tensor, history_length: int, mirror_func: callable):
        batch_num = obs.shape[0]
        obs = obs.reshape(batch_num, history_length, -1)
        mirrored_obs = mirror_func(obs)
        return mirrored_obs.flatten(start_dim=1)


if __name__ == "__main__":
    s1 = sym_r11_12dof_matrix("cuda")
    num_envs = 1000

    num_dofs = 12
    num_policy_obs = 9 + 3 * num_dofs  # 45
    num_critic_obs = num_policy_obs + 5  # 50
    history_length = 10
    policy_obs = torch.rand((num_envs, history_length, num_policy_obs), device="cuda")
    policy_obs = policy_obs.flatten(start_dim=1)
    critic_obs = torch.rand((num_envs, history_length, num_critic_obs), device="cuda")
    critic_obs = critic_obs.flatten(start_dim=1)
    actions = torch.rand((num_envs, num_dofs), device="cuda")

    s1.mirror_obs_history(critic_obs, history_length, s1.mirror_critic_obs)
    s1.mirror_obs_history(policy_obs, history_length, s1.mirror_policy_obs)
    s1.data_augmentation(None, policy_obs, actions, obs_type="policy")
    s1.data_augmentation(None, critic_obs, actions, obs_type="critic")

    num_tests = 100
    total_time = 0
    for _ in range(num_tests):
        policy_obs = torch.rand((num_envs, history_length, num_policy_obs), device="cuda")
        policy_obs = policy_obs.flatten(start_dim=1)
        critic_obs = torch.rand((num_envs, history_length, num_critic_obs), device="cuda")
        critic_obs = critic_obs.flatten(start_dim=1)

        start = time.time()
        s1.data_augmentation(None, policy_obs, actions, obs_type="policy")
        s1.data_augmentation(None, critic_obs, actions, obs_type="critic")
        end = time.time()
        total_time += end - start

    print(total_time / num_tests * 1000, "ms")
