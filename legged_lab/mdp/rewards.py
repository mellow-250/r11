# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv
    from legged_lab.envs.Dex.Dex_env import DexEnv


def track_lin_vel_xy_yaw_frame_exp(
    env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(env.command_generator.command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)

def track_lin_vel_x_yaw_frame_exp_deadzone(
    env: BaseEnv, std: float, deadzone: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    cmd_x = env.command_generator.command[:, 0]
    cmd_active = torch.abs(cmd_x) > 0.1

    vel_error = torch.abs(env.command_generator.command[:, 0] - vel_yaw[:, 0])
        # 只有有cmd才启用deadzone；无cmd则deadzone=0
    dz = torch.where(
        cmd_active,
        torch.as_tensor(deadzone, device=vel_error.device, dtype=vel_error.dtype),
        torch.zeros((), device=vel_error.device, dtype=vel_error.dtype),
    )
    vel_error = torch.clamp(vel_error - dz, min=0.0)
    return torch.exp(-torch.square(vel_error) / std**2)
def track_lin_vel_y_yaw_frame_exp(
    env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)

def track_ang_vel_z_world_exp_with_small_yaw_cmd_gate(
    env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    yaw_cmd = env.command_generator.command[:, 2]
    ang_vel_error = torch.square(yaw_cmd - asset.data.root_ang_vel_w[:, 2])
    base_reward = torch.exp(-ang_vel_error / std**2)

    # 仅当 |yaw_cmd| < 0.2 时奖励生效，否则为 0
    valid_mask = (torch.abs(yaw_cmd) < 0.2).float()
    return base_reward * valid_mask

def track_ang_vel_z_world_exp_with_large_yaw_cmd_gate(
    env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    yaw_cmd = env.command_generator.command[:, 2]
    ang_vel_error = torch.square(yaw_cmd - asset.data.root_ang_vel_w[:, 2])
    base_reward = torch.exp(-ang_vel_error / std**2)

    # 仅当 |yaw_cmd| < 0.2 时奖励生效，否则为 0
    valid_mask = (torch.abs(yaw_cmd) > 0.2).float()
    return base_reward * valid_mask


def lin_vel_z_l2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def energy(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.norm(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=-1)
    return reward


def joint_acc_l2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def stand_dof_vel_l2(
    env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.05
    penalty = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
    return penalty * zero_flag


def action_rate_l2(env: BaseEnv) -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :] - env.action_buffer._circular_buffer.buffer[:, -2, :]
        ),
        dim=1,
    )


def undesired_contacts(env: BaseEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)


def fly(env: BaseEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=-1) < 0.5


def flat_orientation_l2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


def is_terminated(env: BaseEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.reset_buf * ~env.time_out_buf

def is_alive(env: BaseEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return ~env.reset_buf

def feet_air_time_positive_biped(env: BaseEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > 0.1
    return reward


def feet_slide_update(
    env: BaseEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_force_threshold: float = 1.0,
    contact_grace_time: float = 0.04,
    contact_full_penalty_time: float = 0.08,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    contact_mask = (contact_force > contact_force_threshold).float()

    ramp_denom = max(contact_full_penalty_time - contact_grace_time, 1e-6)
    slide_weight = ((contact_time - contact_grace_time) / ramp_denom).clamp(min=0.0, max=1.0)
    slide_weight = slide_weight * contact_mask

    reward = torch.sum(body_vel.norm(dim=-1) * slide_weight, dim=1)
    return reward

def feet_slide(
    env: BaseEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward
def feet_slide_biped_rotate_double_stance(
    env: BaseEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    yaw_only: bool = True,
    contact_force_threshold: float = 0.0,
) -> torch.Tensor:
    """
    Penalize feet rotation ONLY when both feet are in contact (double-stance).

    - Contact detection follows the same style as feet_air_time_positive_biped:
      in_contact = (current_contact_time > 0).
    - Rotation measure uses foot link angular velocity (world frame):
      yaw-rate = |w_z| if yaw_only else ||w_xy|| or ||w|| (see below).
    """
    # 1) contact state (same style as your snippet)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]  # (N, n_feet)
    in_contact = contact_time > 0.0  # (N, n_feet) bool

    # (optional) if you want a force threshold too (avoid light touches)
    if contact_force_threshold > 0.0:
        # net_forces_w: (N, n_bodies, 3) in many setups; history variant exists too.
        # Use current net forces if available; fallback to history max if you prefer.
        if hasattr(contact_sensor.data, "net_forces_w"):
            f = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)  # (N, n_feet)
            in_contact = in_contact & (f > contact_force_threshold)
        else:
            # if only history exists
            f = (
                contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
                .norm(dim=-1)
                .max(dim=1)[0]
            )  # (N, n_feet)
            in_contact = in_contact & (f > contact_force_threshold)

    # 2) double-stance mask
    double_stance = torch.sum(in_contact.int(), dim=1) == 2  # (N,)

    # 3) feet angular velocity
    asset: Articulation = env.scene[asset_cfg.name]
    # body_ang_vel_w: (N, n_bodies, 3)
    feet_ang_vel_w = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :]  # (N, n_feet, 3)

    if yaw_only:
        rot_mag = torch.abs(feet_ang_vel_w[..., 2])  # |wz| -> (N, n_feet)
    else:
        # If you really want "rotation in ground plane", you can use xy:
        rot_mag = feet_ang_vel_w[..., :2].norm(dim=-1)  # (N, n_feet)
        # or full norm: feet_ang_vel_w.norm(dim=-1)

    # 4) penalty only when double stance AND in contact
    penalty_per_foot = rot_mag * in_contact  # (N, n_feet)
    penalty = torch.sum(penalty_per_foot, dim=1) * double_stance  # (N,)
    
    cmd = env.command_generator.command  # (N, 3) = [vx, vy, yaw]

    lin_zero = torch.norm(cmd[:, :2], dim=1) < 0.05   # 线速度≈0
    yaw_nonzero = torch.abs(cmd[:, 2]) > 0.05         # 有转向指令

    penalty *= (lin_zero & yaw_nonzero)


    return penalty


def body_force(
    env: BaseEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    return reward

def body_force_walk(
    env: BaseEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    active_mask = env.amp_condition_onehot[:, 5] != 1
    return reward * active_mask.float()

def body_force_run(
    env: BaseEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward < threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    active_mask = env.amp_condition_onehot[:, 5] == 1
    return reward * active_mask.float()


def soft_touchdown_velocity(
    env: BaseEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma_z: float = 0.12,
    sigma_xy: float = 0.25,
    w_z: float = 1.0,
    w_xy: float = 0.25,
    contact_force_threshold: float = 5.0,
    touchdown_window: float = 0.06,
    require_command: bool = True,
) -> torch.Tensor:
    """Reward low foot speed near touchdown, emphasizing vertical velocity."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    feet_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    vxy = torch.norm(feet_vel_w[..., :2], dim=-1)
    # vz = torch.abs(feet_vel_w[..., 2])
    vz_down = torch.clamp(-feet_vel_w[..., 2], min=0.0)

    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    contact_force = torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    touchdown = (contact_time > 0.0) & (contact_time <= touchdown_window) & (contact_force > contact_force_threshold)

    reward_per_foot = torch.exp(-w_z * (vz_down / sigma_z) ** 2 - w_xy * (vxy / sigma_xy) ** 2)
    touchdown_count = touchdown.float().sum(dim=1)
    reward = torch.sum(reward_per_foot * touchdown.float(), dim=1) / (touchdown_count + 1e-6)

    if require_command:
        has_command = (
            torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
        ) > 0.1
        reward = reward * has_command.float()

    return reward


def joint_deviation_l1(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(angle), dim=1)


def body_orientation_l2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_orientation = math_utils.quat_apply_inverse(
        asset.data.body_quat_w[:, asset_cfg.body_ids[0], :], asset.data.GRAVITY_VEC_W
    )
    return torch.sum(torch.square(body_orientation[:, :2]), dim=1)

def body_orientation_euler_L2(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0], :]
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(body_quat)
    body_euler_xy = torch.stack((roll, pitch), dim=-1).rad2deg()  # do not need yaw
    std = 10.
    error = (body_euler_xy / std).clip(min=-2.0, max=2.0)
    penalty = torch.sum(torch.square(error), dim=-1)
    return penalty

def feet_stumble(env: BaseEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.any(
        torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        > 5 * torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]),
        dim=1,
    )


def feet_too_near_humanoid(
    env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.3
) -> torch.Tensor:
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_too_near_humanoid_y_local(
    env: BaseEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.25,
) -> torch.Tensor:
    """Penalize if feet are too close in local-y (left-right) direction."""
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]

    N = env.num_envs

    # world positions
    feet_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]   # (N,2,3)
    root_pos_w = asset.data.root_pos_w                              # (N,3)

    # yaw quaternion
    yaw_quat = math_utils.yaw_quat(asset.data.root_quat_w)          # (N,4)

    # feet vectors relative to root (world)
    feet_vec_w = feet_pos_w - root_pos_w[:, None, :]                # (N,2,3)

    # ---- TorchScript-safe flatten: (N,2,3)->(2N,3), (N,4)->(2N,4)
    feet_vec_w_flat = feet_vec_w.reshape(-1, 3)                     # (2N,3)
    yaw_quat_flat = yaw_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)  # (2N,4)

    feet_vec_b_flat = math_utils.quat_apply_inverse(yaw_quat_flat, feet_vec_w_flat)  # (2N,3)
    feet_vec_b = feet_vec_b_flat.view(N, 2, 3)                      # (N,2,3)

    # local-y distance
    y_dist = torch.abs(feet_vec_b[:, 0, 1] - feet_vec_b[:, 1, 1])   # (N,)

    return (threshold - y_dist).clamp(min=0.0)


# Regularization Reward
def ankle_torque(env: DexEnv) -> torch.Tensor:
    """Penalize large torques on the ankle joints."""
    return torch.sum(torch.square(env.robot.data.applied_torque[:, env.ankle_joint_ids]), dim=1)

def ankle_action(env: DexEnv) -> torch.Tensor:
    """Penalize ankle joint actions."""
    return torch.sum(torch.abs(env.action[:, env.ankle_joint_ids]), dim=1)


def hip_roll_action(env: DexEnv) -> torch.Tensor:
    """Penalize hip roll joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[0], env.right_leg_ids[0]]]), dim=1)


def hip_yaw_action(env: DexEnv) -> torch.Tensor:
    """Penalize hip yaw joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[2], env.right_leg_ids[2]]]), dim=1)


def dual_contact_penalty(env: DexEnv, sensor_cfg: SceneEntityCfg, min_contact_time: float = 0.15) -> torch.Tensor:
    """
    只惩罚长时间的双足同时接触，允许短暂的双足接触（正常行走的一部分）
    min_contact_time: 超过这个时间的双足接触才会被惩罚（秒）
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    num_contacts = torch.sum(in_contact.int(), dim=1)

    # 双足同时接触
    dual_contact = (num_contacts == 2)

    # 只惩罚接触时间超过阈值的双足接触（长时间双足接触）
    # 使用最小接触时间来判断是否长时间接触
    min_contact_time_per_foot = torch.min(contact_time, dim=1)[0]
    long_dual_contact = dual_contact & (min_contact_time_per_foot > min_contact_time)

    # 只在有命令时惩罚
    has_command = (torch.abs(env.command_generator.command[:, :3]) > 0.2).any(dim=1)

    return long_dual_contact.float() * has_command.float()

def stand_still(
    env: BaseEnv, std: float = 0.05, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # Penalize motion at zero commands
    # print(self.dof_pos)
    # vel_yaw = math_utils.quat_apply_inverse(
    #     math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    # )
    # speed_xy = torch.norm(vel_yaw[:, :2], dim=1)
    # zero_flag = speed_xy < 0.1
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.05
    # return torch.sum(torch.abs(env.robot.data.joint_pos[:,:] - env.robot.data.default_joint_pos[:,:]), dim=1) * zero_flag

    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    deviation = torch.abs(angle)
    # Only penalize deviations that are larger than the allowed std tolerance.
    penalty = torch.sum(torch.clamp_min(deviation - std, 0.0), dim=1)
    return penalty * zero_flag
