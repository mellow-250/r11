from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # save nominal value for export
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)  # for optimization purposes
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        # update the offset in action since it is not updated automatically
        asset.data.default_joint_pos[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """Randomize the center of mass (CoM) of rigid bodies by adding a random value sampled from the given ranges.

    .. note::
        This function uses CPU tensors to assign the CoM. It is recommended to use this function
        only during the initialization of the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    # resolve body indices
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    # sample random CoM values
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    # get the current com of the bodies (num_assets, num_bodies)
    coms = asset.root_physx_view.get_coms().clone()

    # Randomize the com in range
    coms[:, body_ids, :3] += rand_samples

    # Set the new coms
    asset.root_physx_view.set_coms(coms, env_ids)


def randomize_actuator_torque_multiplier(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    torque_multiplier_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "scale",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize the torque multipliers of the actuators.
    
    This function randomizes the torque_multipliers attribute in the asset's data,
    which is used to model variations in actuator efficiency due to aging, temperature, etc.
    
    Args:
        env: The environment.
        env_ids: The environment indices. If None, all environments are randomized.
        asset_cfg: The asset configuration.
        torque_multiplier_distribution_params: The distribution parameters for the torque multiplier.
        operation: The operation to apply (add, scale, abs).
        distribution: The distribution to sample from (uniform, log_uniform, gaussian).
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # resolve joint indices
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    # ensure torque_multipliers exists in asset data
    if not hasattr(asset.data, "torque_multipliers"):
        # Initialize with ones if not present
        num_joints = asset.num_joints
        asset.data.torque_multipliers = torch.ones(
            (env.scene.num_envs, num_joints), dtype=torch.float32, device=asset.device
        )

    if torque_multiplier_distribution_params is not None:
        multipliers = asset.data.torque_multipliers.to(asset.device).clone()
        multipliers = _randomize_prop_by_op(
            multipliers,
            torque_multiplier_distribution_params,
            env_ids,
            joint_ids,
            operation=operation,
            distribution=distribution,
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.torque_multipliers[env_ids, joint_ids] = multipliers


def randomize_rigid_object_position(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    position_range: dict[str, tuple[float, float]],
    operation: Literal["add", "scale", "abs"] = "abs",
):
    """随机化刚体对象的位置(例如椅子高度)
    
    Args:
        env: 环境实例
        env_ids: 要随机化的环境ID,如果为None则随机化所有环境
        asset_cfg: 资产配置(例如椅子)
        position_range: 位置随机化范围字典,键为'x', 'y', 'z',值为(min, max)元组
        operation: 操作类型
            - "add": 在当前位置基础上添加随机值
            - "abs": 直接设置为随机值(推荐用于固定物体)
    
    Example:
        # 随机化椅子Z轴高度在0.3-0.5m之间
        position_range = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.3, 0.5)}
    """
    from isaaclab.assets import RigidObject
    
    # 获取资产对象
    asset: RigidObject = env.scene[asset_cfg.name]
    
    # 如果env_ids为None,则应用到所有环境
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    
    # 获取当前位置
    current_pos = asset.data.root_state_w[env_ids, :3].clone()
    
    # 为每个轴生成随机值
    new_pos = current_pos.clone()
    for axis_idx, axis_name in enumerate(['x', 'y', 'z']):
        if axis_name in position_range:
            min_val, max_val = position_range[axis_name]
            # 生成均匀分布的随机值
            random_vals = torch.rand(len(env_ids), device=env.device) * (max_val - min_val) + min_val
            
            if operation == "add":
                new_pos[:, axis_idx] += random_vals
            elif operation == "abs":
                new_pos[:, axis_idx] = random_vals
            # "scale" 操作对位置意义不大,不实现
    
    # 考虑环境原点偏移
    new_pos += env.scene.env_origins[env_ids]
    
    # 更新位置 - 保持旋转和速度不变,只改变位置
    root_state = asset.data.root_state_w[env_ids].clone()
    root_state[:, :3] = new_pos
    asset.write_root_state_to_sim(root_state, env_ids=env_ids)
