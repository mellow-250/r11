import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_apply_inverse

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.Dex.env_cfg.dex_env_cfg import DexEnvCfg
from rsl_rl.datasets import AMPLoaderDisplay

class DexEnv(BaseEnv):
    cfg: DexEnvCfg
    def __init__(self, cfg, headless):
        super().__init__(cfg, headless)
        self.amp_loader_display = AMPLoaderDisplay(
            motion_files=self.cfg.amp_motion_files_display, device=self.device, time_between_frames=self.physics_dt
        )
        self.motion_len = self.amp_loader_display.trajectory_num_frames[0]

    def init_obs_buffer(self):
        # sym break source
        self.original_sym_flag = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.walk_mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.amp_condition_onehot = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float32)

        # 记录起步(站立到行走)的时间
        self.last_stand_state = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.startup_time = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        super().init_obs_buffer()

    def init_buffers(self):
        print("self.robot.joint_names:", self.robot.joint_names)
        for i, name in enumerate(self.robot.data.joint_names):
            print(i, name)
        super().init_buffers()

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
        self.elbow_body_ids, _ = self.robot.find_bodies(
            name_keys=["elbow_pitch_l_link", "elbow_pitch_r_link"], preserve_order=True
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
        self.left_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "shoulder_pitch_l_joint",
                "shoulder_roll_l_joint",
                "shoulder_yaw_l_joint",
                "elbow_pitch_l_joint",
            ],
            preserve_order=True,
        )
        self.right_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "shoulder_pitch_r_joint",
                "shoulder_roll_r_joint",
                "shoulder_yaw_r_joint",
                "elbow_pitch_r_joint",
            ],
            preserve_order=True,
        )
        self.trunk_index, _ = self.robot.find_bodies(
            name_keys=[
                "waist_pitch.*",
                # "waist_yaw.*",
            ],
            preserve_order=True,
        )
        self.trunk_index = self.trunk_index[0]  # list -> int

        self.left_arm_local_vec = torch.tensor([0.0, 0.0, -0.26], device=self.device).repeat((self.num_envs, 1))
        self.right_arm_local_vec = torch.tensor([0.0, 0.0, -0.26], device=self.device).repeat((self.num_envs, 1))

    def compute_current_observations(self):
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b
        projected_gravity = robot.data.projected_gravity_b
        command = self.command_generator.command

        vx = command[:, 0]
        vy = command[:, 1]
        vyaw = command[:, 2]
        v_thresh = 0.2
        w_thresh = 0.2
        run_thresh = 1.4

        abs_vx = torch.abs(vx)
        abs_vy = torch.abs(vy)
        abs_vyaw = torch.abs(vyaw)

        # 条件类别优先级（按用户要求）：
        # 1) 0.2 < vx <= 1.0
        # 2) vx < -0.2
        # 3) |vx| < 0.2 and |vy| > 0.2   (若同时满足 |vyaw| > 0.2，优先归为平移)
        # 4) |vx| < 0.2 and |vy| < 0.2 and |vyaw| > 0.2
        # 5) 其余（含三者都小）=> 不计算 AMP
        # 6) vx > 1.0（向前跑）
        cond_6_run = vx > run_thresh
        cond_1_fwd = (vx > v_thresh) & (~cond_6_run)
        cond_2_bwd = vx < -v_thresh
        cond_3_lat = (abs_vx < v_thresh) & (abs_vy > v_thresh)
        cond_4_yaw = (abs_vx < v_thresh) & (abs_vy < v_thresh) & (abs_vyaw > w_thresh)
        cond_5_idle = ~(cond_1_fwd | cond_2_bwd | cond_3_lat | cond_4_yaw | cond_6_run)

        amp_condition_onehot = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float32)
        amp_condition_onehot[:, 0] = cond_1_fwd.float()
        amp_condition_onehot[:, 1] = cond_2_bwd.float()
        amp_condition_onehot[:, 2] = cond_3_lat.float()
        amp_condition_onehot[:, 3] = cond_4_yaw.float()
        amp_condition_onehot[:, 4] = cond_5_idle.float()
        amp_condition_onehot[:, 5] = cond_6_run.float()

        walk_mask = (~cond_5_idle).float()  # 第5类（静止）不计算 AMP

        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]

        sym_flag = self.original_sym_flag.clone()
        stand_state = command.norm(dim=-1) < 0.1
        startup = (~stand_state & self.last_stand_state) | (self.startup_time > 0)
        self.startup_time[startup] += self.step_dt
        startup_finish = self.startup_time > 1.5
        self.startup_time[startup_finish] = 0
        self.last_stand_state[:] = stand_state
        sym_flag[self.startup_time > 0] = 1.0  # startup时标注一个非零值 表示不要镜像
        sym_flag[stand_state] = 1.0  # 站立的时候也不要镜像

        current_actor_obs = torch.cat([
            ang_vel * self.obs_scales.ang_vel,
            projected_gravity * self.obs_scales.projected_gravity,
            command * self.obs_scales.commands,
            amp_condition_onehot,
            joint_pos * self.obs_scales.joint_pos,
            joint_vel * self.obs_scales.joint_vel,
            action * self.obs_scales.actions,
            sym_flag[:, None],
        ], dim=-1)

        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5
        current_critic_obs = torch.cat([
            current_actor_obs,
            root_lin_vel * self.obs_scales.lin_vel,
            feet_contact,
        ], dim=-1)

        self.walk_mask = walk_mask
        self.amp_condition_onehot = amp_condition_onehot

        return current_actor_obs, current_critic_obs

    def step(self, actions: torch.Tensor):

        delayed_actions = self.action_buffer.compute(actions)
        self.action = delayed_actions

        cliped_actions = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)
        processed_actions = cliped_actions * self.action_scale + self.robot.data.default_joint_pos

        for _ in range(self.cfg.sim.decimation):
            self.sim_step_counter += 1
            self.robot.set_joint_position_target(processed_actions)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

        if not self.headless:
            self.sim.render()

        self.episode_length_buf += 1
        self.command_generator.compute(self.step_dt)
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.reset_buf, self.time_out_buf = self.check_termination()
        reward_buf = self.reward_manager.compute(self.step_dt)
        self.reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset(self.reset_env_ids)
        self.compute_metric()

        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}

        return actor_obs, reward_buf, self.reset_buf, self.extras

    def reset(self, env_ids):
        super().reset(env_ids)
        self.last_stand_state[env_ids] = True

    def fill_extras(self, env_ids):
        super().fill_extras(env_ids)

        trunk_quat = self.robot.data.body_quat_w[:, self.trunk_index]
        # trunk_lin_vel = quat_apply_inverse(trunk_quat, self.robot.data.body_lin_vel_w[:, self.trunk_index])
        trunk_ang_vel = quat_apply_inverse(trunk_quat, self.robot.data.body_ang_vel_w[:, self.trunk_index])
        trunk_projected_gravity = quat_apply_inverse(trunk_quat, self.robot.data.GRAVITY_VEC_W)
        trunk_angle_rad = torch.asin(trunk_projected_gravity[:, :2].norm(dim=-1).clip(min=-1, max=1))
        trunk_angle_deg = torch.rad2deg(trunk_angle_rad)  # 0=正常站立 180=倒立
        self.extras["log"]["metric/trunk_angle"] = trunk_angle_deg.mean()
        self.extras["log"]["metric/trunk_roll_vel"] = trunk_ang_vel[:, 0].abs().mean()
        self.extras["log"]["metric/trunk_pitch_vel"] = trunk_ang_vel[:, 1].abs().mean()

    def get_amp_obs_for_expert_trans(self):
        """Gets amp obs from policy"""
        left_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[0], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[0], 3:7], self.left_arm_local_vec)
        )
        right_hand_pos = (
            self.robot.data.body_state_w[:, self.elbow_body_ids[1], :3]
            - self.robot.data.root_state_w[:, 0:3]
            + quat_apply(self.robot.data.body_state_w[:, self.elbow_body_ids[1], 3:7], self.right_arm_local_vec)
        )
        left_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), left_hand_pos)
        right_hand_pos = quat_apply(quat_conjugate(self.robot.data.root_state_w[:, 3:7]), right_hand_pos)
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
        self.left_arm_dof_pos = self.robot.data.joint_pos[:, self.left_arm_ids]
        self.right_arm_dof_pos = self.robot.data.joint_pos[:, self.right_arm_ids]
        self.left_arm_dof_vel = self.robot.data.joint_vel[:, self.left_arm_ids]
        self.right_arm_dof_vel = self.robot.data.joint_vel[:, self.right_arm_ids]
        return torch.cat((
            self.right_arm_dof_pos,
            self.left_arm_dof_pos,
            self.right_leg_dof_pos,
            self.left_leg_dof_pos,
            self.right_arm_dof_vel,
            self.left_arm_dof_vel,
            self.right_leg_dof_vel,
            self.left_leg_dof_vel,
            # left_hand_pos,
            # right_hand_pos,
            # left_foot_pos,
            # right_foot_pos,
            self.amp_condition_onehot,
            self.walk_mask.unsqueeze(-1),
        ), dim=-1)
