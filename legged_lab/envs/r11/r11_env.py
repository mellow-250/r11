import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_apply_inverse

from legged_lab.envs.base.base_env import BaseEnv

from legged_lab.envs.r11.env_cfg.r11_env_cfg import r11EnvCfg
from rsl_rl.datasets import AMPLoaderDisplay

class r11Env(BaseEnv):
    cfg: r11EnvCfg
    def __init__(self, cfg, headless):
        super().__init__(cfg, headless)
        self.amp_loader_display = AMPLoaderDisplay(
            motion_files=self.cfg.amp_motion_files_display, device=self.device, time_between_frames=self.physics_dt
        )
        self.motion_len = self.amp_loader_display.trajectory_num_frames[0]

    def init_obs_buffer(self):
        super().init_obs_buffer()
        if self.add_noise:
            self.noise_scale_vec = self._build_actor_noise_scale_vec()

    def _build_actor_noise_scale_vec(self):
        actor_obs, _ = self.compute_current_observations()
        noise_vec = torch.zeros_like(actor_obs[0])
        noise_scales = self.cfg.noise.noise_scales

        offset = 0
        noise_vec[offset: offset + 3] = noise_scales.ang_vel * self.obs_scales.ang_vel
        offset += 3
        noise_vec[offset: offset + 3] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
        offset += 3
        offset += 3  # command
        noise_vec[offset: offset + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos
        offset += self.num_actions
        noise_vec[offset: offset + self.num_actions] = noise_scales.joint_vel * self.obs_scales.joint_vel
        offset += self.num_actions
        offset += self.num_actions  # previous action

        if offset != noise_vec.numel():
            raise RuntimeError(f"Unexpected r11 actor observation layout: parsed {offset}, got {noise_vec.numel()}.")
        return noise_vec

    def init_buffers(self):
        print("self.robot.joint_names:", self.robot.joint_names)
        for i, name in enumerate(self.robot.data.joint_names):
            print(i, name)
        super().init_buffers()

        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.ankle_joint_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_ankle_pitch_joint",
                "right_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_ankle_roll_joint",
            ],
            preserve_order=True,
        )
        self.feet_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )
        self.elbow_body_ids, _ = self.robot.find_bodies(
            name_keys=["left_elbow_pitch_link", "right_elbow_pitch_link"], preserve_order=True
        )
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
        self.left_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "left_shoulder_yaw_joint",
                "left_elbow_pitch_joint",
            ],
            preserve_order=True,
        )
        self.right_arm_ids, _ = self.robot.find_joints(
            name_keys=[
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_elbow_pitch_joint",
            ],
            preserve_order=True,
        )
        self.trunk_index, _ = self.robot.find_bodies(
            name_keys=[
                # "torso_pitch.*",
                "torso_yaw.*",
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

        joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]

        current_actor_obs = torch.cat([
            ang_vel * self.obs_scales.ang_vel,
            projected_gravity * self.obs_scales.projected_gravity,
            command * self.obs_scales.commands,
            joint_pos * self.obs_scales.joint_pos,
            joint_vel * self.obs_scales.joint_vel,
            action * self.obs_scales.actions,
        ], dim=-1)

        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5
        current_critic_obs = torch.cat([
            current_actor_obs,
            root_lin_vel * self.obs_scales.lin_vel,
            feet_contact,
        ], dim=-1)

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
        ), dim=-1)
