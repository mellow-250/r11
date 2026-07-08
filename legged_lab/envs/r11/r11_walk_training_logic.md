# r11_walk 训练任务运行逻辑说明

本文档说明下面这条指令在本项目中的运行路径、数据处理方式、AMP/PPO 训练框架，以及 symmetry 相关逻辑。

```bash
python legged_lab/scripts/train.py --task=r11_walk --headless --logger=tensorboard --num_envs=8192
```

## 1. task 注册关系

`r11_walk` 任务在 `legged_lab/envs/__init__.py` 中注册：

```python
task_registry.register("r11_walk", r11Env, r11EnvCfg(), r11AgentCfg())
```

这行代码把一个任务名绑定到三类核心对象：

- `r11Env`：环境类，定义仿真 step、观测、AMP 观测、reset、统计指标等运行逻辑。
- `r11EnvCfg()`：环境配置，定义机器人资产、地形、奖励、终止条件、命令采样、domain randomization、仿真参数等。
- `r11AgentCfg()`：训练配置，定义 runner、算法、网络、AMP 数据、symmetry、PPO 超参数、日志和 checkpoint 等。

`task_registry` 本身只是一个全局字典式注册器，位于 `legged_lab/utils/task_registry.py`。训练脚本会根据 `--task=r11_walk` 从 registry 中取回这三个对象。

## 2. train.py 的启动流程

入口文件是 `legged_lab/scripts/train.py`。

启动流程如下：

1. 解析命令行参数。

   你的命令中关键参数是：

   - `--task=r11_walk`：选择 registry 中注册的 r11 任务。
   - `--headless`：不打开可视化窗口。
   - `--logger=tensorboard`：使用 TensorBoard 写日志。
   - `--num_envs=8192`：把环境并行数量覆盖为 8192。

2. 启动 Isaac Sim/Isaac Lab app。

   ```python
   app_launcher = AppLauncher(args_cli)
   simulation_app = app_launcher.app
   ```

   这一步会初始化 Omniverse/PhysX 后端。即使是 headless，也需要启动仿真 app。

3. 导入 `legged_lab.envs`。

   ```python
   from legged_lab.envs import *
   ```

   这个导入会执行 `legged_lab/envs/__init__.py`，从而完成 `r11_walk` 的注册。

4. 根据 task 名取配置和环境类。

   ```python
   env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
   env_class = task_registry.get_task_class(env_class_name)
   ```

   对 `r11_walk` 来说：

   - `env_class = r11Env`
   - `env_cfg = r11EnvCfg()`
   - `agent_cfg = r11AgentCfg()`

5. 覆盖并行环境数量。

   ```python
   if args_cli.num_envs is not None:
       env_cfg.scene.num_envs = args_cli.num_envs
   ```

   因此你的 `--num_envs=8192` 会把默认环境数改成 8192。

6. 用 CLI 参数更新 agent 配置。

   ```python
   agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
   ```

   这里会处理 RSL-RL 相关命令行参数，例如 logger、resume、seed、device 等。

7. 创建环境。

   ```python
   env = env_class(env_cfg, args_cli.headless)
   ```

   也就是实例化：

   ```python
   env = r11Env(r11EnvCfg(), headless=True)
   ```

8. 创建 runner。

   ```python
   runner_class = eval(agent_cfg.runner_class_name)
   runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
   ```

   `r11AgentCfg.runner_class_name = "AmpOnPolicyRunner"`，所以这里创建的是 `AmpOnPolicyRunner`。

9. 开始训练。

   ```python
   runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
   ```

   `BaseAgentCfg.max_iterations = 50000`，所以默认最多训练 50000 个 learning iteration。

## 3. r11EnvCfg 的作用

`r11EnvCfg` 位于：

```text
legged_lab/envs/r11/env_cfg/r11_env_cfg.py
```

它继承自 `BaseEnvCfg`，主要配置仿真环境和任务奖励。

### 3.1 robot asset

在 `r11EnvCfg.__post_init__()` 中：

```python
self.scene.robot = SLS_R11_A2_23DOF_CFG
```

这表示当前任务使用：

```text
legged_lab/assets/r11_a2_23dof/r11_a2.py
```

中的 `SLS_R11_A2_23DOF_CFG`。这个配置最终会告诉 Isaac Lab 加载 r11_a2_23dof 的 URDF，并生成 `Articulation` 机器人对象。

训练时 `BaseEnv.__init__()` 会通过 `SceneCfg` 和 `InteractiveScene` 创建场景：

```python
scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
self.scene = InteractiveScene(scene_cfg)
self.robot = self.scene["robot"]
```

因此 `r11EnvCfg.scene.robot` 是真正决定仿真机器人资产的地方。

### 3.2 terrain

当前 r11 配置中使用 terrain generator：

```python
self.scene.terrain_type = "generator"
self.scene.terrain_generator = GRAVEL_TERRAINS_CFG
```

也就是说训练不是纯平地，而是使用 `GRAVEL_TERRAINS_CFG` 生成的地形。若改成平地，通常需要把 `terrain_type` 设为 `"plane"` 并把 `terrain_generator` 设为 `None`。

### 3.3 terminate contacts

```python
self.robot.terminate_contacts_body_names = [
    ".*torso_pitch.*",
    ".*knee_pitch.*",
    ".*shoulder_roll.*",
    ".*elbow_pitch.*",
    "pelvis",
]
```

这些 body 一旦发生非法接触，就会触发 episode reset。

终止判断在 `BaseEnv.check_termination()` 中执行：

```python
contact_forces_hist = torch.norm(net_contact_forces[:, :, self.termination_contact_cfg.body_ids], dim=-1)
illegal_contacts = torch.any(contact_forces > 1.0, dim=-1)
```

除非法接触外，还会根据姿态倾斜、高度过低、episode 超时进行 reset。

### 3.4 feet body

```python
self.robot.feet_body_names = [".*ankle_roll.*"]
```

这个配置会被 `BaseEnv.init_buffers()` 解析为 `self.feet_cfg`，用于接触检测、步态统计、部分 reward 计算。

### 3.5 domain randomization

基础配置在 `BaseEnvCfg.domain_rand` 中，r11 对其中一项做了具体 body 名补充：

```python
self.domain_rand.events.add_base_mass.params["asset_cfg"].body_names = [".*torso_pitch.*"]
```

训练中 `BaseEnv.__init__()` 创建：

```python
self.event_manager = EventManager(self.cfg.domain_rand.events, self)
```

事件执行时机包括：

- `startup`：仿真启动时执行，例如随机摩擦、随机 base mass、随机 joint 参数。
- `reset`：环境 reset 时执行，例如 reset root state、reset joint、随机 actuator gains。
- `interval`：训练过程中周期性执行，例如 push robot。

### 3.6 reward

`r11EnvCfg.reward = r11RewardCfg()`。

`r11RewardCfg` 中每一项都是 Isaac Lab 的 `RewardTermCfg`，例如：

- `track_lin_vel_xy_exp`：跟踪 x/y 线速度命令。
- `track_ang_vel_z_exp`：跟踪 yaw 角速度命令。
- `lin_vel_z_l2`：惩罚竖直方向速度。
- `energy`：惩罚能耗。
- `dof_acc_l2`：惩罚关节加速度。
- `action_rate_l2`：惩罚 action 变化过快。
- `undesired_contacts`：惩罚非脚部接触。
- `body_orientation_l2`：惩罚 torso 姿态偏差。
- `termination_penalty`：终止惩罚。
- `feet_slide_update`：惩罚脚接触地面时滑动。
- `dual_contact_penalty`：惩罚长时间双脚同时接触。
- `feet_too_near`：惩罚双脚过近。
- `feet_stumble`：惩罚绊脚。
- `dof_pos_limits`：惩罚关节接近或超出限位。
- `joint_deviation_hip` / `joint_deviation_torso`：惩罚特定关节偏离默认姿态。
- `stand_still`：低速/站立场景下约束动作。

训练时 `BaseEnv.__init__()` 创建：

```python
self.reward_manager = RewardManager(self.cfg.reward, self)
```

每个 step 后：

```python
reward_buf = self.reward_manager.compute(self.step_dt)
```

这些 reward 是任务奖励，也就是后面 AMP style reward 融合前的 task reward。

## 4. r11Env 的作用

`r11Env` 位于：

```text
legged_lab/envs/r11/r11_env.py
```

它继承 `BaseEnv`，在基础环境上增加 r11 专属逻辑。

### 4.1 初始化流程

`r11Env.__init__()` 先调用：

```python
super().__init__(cfg, headless)
```

这会完成仿真、场景、机器人、传感器、命令生成器、reward manager、event manager、buffer 的创建。

之后 r11Env 额外创建：

```python
self.amp_loader_display = AMPLoaderDisplay(...)
```                     #dou  这里没有用到，训练的数据不是用这里的

这主要用于 motion display/可视化，不是训练 AMP discriminator 的主数据源。训练 AMP 数据源由 `r11AgentCfg.amp_motion_files` 和 `AmpOnPolicyRunner` 创建。

### 4.2 action 到机器人关节控制

`r11Env.step(actions)` 中，policy 输出的 action 会经过：

```python
delayed_actions = self.action_buffer.compute(actions)
cliped_actions = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions)
processed_actions = cliped_actions * self.action_scale + self.robot.data.default_joint_pos
self.robot.set_joint_position_target(processed_actions)
```

含义是：

- policy 输出的是归一化 action。
- action 经过 delay buffer 模拟控制延迟。
- clip 后乘以 `action_scale`。
- 再加上默认关节角，变成 PD position target。

`action_scale` 来自 `BaseEnvCfg.robot.action_scale`，当前默认是 `0.25`。

### 4.3 actor observation

`r11Env.compute_current_observations()` 构造 actor obs。

单帧 actor obs 结构是：

```text
ang_vel              3
projected_gravity    3
command              3
amp_condition_onehot 6
joint_pos           23
joint_vel           23
action              23
sym_flag             1
```

总计单帧：

```text
3 + 3 + 3 + 6 + 23 + 23 + 23 + 1 = 85
```

`BaseEnvCfg.robot.actor_obs_history_length = 10`，所以最终 policy 输入是：

```text
85 * 10 = 850
```

如果你修改 history length，policy 输入维度会随之变化。

### 4.4 critic observation

critic obs 在 actor obs 基础上增加：

```text
root_lin_vel 3
feet_contact 2
```

单帧 critic obs：

```text
85 + 3 + 2 = 90
```

history length 默认也是 10，所以 critic 输入：

```text
90 * 10 = 900
```

`AmpOnPolicyRunner` 会通过 `env.get_observations()` 自动读取这两个维度，然后创建 actor-critic 网络。

### 4.5 AMP condition

r11Env 根据当前 command 给每个 env 打 AMP 条件 one-hot：

```text
0 forward walk: 0.2 < vx <= 1.4
1 backward:     vx < -0.2
2 lateral:      |vx| < 0.2 and |vy| > 0.2
3 yaw:          |vx| < 0.2 and |vy| < 0.2 and |vyaw| > 0.2
4 idle:         其他静止/小命令
5 run:          vx > 1.4
```

`walk_mask = (~cond_5_idle).float()`。

这个 mask 的作用是：静止状态不参与 AMP style reward 和 AMP discriminator 的 policy 样本训练，避免“站立数据”和“行走专家数据”互相污染。

### 4.6 sym_flag

r11Env 会生成 `sym_flag`：

```python
sym_flag[self.startup_time > 0] = 1.0
sym_flag[stand_state] = 1.0
```

含义是：

- 刚从站立切到行走的 startup 阶段，不强制做镜像对称。
- 站立状态，不强制做镜像对称。

这个 flag 会被放到 policy obs 最后一维，并由 `sym_r11_23dof_matrix.check_policy_obs_symmetry_breaking()` 使用。

### 4.7 AMP policy obs

`r11Env.get_amp_obs_for_expert_trans()` 会从当前仿真状态构造 AMP obs。

当前返回结构是：

```text
right_arm_dof_pos 4
left_arm_dof_pos  4
right_leg_dof_pos 6
left_leg_dof_pos  6
right_arm_dof_vel 4
left_arm_dof_vel  4
right_leg_dof_vel 6
left_leg_dof_vel  6
amp_condition     6
walk_mask         1
```

也就是：

```text
40 + 6 + 1 = 47
```

其中前 46 维是 discriminator 真正使用的 AMP state，最后 1 维是 `walk_mask`，用于决定该 transition 是否参与 AMP loss。

注意：训练数据 `AMPLoader` 输出的是 46 维专家 AMP state，不包含 `walk_mask`。policy 侧进入 replay buffer 时额外挂一维 mask。

## 5. r11AgentCfg 的作用

`r11AgentCfg` 位于：

```text
legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py
```

它继承 `BaseAgentCfg`，决定训练框架和超参数。

### 5.1 experiment_name

```python
experiment_name = "r11_walk"
```

训练日志路径由 `train.py` 构造：

```python
log_root_path = os.path.join("logs", agent_cfg.experiment_name)
```

因此当前日志会写到：

```text
logs/r11_walk/<时间戳>/
```

命令中 `--logger=tensorboard` 会让 runner 使用 TensorBoard 的 `SummaryWriter`。

### 5.2 runner_class_name

```python
runner_class_name = "AmpOnPolicyRunner"
```

这决定 `train.py` 创建的是 AMP 版本 runner，而不是普通 `OnPolicyRunner`。

普通 PPO 只用环境 reward；当前 AMP runner 会额外：

- 加载专家 motion 数据。
- 创建 AMP discriminator。
- 从环境中取 policy AMP transition。
- 从专家数据中采样 expert AMP transition。
- 把 discriminator 输出的 style reward 和 task reward 融合。

### 5.3 AMP 数据配置

```python
amp_loader_class = "AMPLoader"
amp_motion_files = glob.glob("legged_lab/envs/r11/datasets/r11_walk.npz")
amp_num_preload_transitions = 200000
motion_fix_wights = True
```

`AmpOnPolicyRunner.__init__()` 中会执行：

```python
amp_loader_class = eval(train_cfg["amp_loader_class"])
amp_data = amp_loader_class(
    device,
    time_between_frames=self.env.step_dt,
    preload_transitions=True,
    num_preload_transitions=train_cfg["amp_num_preload_transitions"],
    motion_files=train_cfg["amp_motion_files"],
    fix_wights=train_cfg["motion_fix_wights"],
)
```

也就是说：

- `r11_walk.npz` 是专家动作数据。
- `AMPLoader` 会读取 npz 并转换为 AMP obs。
- 预采样 200000 条 expert transition，加速 discriminator 训练。

### 5.4 AMP reward 配置

```python
amp_reward_coef = 0.3
amp_task_reward_lerp = 0.85
amp_discr_hidden_dims = [1024, 512, 256]
```

这些会传给 `Discriminator`：

```python
discriminator = Discriminator(
    amp_data.observation_dim * 2,
    train_cfg["amp_reward_coef"],
    train_cfg["amp_discr_hidden_dims"],
    device,
    train_cfg["amp_task_reward_lerp"],
)
```

关键含义：

- discriminator 输入是 `(state, next_state)` 拼接，所以输入维度是 `46 * 2 = 92`。
- hidden dims 是 `[1024, 512, 256]`。
- `amp_reward_coef` 控制 AMP style reward 强度。   #这是个系数？
- `amp_task_reward_lerp` 控制 task reward 和 style reward 的融合比例。

### 5.5 min_normalized_std

```python
min_normalized_std = [0.05] * 20
```

这个参数传入 `AMPPPO_symmetry_break`：

```python
min_std = torch.zeros(len(train_cfg["min_normalized_std"]), ...)
```

当前代码只根据长度创建了一个 20 维 tensor，通常用于限制策略标准差或动作分布相关逻辑。这里长度为 20，和 AMP joint pose size 一致，但如果要严格对应 action 维度，需要继续检查算法内部如何使用 `min_std`。

### 5.6 algorithm.class_name

`r11AgentCfg.__post_init__()` 中：

```python
self.algorithm.class_name = "AMPPPO_symmetry_break"
```

因此 `AmpOnPolicyRunner` 最后会创建：

```python
alg_class = eval(self.alg_cfg.pop("class_name"))
self.alg = AMPPPO_symmetry_break(...)
```

这就是当前 r11 任务实际使用的 PPO 算法类。

### 5.7 PPO 基础超参数

这些来自 `BaseAgentCfg`：

```python
num_steps_per_env = 24
max_iterations = 50000
policy.actor_hidden_dims = [512, 256, 128]
policy.critic_hidden_dims = [512, 256, 128]
algorithm.value_loss_coef = 1.0
algorithm.clip_param = 0.2
algorithm.entropy_coef = 0.005
algorithm.num_learning_epochs = 5
algorithm.num_mini_batches = 4
algorithm.learning_rate = 1e-3
algorithm.schedule = "adaptive"
algorithm.gamma = 0.99
algorithm.lam = 0.95
algorithm.desired_kl = 0.01
```

在你的命令中 `num_envs=8192`，每次 rollout 收集：

```text
8192 envs * 24 steps = 196608 transitions
```

然后这些数据会被切成 mini-batch，跑多个 epoch 更新 policy、critic、discriminator。

## 6. AMPLoader 如何处理 npz 数据

`AMPLoader` 位于：

```text
rsl_rl/rsl_rl/datasets/motion_loader.py
```

当前 r11 使用：

```text
legged_lab/envs/r11/datasets/r11_walk.npz
```

### 6.1 npz 需要的关键字段

训练主要需要：

```text
fps
dof_pos
dof_vel
```

如果没有 `dof_pos/dof_vel`，当前代码会兼容旧字段：

```text
joint_pos
joint_vel
```

可选字段：

```text
endpoint_pos_BCS
root_pos
root_rot
root_lin_vel
```

这些主要进入 `traj_full`，当前 discriminator AMP 输入实际只取前 46 维。

### 6.2 23dof / 29dof 切片

`AMPLoader._amp_joint_slices(num_dof)` 支持两种布局：

23dof：

```text
left_leg   0:6
right_leg  6:12
left_arm  15:19
right_arm 19:23
```

29dof：

```text
left_leg   0:6
right_leg  6:12
left_arm  15:19
right_arm 22:26
```

这保证 23dof r11 数据和旧 29dof 文件都能生成同样结构的 AMP obs：

```text
right_arm_pos 4
left_arm_pos  4
right_leg_pos 6
left_leg_pos  6
right_arm_vel 4
left_arm_vel  4
right_leg_vel 6
left_leg_vel  6
condition     6
```

总维度：

```text
40 + 6 = 46
```

### 6.3 condition 从文件名解析

npz 文件会通过 `_parse_condition_onehot_from_filename()` 从文件名推断 motion 类型。

例如 `r11_walk.npz` 一般会被识别为 forward/walk 类，最终得到 6 维 condition one-hot。

训练中专家数据的 condition 会和 policy 当前 command 生成的 condition 对齐。这样 discriminator 学到的是“在当前运动类别条件下，policy transition 是否像专家”。

### 6.4 预加载 expert transition

`r11AgentCfg.amp_num_preload_transitions = 200000`。

`AMPLoader` 初始化时会执行：

```python
traj_idxs = self.weighted_traj_idx_sample_batch(num_preload_transitions)
times = self.traj_time_sample_batch(traj_idxs)
self.preloaded_s = self.get_full_frame_at_time_batch(traj_idxs, times)
self.preloaded_s_next = self.get_full_frame_at_time_batch(traj_idxs, times + self.time_between_frames)
```

后续每次训练 discriminator 时，直接从 `preloaded_s/preloaded_s_next` 中采样 expert batch。

## 7. AMP + PPO 训练框架

当前训练由 `AmpOnPolicyRunner` 和 `AMPPPO_symmetry_break` 共同完成。

### 7.1 runner 初始化

`AmpOnPolicyRunner.__init__()` 做了几件事：

1. 调用 `env.get_observations()` 获取 actor/critic obs 维度。
2. 创建 `ActorCritic` 网络。
3. 创建 `AMPLoader` 加载专家数据。
4. 创建 `Discriminator`。
5. 创建 `AMPPPO_symmetry_break` 算法对象。
6. 初始化 rollout storage。

### 7.2 rollout 阶段

每个 iteration 内部执行 `num_steps_per_env=24` 步：

```python
actions = self.alg.act(obs, privileged_obs, amp_obs)
obs, rewards, dones, infos = self.env.step(actions)
next_amp_obs = self.env.get_amp_obs_for_expert_trans()
rewards, d_score, style_reward, task_reward = self.alg.discriminator.predict_amp_reward(...)
self.alg.process_env_step(rewards, dones, infos, next_amp_obs_with_term)
```

这里的 reward 已经不是单纯环境 reward，而是融合后的 reward：

- task reward：来自 `RewardManager`。
- style reward：来自 AMP discriminator。

### 7.3 policy AMP transition

`env.get_amp_obs_for_expert_trans()` 返回 policy 当前状态的 AMP obs，最后一维带 `walk_mask`。

在 `AMPPPO_symmetry_break.process_env_step()` 中：

```python
self.amp_storage.insert(self.amp_transition.observations, amp_obs)
```

这里进入 replay buffer 的 policy AMP transition 是：

```text
[46维 AMP state, 1维 walk_mask]
```

### 7.4 update 阶段

rollout 收集完后：

```python
self.alg.compute_returns(privileged_obs)
loss_dict = self.alg.update()
```

`AMPPPO_symmetry_break.update()` 同时更新三部分：

1. PPO actor surrogate loss。
2. critic value loss。
3. AMP discriminator loss。

最终 loss 结构大致是：

```text
loss = PPO surrogate
     + value_loss_coef * value_loss
     - entropy_coef * entropy
     + amp_loss
     + amp_grad_penalty
     + optional symmetry mirror loss
```

当前 `r11AgentCfg` 中 `use_mirror_loss=False`，所以 symmetry mirror loss 不加进总 loss；但 `use_data_augmentation=True`，会使用镜像数据增强。

### 7.5 AMP discriminator loss

update 中会分别采样：

- `sample_amp_policy`：policy rollout 产生的 AMP transition。
- `sample_amp_expert`：专家 motion 数据采样出的 AMP transition。

然后：

```python
policy_d = discriminator([policy_state, policy_next_state])
expert_d = discriminator([expert_state, expert_next_state])
```

标签是：

```text
expert -> +1
policy -> -1
```

当前代码使用 `walk_mask` 处理 policy 样本：

```python
amp_mask = policy_state_all[:, -1]
policy_state = policy_state_all[:, :-1]
```

如果某些 policy 样本是 idle，则 `walk_mask=0`，它们不会参与 AMP policy loss。这样可以让静止状态主要由任务 reward 管，而不是强迫它模仿行走专家。

## 8. symmetry 逻辑

当前 symmetry 配置在 `r11AgentCfg.__post_init__()` 中：

```python
self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
    use_data_augmentation=True,
    use_mirror_loss=False,
    mirror_loss_coeff=1.0,
    symmetry_class="sym_r11_23dof_matrix",
)
```

含义：

- `use_data_augmentation=True`：训练 batch 会拼接原始样本和镜像样本。
- `use_mirror_loss=False`：不额外加入 policy mirror consistency loss。
- `symmetry_class="sym_r11_23dof_matrix"`：使用 r11 23dof 的镜像矩阵类。

### 8.1 symmetry class 如何被加载

在 `AMPPPO_symmetry_break.__init__()` 中：

```python
symmetry_class = eval(symmetry_cfg["symmetry_class"])
self.symmetry_class = symmetry_class(self.device)
symmetry_cfg["data_augmentation_func"] = self.symmetry_class.data_augmentation
```

`sym_r11_23dof_matrix` 从 `rsl_rl.utils.symmetry` 中导入，实际文件是：

```text
rsl_rl/rsl_rl/utils/symmetry/sym_r11_23dof_matrix.py
```

### 8.2 镜像矩阵的来源

`sym_r11_23dof_matrix` 使用：

```text
rsl_rl/rsl_rl/utils/symmetry/mirror_info.py
```

中的：

```python
mirrored_indices
negative_flag
```

来构造 dof/action 的镜像矩阵。

基本规则是：

- 左右腿、左右臂互换。
- 横向相关自由度取负，例如 hip roll、hip yaw、ankle roll、shoulder roll、shoulder yaw、torso yaw/roll 等。
- x/z 方向或 pitch 类关节通常不取负，只交换左右。

注意：`mirror_info.py` 中的名字主要用于构造 index 映射，真正训练时矩阵按 index 作用在 obs/action 上。因此它的顺序必须和 policy obs/action 中 23 个 dof 的顺序一致。如果机器人关节顺序变化，symmetry 的 index 映射也必须同步检查。

### 8.3 policy obs 镜像

r11 单帧 policy obs 为：

```text
ang_vel, projected_gravity, command, amp_condition, joint_pos, joint_vel, action, sym_flag
```

`sym_r11_23dof_matrix` 对各项的镜像规则是：

- `ang_vel`: `[-wx, wy, -wz]`
- `projected_gravity`: `[gx, -gy, gz]`
- `command`: `[vx, -vy, -wz]`
- `amp_condition`: 保持不变
- `joint_pos`: 按左右关节矩阵交换/取负
- `joint_vel`: 按左右关节矩阵交换/取负
- `action`: 按左右关节矩阵交换/取负
- `sym_flag`: 用于判断是否跳过 symmetry

由于 obs 是 history 形式，代码会先 reshape：

```python
obs.reshape(batch, history_length, single_obs_dim)
```

然后每一帧乘镜像矩阵，再 flatten 回 `[batch, history * single_obs_dim]`。

### 8.4 critic obs 镜像

critic obs 在 policy obs 基础上多了：

```text
root_lin_vel
feet_contact
```

镜像规则：

- `root_lin_vel`: `[vx, -vy, vz]`
- `feet_contact`: 左右脚交换

### 8.5 action 镜像

action 是 23 维关节 action，使用同一个 dof 镜像矩阵：

```python
mirrored_action = action @ self.dof_mirror_matrix
```

这要求 action 维度和机器人关节控制顺序严格一致。

### 8.6 rollout 中的 symmetry break

`AMPPPO_symmetry_break.act()` 里有一个特殊逻辑：

```python
obs_m = self.symmetry_class.mirror_obs_history(...)
sep = torch.ones(obs.shape[0], device=self.device, dtype=bool)
sep[obs.shape[0] // 2:] = False
obs_blend = torch.where(sep, obs, obs_m)
actions_blend = self.policy.act(obs_blend.clone()).detach()
actions_blend_m = self.symmetry_class.mirror_action(actions_blend)
actions_out = torch.where(sep, actions_blend, actions_blend_m)
```

含义是：

- 前一半 env 使用原始 obs 走 policy。
- 后一半 env 使用镜像 obs 走 policy。
- 对后一半 env，再把 action 镜像回原机器人坐标。

这样可以让同一个 policy 同时经历原始和镜像后的状态分布。

### 8.7 update 中的数据增强

在 `AMPPPO_symmetry_break.update()` 中，如果：

```python
use_data_augmentation=True
```

则会对 mini-batch 做：

```python
obs_batch, actions_batch = data_augmentation_func(...)
critic_obs_batch, _ = data_augmentation_func(...)
```

这会把 batch 从：

```text
original samples
```

扩展为：

```text
original samples + mirrored samples
```

PPO loss 会在增强后的 batch 上计算。

### 8.8 sym_flag 如何跳过不适合镜像的样本

`r11Env` 在站立和 startup 时把 `sym_flag` 设为 1。

`sym_r11_23dof_matrix.check_policy_obs_symmetry_breaking()` 会检查 history 中是否存在非零 `sym_flag`：

```python
return torch.any(sym_flag != 0, dim=-1)
```

如果某个样本被标记为 symmetry breaking，update 时会把它的镜像样本替换回原样本：

```python
obs_batch[original_batch_size + symmetry_break_ids] = obs_batch[symmetry_break_ids]
actions_batch[original_batch_size + symmetry_break_ids] = actions_batch[symmetry_break_ids]
```

这样做的目的：

- 站立动作不强行左右镜像。
- 起步阶段不强行左右镜像。
- 避免 symmetry 在非周期、非对称阶段引入错误监督。

## 9. 一次训练 iteration 的完整链路

以你的命令为例，一次 iteration 大致是：

1. 8192 个 env 并行运行。
2. 每个 env rollout 24 步。
3. 每步 policy 根据 actor obs 输出 23 维 action。
4. env 把 action 转为关节位置目标，推进 PhysX。
5. env 计算 task reward、done、next obs。
6. env 生成 policy AMP transition，附带 condition 和 walk_mask。
7. discriminator 根据 policy/expert transition 给 style reward。
8. runner 把 task reward 和 style reward 融合。
9. rollout 完成后计算 GAE/returns。
10. update 阶段执行 PPO actor/critic 更新。
11. 同时训练 AMP discriminator。
12. 若开启 symmetry data augmentation，则 PPO batch 额外加入镜像样本。
13. 写入 TensorBoard 日志和按间隔保存 checkpoint。

## 10. 关键维度总结

当前 r11 23dof 任务的关键维度：

```text
num_envs:        8192
num_actions:     23
single actor obs: 85
actor history:   10
actor input:     850
single critic obs: 90
critic history:   10
critic input:     900
AMP expert obs:   46
AMP policy obs:   47 = 46 + walk_mask
discriminator input: 92 = 46 * 2
rollout per iteration: 8192 * 24 = 196608 transitions
```

## 11. 排查和修改时最重要的对齐关系

这个任务里最容易出错的是几个顺序必须一致：

1. robot joint order

   policy obs 中的 `joint_pos/joint_vel/action` 使用 `robot.data.joint_pos` 的原始顺序。symmetry 的 dof mirror matrix 必须匹配这个顺序。

2. AMP obs order

   `r11Env.get_amp_obs_for_expert_trans()` 和 `AMPLoader` 必须输出同样的 46 维结构：

   ```text
   right_arm, left_arm, right_leg, left_leg, right_arm_vel, left_arm_vel, right_leg_vel, left_leg_vel, condition
   ```

3. condition order

   env 运行时 command 生成的 6 维 condition，必须和 motion 文件名解析出的 6 维 condition 含义一致。

4. walk_mask

   policy AMP obs 最后一维是 mask，不属于 discriminator state 本体。expert AMP obs 不带 mask。

5. symmetry skip flag

   policy obs 最后一维 `sym_flag` 用来控制站立/startup 是否跳过镜像增强。修改 obs 结构时，必须同步修改 `sym_r11_23dof_matrix` 的 obs terms。

只要这几组顺序保持一致，`r11_walk` 的训练主链路就是稳定的：环境产生 task reward 和 policy transition，AMPLoader 提供 expert transition，Discriminator 提供 style reward，AMPPPO_symmetry_break 用 PPO + AMP + symmetry augmentation 更新策略。
