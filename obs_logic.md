# r11_walk 观测逻辑整理

本文档只解释当前项目中 `r11_walk` 任务的观测定义和实现位置，方便后续修改观测时快速定位。本文不涉及代码修改。

## 1. 任务入口

`r11_walk` 在 `legged_lab/envs/__init__.py` 中注册：

```python
task_registry.register("r11_walk", r11Env, r11EnvCfg(), r11AgentCfg())
```

所以训练命令：

```bash
python legged_lab/scripts/train.py --task=r11_walk --headless --logger=tensorboard --num_envs=8192
```

会使用：

- 环境类：`legged_lab/envs/r11/r11_env.py` 中的 `r11Env`
- 环境配置：`legged_lab/envs/r11/env_cfg/r11_env_cfg.py` 中的 `r11EnvCfg`
- 训练配置：`legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py` 中的 `r11AgentCfg`

观测主要由 `BaseEnv` 提供框架，由 `r11Env` 覆盖具体内容。

## 2. 当前有三套观测

`r11_walk` 中容易混乱，是因为同时存在三套观测：

1. actor observation

   策略网络输入，用来输出动作。

2. critic observation

   critic/value 网络输入，用来估计 value。它比 actor 多一些 privileged 信息。

3. AMP observation

   判别器 discriminator 使用的运动模仿观测，不是 actor 直接输入。

这三套观测不是一回事。修改时必须先判断你要改哪一套。

## 3. BaseEnv 的通用观测框架

文件：

```text
legged_lab/envs/base/base_env.py
```

### 3.1 初始化 buffer

`BaseEnv.init_buffers()` 中会设置：

```python
self.num_actions = self.robot.data.default_joint_pos.shape[1]
self.obs_scales = self.cfg.normalization.obs_scales
self.add_noise = self.cfg.noise.add_noise
self.init_obs_buffer()
```

然后 `BaseEnv.init_obs_buffer()` 创建两个历史 buffer：

```python
self.actor_obs_buffer = CircularBuffer(
    max_len=self.cfg.robot.actor_obs_history_length,
    batch_size=self.num_envs,
    device=self.device,
)
self.critic_obs_buffer = CircularBuffer(
    max_len=self.cfg.robot.critic_obs_history_length,
    batch_size=self.num_envs,
    device=self.device,
)
```

默认配置在 `legged_lab/envs/base/base_env_config.py`：

```python
actor_obs_history_length = 10
critic_obs_history_length = 10
```

因此最终进入网络的 observation 不是单帧，而是最近 10 帧拼接。

### 3.2 BaseEnv 默认单帧 actor obs

`BaseEnv.compute_current_observations()` 默认 actor obs 是：

```text
root_ang_vel_b             3
projected_gravity_b        3
command                    3
joint_pos - default_pos    num_actions
joint_vel - default_vel    num_actions
previous_action            num_actions
```

如果是 23 dof，则默认单帧维度：

```text
3 + 3 + 3 + 23 + 23 + 23 = 78
```

但 `r11_walk` 不直接用这个默认版本，因为 `r11Env` 覆盖了 `compute_current_observations()`。

### 3.3 BaseEnv 默认单帧 critic obs

BaseEnv critic 在 actor obs 基础上增加：

```text
root_lin_vel_b     3
feet_contact       2
```

所以默认 23 dof critic 单帧是：

```text
78 + 3 + 2 = 83
```

同样，`r11_walk` 使用的是 `r11Env` 覆盖后的版本。

## 4. r11Env 的 actor observation

文件：

```text
legged_lab/envs/r11/r11_env.py
```

`r11Env.compute_current_observations()` 覆盖了 BaseEnv 的默认观测。

当前 r11 单帧 actor obs 为：

```python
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
```

展开如下。

## 5. r11 actor obs 单帧内容

### 5.1 `ang_vel`

来源：

```python
ang_vel = robot.data.root_ang_vel_b
```

含义：base/root 在机体坐标系下的角速度。

维度：

```text
3
```

用途：告诉策略身体当前的 roll/pitch/yaw 旋转趋势。

### 5.2 `projected_gravity`

来源：

```python
projected_gravity = robot.data.projected_gravity_b
```

含义：世界重力方向投影到机体坐标系后的向量。

维度：

```text
3
```

用途：给策略提供身体姿态信息，尤其是倾斜程度。它是 legged locomotion 中很常见的姿态观测。

### 5.3 `command`

来源：

```python
command = self.command_generator.command
```

维度：

```text
3
```

通常含义：

```text
vx, vy, yaw_rate
```

这些 command 由 `UniformVelocityCommand` 生成，范围在 `BaseEnvCfg.commands.ranges` 中配置：

```python
lin_vel_x=(-0.5, 1.2)
lin_vel_y=(-0.8, 0.8)
ang_vel_z=(-0.8, 0.8)
```

用途：告诉策略当前要走多快、往哪个方向走、是否转向。

### 5.4 `amp_condition_onehot`

来源：

```python
amp_condition_onehot = torch.zeros(self.num_envs, 6)
```

它由当前 command 分类得到：

```text
index 0: forward
index 1: backward
index 2: lateral / translate
index 3: yaw / rotate
index 4: idle
index 5: run
```

当前分类逻辑：

```python
cond_6_run = vx > run_thresh
cond_1_fwd = (vx > v_thresh) & (~cond_6_run)
cond_2_bwd = vx < -v_thresh
cond_3_lat = (abs_vx < v_thresh) & (abs_vy > v_thresh)
cond_4_yaw = (abs_vx < v_thresh) & (abs_vy < v_thresh) & (abs_vyaw > w_thresh)
cond_5_idle = ~(cond_1_fwd | cond_2_bwd | cond_3_lat | cond_4_yaw | cond_6_run)
```

维度：

```text
6
```

用途：

- actor 知道当前命令属于哪类动作；
- AMP 判别器也使用相同 condition，让专家 motion 与当前 command 类型对齐；
- 对称逻辑中该字段保持不变。

注意：`amp_condition_onehot` 虽然名字里有 AMP，但它当前也被放进 actor obs。

### 5.5 `joint_pos`

来源：

```python
joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
```

维度：

```text
num_actions = 23
```

含义：当前关节位置相对默认姿态的偏移。

用途：策略需要知道当前姿态，才能决定下一步动作。

### 5.6 `joint_vel`

来源：

```python
joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
```

维度：

```text
23
```

含义：当前关节速度。

用途：提供动态状态，帮助策略抑制抖动、控制摆腿和摆臂。

### 5.7 `action`

来源：

```python
action = self.action_buffer._circular_buffer.buffer[:, -1, :]
```

维度：

```text
23
```

含义：上一帧实际进入 action buffer 的动作。

用途：

- 给策略动作历史；
- 帮助策略形成平滑控制；
- 与 action delay 机制配合。

### 5.8 `sym_flag`

来源：

```python
sym_flag = self.original_sym_flag.clone()
```

维度：

```text
1
```

当前逻辑：

```python
stand_state = command.norm(dim=-1) < 0.1
startup = (~stand_state & self.last_stand_state) | (self.startup_time > 0)
self.startup_time[startup] += self.step_dt
sym_flag[self.startup_time > 0] = 1.0
sym_flag[stand_state] = 1.0
```

含义：

- `sym_flag=0`：可以正常参与镜像/对称增强。
- `sym_flag=1`：当前状态不要强制镜像，例如站立或起步阶段。

用途：

`AMPPPO_symmetry_break` 会用它判断哪些样本跳过 symmetry mirror 处理。

## 6. r11 actor obs 维度

当前 23 dof 下，单帧 actor obs 维度为：

```text
ang_vel                 3
projected_gravity       3
command                 3
amp_condition_onehot    6
joint_pos              23
joint_vel              23
previous_action        23
sym_flag                1
--------------------------------
single actor obs       85
```

默认 history 长度：

```text
actor_obs_history_length = 10
```

所以最终送入 actor policy 的维度为：

```text
85 * 10 = 850
```

如果你修改了 actor 单帧 obs 内容，最终 actor 网络输入维度会跟着变。

## 7. r11 critic observation

`r11Env.compute_current_observations()` 中 critic obs 是：

```python
current_critic_obs = torch.cat([
    current_actor_obs,
    root_lin_vel * self.obs_scales.lin_vel,
    feet_contact,
], dim=-1)
```

### 7.1 `root_lin_vel`

来源：

```python
root_lin_vel = robot.data.root_lin_vel_b
```

维度：

```text
3
```

含义：base/root 在机体坐标系下的线速度。

为什么只给 critic？

很多 locomotion 任务会把线速度当 privileged observation 给 critic，而 actor 不直接看。这样训练更稳定，同时避免部署时 actor 依赖不一定可直接获得的速度估计。

### 7.2 `feet_contact`

来源：

```python
feet_contact = torch.max(
    torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1),
    dim=1
)[0] > 0.5
```

其中 `self.feet_cfg.body_ids` 由 `r11EnvCfg` 设置：

```python
self.robot.feet_body_names = [".*ankle_roll.*"]
```

维度：

```text
2
```

含义：左右脚是否接触地面。

为什么给 critic？

接触状态对 value 估计很有帮助，但部署 actor 不一定需要或不一定能可靠获得，所以这里只作为 critic privileged 信息。

## 8. r11 critic obs 维度

单帧 critic obs：

```text
actor obs          85
root_lin_vel        3
feet_contact        2
----------------------
single critic obs  90
```

默认 history 长度：

```text
critic_obs_history_length = 10
```

最终 critic 输入维度：

```text
90 * 10 = 900
```

训练 runner 会通过 `extras["observations"]["critic"]` 取 critic obs。

## 9. history buffer 是怎么拼接的

`BaseEnv.compute_observations()` 做了三件事：

```python
current_actor_obs, current_critic_obs = self.compute_current_observations()
```

如果启用噪声：

```python
current_actor_obs += noise
```

写入历史 buffer：

```python
self.actor_obs_buffer.append(current_actor_obs)
self.critic_obs_buffer.append(current_critic_obs)
```

拉平成网络输入：

```python
actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
```

所以 actor/critic 网络看到的是最近 N 帧直接拼接，不是 RNN，也不是卷积。

当前 `r11_walk` 默认是：

```text
actor:  [frame_0, frame_1, ..., frame_9] -> 850
critic: [frame_0, frame_1, ..., frame_9] -> 900
```

## 10. observation noise

`r11Env.init_obs_buffer()` 会先调用：

```python
super().init_obs_buffer()
```

然后如果启用噪声，会重新构造 r11 专用噪声向量：

```python
self.noise_scale_vec = self._build_actor_noise_scale_vec()
```

当前 r11 actor obs 的噪声分布是：

```text
ang_vel              有噪声
projected_gravity    有噪声
command              无噪声
amp_condition        无噪声
joint_pos            有噪声
joint_vel            有噪声
previous_action      无噪声
sym_flag             无噪声
```

噪声大小来自 `BaseEnvCfg.noise.noise_scales`：

```python
ang_vel = 0.2
projected_gravity = 0.05
joint_pos = 0.01
joint_vel = 1.5
```

注意：noise 只加到 actor 当前帧 obs，再进入 actor history buffer。critic obs 不加这套 actor noise。

## 11. height scan 观测

`BaseEnv.compute_observations()` 中还有一段 height scanner 逻辑：

```python
if self.cfg.scene.height_scanner.enable_height_scan:
    height_scan = ...
    critic_obs = torch.cat([critic_obs, height_scan], dim=-1)
    actor_obs = torch.cat([actor_obs, height_scan], dim=-1)
```

当前 `r11EnvCfg` 中只设置：

```python
self.scene.height_scanner.prim_body_name = "pelvis"
```

但没有开启：

```python
self.scene.height_scanner.enable_height_scan = True
```

所以 `r11_walk` 默认没有 height scan 观测。

`r11RoughEnvCfg` 中才会开启：

```python
self.scene.height_scanner.enable_height_scan = True
self.robot.actor_obs_history_length = 1
self.robot.critic_obs_history_length = 1
```

因此如果你在 rough 任务里开高度扫描，actor/critic 维度会改变，而且 history 长度也会变成 1。

## 12. AMP observation 不是 actor observation

AMP observation 在：

```text
legged_lab/envs/r11/r11_env.py
```

函数：

```python
get_amp_obs_for_expert_trans()
```

当前返回：

```python
torch.cat((
    self.right_arm_dof_pos,
    self.left_arm_dof_pos,
    self.right_leg_dof_pos,
    self.left_leg_dof_pos,
    self.right_arm_dof_vel,
    self.left_arm_dof_vel,
    self.right_leg_dof_vel,
    self.left_leg_dof_vel,
    self.amp_condition_onehot,
    self.walk_mask.unsqueeze(-1),
), dim=-1)
```

维度：

```text
right_arm_pos          4
left_arm_pos           4
right_leg_pos          6
left_leg_pos           6
right_arm_vel          4
left_arm_vel           4
right_leg_vel          6
left_leg_vel           6
amp_condition_onehot   6
walk_mask              1
------------------------
policy AMP obs        47
```

其中前 46 维是真正给 discriminator 的 AMP state，最后 1 维是 `walk_mask`，用于控制这个 policy transition 是否参与 AMP loss / style reward。

专家数据 loader 输出的是 46 维，不包含 `walk_mask`。因此训练判别器时 policy 侧会去掉最后一维。

## 13. AMP obs 的关节顺序

r11 的 AMP obs 不是 robot.data.joint_pos 的原始顺序，而是按 limb 分组：

```text
right_arm
left_arm
right_leg
left_leg
right_arm_vel
left_arm_vel
right_leg_vel
left_leg_vel
condition
```

这些 id 在 `r11Env.init_buffers()` 中通过名字查找：

```python
self.left_leg_ids = [...]
self.right_leg_ids = [...]
self.left_arm_ids = [...]
self.right_arm_ids = [...]
```

这必须和 `rsl_rl/rsl_rl/datasets/motion_loader_r11.py` 中专家 motion 的拼接顺序一致。否则 discriminator 会把 policy 和 expert 的不同身体部位错配。

## 14. `walk_mask` 的作用

`walk_mask` 在 `r11Env.compute_current_observations()` 中生成：

```python
walk_mask = (cond_1_fwd | cond_2_bwd | cond_3_lat).float()
```

含义：

- forward / backward / lateral：`walk_mask=1`
- yaw / idle / run：`walk_mask=0`

原因：

当前专家数据主要覆盖 forward、backward、lateral。没有对应专家数据的 yaw/idle/run 不应该强行让 discriminator 按走路专家来打分，否则会污染 AMP。

注意：

`walk_mask` 不是 actor obs 的一部分，它只在 AMP obs 里额外附加。

## 15. actor obs 和 AMP obs 的区别

| 项目 | actor obs | AMP obs |
|---|---:|---:|
| 用途 | 策略输出 action | 判别器判断像不像专家 |
| 是否有 history | 有，默认 10 帧 | 无，使用 state 和 next_state 拼接 |
| 是否含 root_ang_vel | 有 | 无 |
| 是否含 projected_gravity | 有 | 无 |
| 是否含 command | 有 | 无直接 command |
| 是否含 condition onehot | 有 | 有 |
| 是否含 joint_pos 全部关节 | 有，23 个 | 有，但按四肢分组 |
| 是否含 joint_vel 全部关节 | 有，23 个 | 有，但按四肢分组 |
| 是否含 previous_action | 有 | 无 |
| 是否含 sym_flag | 有 | 无 |
| 是否含 walk_mask | 无 | 有，最后 1 维 |

## 16. step 中观测生成顺序

`r11Env.step()` 的顺序是：

1. 接收 actor 输出的 `actions`。
2. 经过 `action_buffer` 做 delay。
3. clip action。
4. 转成 PD target：

   ```python
   processed_actions = cliped_actions * self.action_scale + self.robot.data.default_joint_pos
   ```

5. 仿真推进 `decimation` 次。
6. 更新 command：

   ```python
   self.command_generator.compute(self.step_dt)
   ```

7. 检查 termination。
8. 计算 reward。
9. reset 结束的 env。
10. 计算 metric。
11. 调用 `compute_observations()` 得到新的 actor/critic obs。
12. 返回：

   ```python
   return actor_obs, reward_buf, self.reset_buf, self.extras
   ```

runner 随后会调用：

```python
next_amp_obs = self.env.get_amp_obs_for_expert_trans()
```

也就是说 actor/critic obs 和 AMP obs 是在同一轮 step 后分别构造的。

## 17. 如果你想修改观测，应该从哪里下手

### 17.1 想改 actor 看到的内容

改：

```text
legged_lab/envs/r11/r11_env.py
```

函数：

```python
r11Env.compute_current_observations()
```

重点改这里：

```python
current_actor_obs = torch.cat([...], dim=-1)
```

同时必须检查：

- `_build_actor_noise_scale_vec()` 是否也要同步改；
- symmetry mirror 逻辑是否需要同步改；
- actor obs 维度改变后，旧 checkpoint 不能直接加载；
- 如果新增内容需要 history，会自动被 history buffer 拼接。

### 17.2 想改 critic 看到的 privileged 信息

同样改：

```python
r11Env.compute_current_observations()
```

重点改这里：

```python
current_critic_obs = torch.cat([...], dim=-1)
```

通常可以给 critic 更多信息，例如 root linear velocity、contact、terrain 信息等。但不要随便给 actor 无法部署获得的信息。

### 17.3 想改 history 长度

改配置：

```text
legged_lab/envs/base/base_env_config.py
```

或在具体任务 cfg 的 `__post_init__()` 中覆盖：

```python
self.robot.actor_obs_history_length = N
self.robot.critic_obs_history_length = M
```

history 长度改变会直接改变网络输入维度。

### 17.4 想改 observation scale

改：

```text
legged_lab/envs/base/base_env_config.py
```

配置：

```python
self.cfg.normalization.obs_scales
```

对应字段：

```text
lin_vel
ang_vel
projected_gravity
commands
joint_pos
joint_vel
actions
height_scan
```

### 17.5 想改 observation noise

对 r11 任务，主要改：

```text
legged_lab/envs/r11/r11_env.py
```

函数：

```python
_build_actor_noise_scale_vec()
```

噪声大小配置在：

```text
legged_lab/envs/base/base_env_config.py
```

```python
noise_scales.ang_vel
noise_scales.projected_gravity
noise_scales.joint_pos
noise_scales.joint_vel
```

如果你新增 actor obs 字段，一定要决定它是否加噪声。

### 17.6 想改 AMP 判别器观测

改：

```text
legged_lab/envs/r11/r11_env.py
```

函数：

```python
get_amp_obs_for_expert_trans()
```

但这不是只改一处。必须同步检查：

- `rsl_rl/rsl_rl/datasets/motion_loader_r11.py`
- 专家 npz 数据字段和顺序
- discriminator input dim
- normalizer 维度
- `walk_mask` 是否仍是最后一维

AMP obs 是最容易因为顺序错而训练异常的部分。

### 17.7 想改 AMP condition 分类

改：

```text
legged_lab/envs/r11/r11_env.py
```

位置：

```python
cond_1_fwd
cond_2_bwd
cond_3_lat
cond_4_yaw
cond_5_idle
cond_6_run
```

并同步检查：

```text
rsl_rl/rsl_rl/datasets/motion_loader_r11.py
```

里面从文件名解析 expert condition 的逻辑必须和 env 中的 one-hot 含义一致。

## 18. 修改观测时最容易漏的同步项

### 改 actor obs 时

需要同步检查：

- `r11Env.compute_current_observations()`
- `r11Env._build_actor_noise_scale_vec()`
- symmetry mirror 代码：

  ```text
  rsl_rl/rsl_rl/utils/symmetry/sym_r11_23dof_matrix.py
  ```

- runner/policy 是否重新初始化，而不是加载旧 checkpoint。

### 改 critic obs 时

需要同步检查：

- `current_critic_obs` 拼接顺序；
- critic history 长度；
- 旧 checkpoint 不兼容。

### 改 AMP obs 时

需要同步检查：

- `r11Env.get_amp_obs_for_expert_trans()`
- `motion_loader_r11.py`
- expert npz 数据格式；
- `walk_mask` 是否还是最后一维；
- discriminator normalizer 维度；
- AMP condition one-hot 顺序。

### 改 command / condition 时

需要同步检查：

- `BaseEnvCfg.commands.ranges`
- `r11Env.compute_current_observations()` 中 condition 分类；
- `motion_loader_r11.py` 文件名 condition 解析；
- `walk_mask` 覆盖哪些类别。

## 19. 当前 r11_walk 观测总览

### Actor

```text
单帧 85 维
history 10
最终 850 维
```

单帧结构：

```text
ang_vel                 3
projected_gravity       3
command                 3
amp_condition_onehot    6
joint_pos              23
joint_vel              23
previous_action        23
sym_flag                1
```

### Critic

```text
单帧 90 维
history 10
最终 900 维
```

单帧结构：

```text
actor_obs              85
root_lin_vel            3
feet_contact            2
```

### AMP policy obs

```text
47 维
```

结构：

```text
right_arm_pos           4
left_arm_pos            4
right_leg_pos           6
left_leg_pos            6
right_arm_vel           4
left_arm_vel            4
right_leg_vel           6
left_leg_vel            6
amp_condition_onehot    6
walk_mask               1
```

### AMP expert obs

```text
46 维
```

结构同 AMP policy obs 的前 46 维，不包含 `walk_mask`。

## 20. 建议的整理方向

如果后面想让观测框架更清楚，可以按以下原则整理：

1. 明确 actor obs、critic obs、AMP obs 是三套不同接口。
2. 给每套 obs 单独写一个结构说明或 helper，避免在一个函数里混太多逻辑。
3. 每次新增字段，都同时写明：

   ```text
   名称
   来源
   维度
   是否 scale
   是否 noise
   是否 history
   是否参与 symmetry
   是否参与 AMP
   ```

4. AMP obs 的顺序必须和 expert loader 绑定维护，不能单边修改。
5. actor obs 的顺序必须和 symmetry mirror 绑定维护，不能单边修改。

