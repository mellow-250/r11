# r11_walk TensorBoard Log 深入理解文档

本文档解释 `r11_walk` 任务中 TensorBoard 每类曲线的含义、运行原理，以及如何通过曲线判断训练效果。当前任务命令为：

```bash
python legged_lab/scripts/train.py --task=r11_walk --headless --logger=tensorboard --num_envs=8192
```

当前最新代码中，r11 AMP 配置位于 `legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py`，关键配置包括：

```python
amp_reward_coef = 0.3
amp_loader_class = "AMPLoader_r11"
amp_motion_files = glob.glob("legged_lab/envs/r11/datasets/23/walk_train/*.npz")
amp_num_preload_transitions = 200000
amp_task_reward_lerp = 0.85
amp_discr_hidden_dims = [1024, 512, 256]
```

这意味着：

- r11 使用专属 `AMPLoader_r11`，按 r11 的 IsaacLab 关节顺序读取专家 motion。
- 总 reward 中 task reward 权重为 `0.85`，style reward 权重为 `0.15`。
- style reward 由 AMP 判别器产生，最大原始幅值受 `amp_reward_coef=0.3` 控制。

## 1. TensorBoard log 的生成流程

训练主循环在 `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py`：

1. 从环境取 policy obs、critic obs、AMP obs。
2. 调用 `self.alg.act(...)` 产生动作。
3. 环境 `env.step(actions)` 推进仿真，得到 task reward 和 done。
4. r11 环境构造下一帧 AMP obs，并带上 `walk_mask`。
5. `Discriminator.predict_amp_reward(...)` 根据 policy transition 计算 style reward。
6. runner 把 task reward 与 style reward 融合成 PPO 使用的 reward。
7. `AMPPPO_symmetry_break.update()` 更新 actor、critic、AMP discriminator。
8. runner 把 loss、reward、metric 写入 TensorBoard。

所以 TensorBoard 里的曲线分为四层：

- `Train/*`：episode 级别的总体回报和长度。
- `Loss/*`：PPO、AMP、symmetry 的优化信号。
- `Episode_Reward/*`：环境 reward manager 中每个 reward term 的 episode 累积值。
- `metric/*`、`dof_pos/*`、`dof_pos_histogram/*`：身体状态、步态、关节分布。

## 2. Train 曲线

### `Train/mean_reward`

含义：最近完成的一批 episode 的总 reward 平均值。

来源：runner 在每一步把融合后的 reward 累加到 `cur_reward_sum`，episode 结束后进入 `rewbuffer`，再写平均值。

当前 AMP reward 融合公式为：

```text
total_reward = 0.15 * style_reward_raw + 0.85 * task_reward_raw
```

其中 `style_reward_raw` 还会乘 `amp_reward_coef=0.3`，并且受 `walk_mask` 控制。

判断方法：

- 长期上升：总体训练有效。
- 上升但 episode length 不上升：可能在短 episode 内刷局部 reward，不一定真的会走。
- 上升但 task/style 其中一个塌掉：说明 reward 来源不均衡，需要分开看。
- 剧烈震荡：可能学习率、判别器、reward scale 或 reset 过于激进。

### `Train/mean_task_reward`

含义：环境 task reward 在 episode 内的累计值，再乘 `amp_task_reward_lerp=0.85` 后记录。

task reward 来自 `legged_lab/envs/r11/env_cfg/r11_env_cfg.py` 中的 `r11RewardCfg`，例如速度跟踪、姿态、能耗、脚滑、终止惩罚等。

判断方法：

- 应随训练上升，说明机器人更会跟踪命令、更稳定。
- 如果 style reward 上升但 task reward 低迷，可能策略在模仿动作形态，但任务速度/稳定性没有跟上。
- 如果 task reward 高但 style reward 很低，可能能跑但不像专家动作，AMP 没有发挥作用。

### `Train/mean_style_reward`

含义：AMP 判别器给 policy transition 的风格奖励，乘 `1 - amp_task_reward_lerp = 0.15` 后的 episode 累计值。

style reward 的计算在 `rsl_rl/rsl_rl/modules/discriminator.py`：

```text
style_reward_raw = amp_reward_coef * clamp(1 - 0.25 * (d - 1)^2, min=0)
```

`d` 是判别器输出。越接近 expert 标签 `1`，style reward 越高；离 `1` 太远则奖励趋近 0。

判断方法：

- 从低到高：policy transition 越来越像专家。
- 很早饱和：判别器可能太弱，或者 expert/policy 特征太容易混淆。
- 长期接近 0：判别器认为 policy 不像专家，可能 AMP obs 顺序错、专家数据不匹配、`walk_mask` 覆盖不足，或策略动作还太差。
- 与 `Train/mean_task_reward` 同时上升最好。

### `Train/mean_episode_length`

含义：最近完成 episode 的平均长度，单位是环境 step。

判断方法：

- 初期从很低上升是最重要的正信号。
- 接近最大 episode 长度时，说明多数环境能活到 timeout。
- 如果 reward 上升但 episode length 低，优先处理 reset/稳定性。
- 如果 episode length 很高但速度 tracking reward 低，说明机器人会“活着”，但不一定会按命令走。

## 3. Loss 曲线

### `Loss/value_function`

含义：critic 预测 value 与实际 return 的均方误差。

运行原理：

- PPO 使用 critic 估计当前状态未来回报。
- `value_function` 越大，说明 critic 对 return 的拟合误差越大。

判断方法：

- 初期较大正常。
- 随训练下降或稳定在小范围内较好。
- 持续爆炸通常说明 reward scale、终止条件、学习率或 observation 有问题。
- 偶尔升高不一定坏，因为策略分布和 reward 分布都在变。

### `Loss/surrogate`

含义：PPO policy surrogate loss。

运行原理：

PPO 比较当前策略和采样时旧策略的动作概率比值，并用 clipping 防止策略一步变化过大。

判断方法：

- 通常围绕 0 附近波动。
- 长期大幅正值或剧烈震荡，说明 policy 更新困难或 advantage 分布异常。
- 不能单独用它判断好坏，要结合 reward、KL/learning_rate、entropy。

### `Loss/entropy`

含义：策略动作分布的熵，代表探索强度。

判断方法：

- 初期高、后期逐渐下降是正常现象。
- 下降太快：策略过早确定，可能陷入局部动作。
- 长期很高：策略没有收敛，动作噪声大。
- 对应 `Policy/mean_noise_std` 一起看。

### `Loss/learning_rate`

含义：PPO optimizer 当前学习率。

运行原理：

当前算法使用 adaptive schedule，根据新旧策略 KL 调整学习率：

- KL 过大时降低学习率。
- KL 过小时提高学习率。
- 有下限和上限约束。

判断方法：

- 在合理范围内上下调整正常。
- 长期卡在下限，说明策略更新太激进或 KL 总是超标。
- 长期升到很高仍无 reward 改善，说明梯度方向可能不有效。

### `Policy/mean_noise_std`

含义：actor 输出动作高斯分布的平均标准差。

判断方法：

- 初期约 1，随训练下降是正常。
- 太低时策略几乎不探索，可能早熟。
- 太高时动作会抖，通常伴随 `action_rate_l2`、`dof_acc_l2` 较差。

### `Loss/symmetry`

含义：当前 symmetry 相关误差指标。

当前 r11 使用 `AMPPPO_symmetry_break` 和 `sym_r11_23dof_matrix`。如果 `use_data_augmentation=True`，算法会把部分 policy observation/action 做左右镜像增强。对于启动、站立等不适合镜像的状态，`sym_flag` 会让这些样本跳过镜像约束。

判断方法：

- 小且稳定通常正常。
- 如果突然变成 `nan`，说明 symmetry loss 或 mask 处理有数值问题。
- 如果持续很大，可能 mirror index/sign 不正确，或左右动作高度不对称。
- 注意：当前配置 `use_mirror_loss=False` 时，该 loss 更多是监控指标，不直接加到总 loss。

## 4. 判别器相关曲线重点分析

AMP 判别器是当前任务最需要重点看的部分。

### 4.1 判别器输入是什么

专家数据来自 `AMPLoader_r11`，policy 数据来自 `r11Env.get_amp_obs_for_expert_trans()`。两边的 46 维 AMP state 必须一致：

```text
right_arm_pos: 4
left_arm_pos: 4
right_leg_pos: 6
left_leg_pos: 6
right_arm_vel: 4
left_arm_vel: 4
right_leg_vel: 6
left_leg_vel: 6
amp_condition_onehot: 6
总计: 46
```

判别器实际输入是当前 state 和 next state 拼接：

```text
discriminator_input = concat(amp_state_t, amp_state_t+1)
维度 = 46 * 2 = 92
```

policy 侧 replay buffer 中还会多存一个 `walk_mask`：

```text
policy_amp_state = 46 维 AMP state + 1 维 walk_mask
```

训练 discriminator 时会去掉最后一维 mask，只用前 46 维做输入。

### 4.2 判别器标签是什么

当前代码使用 least-squares GAN 风格的目标：

```text
expert target =  1
policy target = -1
```

因此：

- `Loss/amp_expert_pred` 越接近 `1`，说明判别器越认为专家像专家。
- `Loss/amp_policy_pred` 越接近 `-1`，说明判别器越认为 policy 不像专家。
- 随着 policy 变好，`amp_policy_pred` 可能从很负逐渐向正方向移动。

注意：这两个 tag 是判别器 raw output 的均值，不是概率。

### `Loss/amp`

含义：判别器分类 loss。

当前代码：

```text
expert_loss = mse(expert_d, 1)
policy_loss = mse(policy_d, -1)
amp_loss = 0.5 * (expert_loss + policy_loss)
```

并且 policy loss 会乘 `walk_mask`。如果某个 batch 中 `walk_mask` 全为 0，则跳过 AMP loss。

判断方法：

- 初期较高正常。
- 下降说明判别器更能区分 expert/policy。
- 太低不一定好：如果判别器非常容易区分 policy 和 expert，policy 可能拿不到平滑有效的 style reward。
- 长期很高：判别器学不会，常见原因是 AMP obs 顺序错、normalizer 异常、专家数据条件/维度不对、policy/expert 分布被 mask 错。

### `Loss/amp_policy_pred`

含义：判别器对 policy transition 的平均输出。

判断方法：

- 初期接近 `-1` 或负值：正常，policy 不像专家。
- 训练后逐步向 `1` 靠近：说明 policy 动作更像专家，style reward 会更高。
- 长期卡在很负：policy 没学到专家风格，或者 expert/policy AMP obs 不对齐。
- 过早接近 expert 输出：判别器可能太弱，或者 policy/expert 特征被 condition/mask 搞混。

### `Loss/amp_expert_pred`

含义：判别器对 expert transition 的平均输出。

判断方法：

- 应该明显高于 `amp_policy_pred`。
- 理想上逐渐靠近 `1`，但不要求完全等于 1。
- 如果 expert 输出也很低甚至接近 policy，说明判别器无法识别专家，优先检查专家数据读取、normalizer、AMP state 顺序。

### `Loss/amp_grad_pen`

含义：判别器 gradient penalty。

运行原理：

`Discriminator.compute_grad_pen()` 对 expert transition 求输入梯度，并惩罚梯度范数，防止判别器过于尖锐。

判断方法：

- 有一定正值是正常。
- 持续爆炸说明判别器变化太剧烈，可能学习率/数据尺度/normalizer 有问题。
- 长期接近 0 且判别器 loss 很低，可能判别器过于平滑或已经塌缩。
- 当前代码会用 `amp_mask.mean()` 缩放 grad penalty，所以如果训练 batch 中 AMP 有效样本比例低，`amp_grad_pen` 也会偏小。

### `Train/mean_style_reward` 与判别器输出的关系

style reward 不是直接等于 `amp_policy_pred`，而是：

```text
style_reward_raw = 0.3 * clamp(1 - 0.25 * (d - 1)^2, min=0)
recorded_style_reward = 0.15 * style_reward_raw
```

其中 `d` 是 policy transition 的判别器输出。

直观理解：

- `d = 1`：style reward 达到最大。
- `d = -1`：style reward 为 0。
- `d < -1` 或远离 1：style reward 为 0。
- `d` 从负值往正值移动：style reward 增加。

所以看判别器时要联动：

- `amp_policy_pred` 是否向 expert 靠近；
- `mean_style_reward` 是否上升；
- `mean_task_reward` 是否没有被 style reward 带偏；
- `episode_length` 是否同时改善。

## 5. Episode_Reward 曲线

`Episode_Reward/*` 来自环境 reward manager。它记录每个 reward term 在 episode 内的累计贡献，通常已经乘过该 term 的 weight 和 `dt`。

### 速度跟踪类

#### `Episode_Reward/track_lin_vel_xy_exp`

含义：线速度 xy 跟踪奖励。r11 当前用 `track_lin_vel_xy_yaw_frame_exp`，权重 `1.5`。

判断方法：

- 应明显上升，是“会不会按命令走”的核心指标。
- 如果 episode length 高但它低，说明机器人只是活着，没跟上速度命令。

#### `Episode_Reward/track_ang_vel_z_exp`

含义：yaw 角速度跟踪奖励。权重 `1.5`。

判断方法：

- 应随训练提升。
- 如果线速度正常但 yaw tracking 差，转向能力可能不足。
- 当前 AMP 专家数据如果没有纯 yaw，对 yaw 的学习主要靠 task reward。

### 姿态与稳定类

#### `Episode_Reward/lin_vel_z_l2`

含义：base z 方向速度惩罚。权重 `-0.5`。

判断方法：

- 越接近 0 越好。
- 大幅变负说明身体上下弹跳严重。

#### `Episode_Reward/body_orientation_l2`

含义：躯干姿态偏离惩罚。权重 `-1.0`。

判断方法：

- 越接近 0 越好。
- 持续变负说明躯干倾斜大，通常会伴随 `metric/trunk_angle` 升高。

#### `Episode_Reward/termination_penalty`

含义：非 timeout 终止惩罚。权重 `-200.0`。

判断方法：

- 越接近 0 越好。
- 如果绝对值很大，说明频繁摔倒或非法接触。
- 与 `Termination/fail` 一起看。

### 动作平滑与能耗类

#### `Episode_Reward/action_rate_l2`

含义：动作变化率惩罚。权重 `-0.01`。

判断方法：

- 越接近 0 越平滑。
- 变得很负说明动作抖动，可能策略噪声过大或 reward 在诱导快速摆动。

#### `Episode_Reward/dof_acc_l2`

含义：关节加速度惩罚。权重 `-2.5e-7`。

判断方法：

- 越接近 0 越好。
- 如果训练后期仍很负，部署时可能抖动和冲击较大。

#### `Episode_Reward/energy`

含义：能耗惩罚。权重 `-1e-5`。

判断方法：

- 越接近 0 越省力。
- 如果 reward 上升但 energy 惩罚恶化，要检查是否靠大力矩硬撑。

### 接触和步态类

#### `Episode_Reward/undesired_contacts`

含义：非期望 body 接触惩罚。权重 `-1.0`。

判断方法：

- 越接近 0 越好。
- 变负说明脚以外的身体部分在碰地。

#### `Episode_Reward/feet_slide_update`

含义：脚接触地面时滑动惩罚。权重 `-0.2`。

判断方法：

- 越接近 0 越好。
- 如果线速度 reward 高但脚滑惩罚很大，说明步态可能不真实。

#### `Episode_Reward/dual_contact_penalty`

含义：双脚长时间同时接触惩罚。权重 `-300.0`，当前设置 `min_contact_time=1.0`。

判断方法：

- 接近 0 表示没有长期双支撑拖步。
- 明显变负说明机器人可能长时间双脚贴地“蹭着走”。

#### `Episode_Reward/feet_too_near`

含义：双脚距离太近惩罚。权重 `-2.0`。

判断方法：

- 越接近 0 越好。
- 长期变负说明步宽太窄，容易交叉步或碰撞。

#### `Episode_Reward/feet_stumble`

含义：脚部绊倒/异常水平碰撞惩罚。权重 `-2.0`。

判断方法：

- 应接近 0。
- 变负说明脚与地形或障碍碰撞方式不健康。

### 关节限制和姿态偏置类

#### `Episode_Reward/dof_pos_limits`

含义：关节接近或超过限位的惩罚。权重 `-2.0`。

判断方法：

- 越接近 0 越好。
- 如果持续变负，必须看 `dof_pos/*` 和 histogram，确认哪些关节顶限。

#### `Episode_Reward/joint_deviation_hip`

含义：hip yaw/roll 偏离默认姿态的 L1 惩罚。权重 `-0.15`。

判断方法：

- 适度变负正常，因为走路需要髋部动作。
- 过大说明髋部外展/扭转过度。

#### `Episode_Reward/joint_deviation_torso`

含义：torso 关节偏离默认姿态惩罚。权重 `-0.1`。

判断方法：

- 越接近 0 越稳定。
- 过大说明腰部姿态被策略用来补偿不稳定步态。

#### `Episode_Reward/stand_still`

含义：站立命令下偏离默认姿态的惩罚。权重 `-0.3`。

判断方法：

- 如果 rel_standing_envs 较多，该项会影响明显。
- 过大说明静止命令下机器人仍乱动。

## 6. Termination 曲线

### `Termination/fail`

含义：最近 reset 中失败终止的比例。失败通常是非法接触、姿态/高度异常等非 timeout reset。

判断方法：

- 越低越好。
- 训练初期高正常，后期应下降。
- 如果 episode length 上升但 fail 不降，要检查 timeout 统计和 reset 原因。

### `Termination/timeout`

含义：最近 reset 中因为达到最大 episode 长度而结束的比例。

判断方法：

- 越高通常越好，代表更多 episode 活到上限。
- 但如果 timeout 高而 tracking reward 低，只能说明“不摔”，不能说明“走得好”。

## 7. metric 曲线

### `metric/episode_progress`

含义：当前所有 env 的 episode length buffer 均值。

区别：

- `Train/mean_episode_length` 统计已结束 episode。
- `metric/episode_progress` 统计当前正在跑的 env 进度。

判断方法：

- 应随策略稳定性提升而变大。
- 突然下降通常说明大量 env 同时 reset。

### `metric/trunk_angle`

含义：躯干偏离竖直方向的平均角度，单位 degree。

判断方法：

- 越低越稳定。
- 行走中小幅摆动正常。
- 长期大于十几度，说明身体倾斜明显，容易摔或部署不稳。

### `metric/trunk_roll_vel`

含义：躯干 roll 角速度绝对值均值。

判断方法：

- 越低越平稳。
- 过高说明左右晃动大。

### `metric/trunk_pitch_vel`

含义：躯干 pitch 角速度绝对值均值。

判断方法：

- 越低越平稳。
- 过高说明前后点头/俯仰振荡大。

### `metric/gait_ground_phase`

含义：双脚同时接触地面的环境比例。

判断方法：

- 过高可能是拖步、保守双支撑。
- 过低配合 `gait_air_phase` 高，可能在跳。

### `metric/gait_air_phase`

含义：双脚同时离地的环境比例。

判断方法：

- walk 任务中长期较高通常不好，说明有跳跃或失控腾空。
- 对 run 任务可适当更高，但当前 r11 AMP 专家主要是 walk/translate/backward。

### `metric/gait_walk_phase`

含义：非双脚着地、非双脚腾空，即单脚支撑/正常交替步态的环境比例。

判断方法：

- walk 任务中该值上升通常是好信号。
- 需要结合脚滑和躯干稳定一起看。

### `metric/gait_air_time`

含义：脚最近一次离地持续时间的平均值。

判断方法：

- 太小可能拖步。
- 太大可能跳跃或步态不稳定。

### `metric/gait_contact_time`

含义：脚最近一次接触持续时间的平均值。

判断方法：

- 太大可能双脚拖地或步频太慢。
- 太小可能步态过快、接触不稳定。

### `metric/gait_period_time`

含义：`air_time + contact_time` 的平均值，可近似看步态周期。

判断方法：

- 应逐渐进入稳定范围。
- 剧烈震荡说明步态节奏不稳定。

## 8. dof_pos 曲线和 histogram

### `dof_pos/<joint_name>`

含义：每个关节位置绝对值的平均值，单位 degree。

当前 r11 会记录 23 个关节，例如：

- `left_hip_pitch_joint`
- `right_hip_pitch_joint`
- `torso_yaw_joint`
- `torso_roll_joint`
- `torso_pitch_joint`
- `left/right_knee_pitch_joint`
- `left/right_ankle_pitch_joint`
- `left/right_shoulder_*`
- `left/right_elbow_pitch_joint`

判断方法：

- 左右同名关节应大体对称，不要求完全相同。
- 某个关节长期增大，可能策略依赖该关节补偿。
- 接近限位时通常会伴随 `Episode_Reward/dof_pos_limits` 变负。
- 手臂、腰部关节异常大时，可能是 AMP 专家动作或 reward 诱导了不自然摆动。

### `dof_pos_histogram/<joint_name>`

含义：该关节在所有 env 中的角度分布直方图，每 5 个 iteration 记录一次。

判断方法：

- 分布集中且远离限位较好。
- 分布压在边界，说明关节顶限。
- 左右分布差异很大，可能镜像索引/sign、motion 数据左右顺序、reward 不对称有问题。
- 分布越来越宽，说明策略探索或动作不稳定。

## 9. Perf 曲线

### `Perf/total_fps`

含义：采样和学习总吞吐，按环境 step/s 计算。

判断方法：

- 主要用于性能观察，不直接代表训练质量。
- 大幅下降可能是显存、CPU、仿真、日志或数据加载瓶颈。

### `Perf/collection time`

含义：一轮 rollout 采样耗时。

判断方法：

- 受 `num_envs`、仿真复杂度、terrain、sensor 影响。
- 8192 env 下如果持续升高，要排查 GPU/CPU 同步或传感器开销。

### `Perf/learning_time`

含义：一轮 PPO/AMP update 耗时。

判断方法：

- 受网络大小、mini-batch、epoch、AMP discriminator、symmetry augmentation 影响。
- 如果明显高于 collection time，训练瓶颈在学习更新侧。

## 10. 当前日志的参考读法

我读取了最近一次 `logs/r11_walk/20260528_153747` 的事件文件，主要趋势如下：

```text
Train/mean_episode_length: 约 12 -> 约 1741
Train/mean_reward:         约 -0.06 -> 约 45.46
Train/mean_task_reward:    约 -0.33 -> 约 18.48
Train/mean_style_reward:   约 0.27 -> 约 26.98
Loss/amp:                  约 0.80 -> 约 0.34
Loss/amp_policy_pred:      约 -0.44 -> 约 -0.42
Loss/amp_expert_pred:      约 -0.09 -> 约 0.46
Policy/mean_noise_std:     约 1.00 -> 约 0.47
metric/trunk_angle:        约 5.23 deg -> 约 1.91 deg
```

这个趋势整体说明：

- 生存能力明显改善。
- task reward 和 style reward 都在贡献增长。
- 判别器开始把 expert 输出推高，policy 输出仍保持负值，说明判别器没有完全塌缩。
- 动作随机性下降，策略在收敛。
- 躯干更直立，姿态更稳定。

仍需继续关注：

- `Termination/fail` 后期是否继续下降。
- `Loss/amp_policy_pred` 是否逐渐向 expert 靠近，否则 style imitation 可能进入瓶颈。
- `Episode_Reward/action_rate_l2`、`dof_acc_l2`、`feet_slide_update` 是否不持续恶化。
- `dof_pos_histogram/*` 是否存在某些关节顶限。

## 11. 判别器异常的常见诊断

### 情况 A：`Train/mean_style_reward` 长期为 0

优先检查：

- `Loss/amp_policy_pred` 是否长期小于等于 `-1`。
- `walk_mask` 是否大部分为 0。
- policy AMP obs 与 expert AMP obs 顺序是否一致。
- condition one-hot 是否错位。
- expert npz 是否不是当前机器人/当前 DOF 顺序。

### 情况 B：`Loss/amp_expert_pred` 和 `Loss/amp_policy_pred` 很接近

可能原因：

- 判别器太弱或学习率不合适。
- AMP 特征不足以区分专家和策略。
- normalizer 输入尺度异常。
- policy/expert 数据混在一起或标签/mask 出错。

判断方式：

- 如果两者都接近 1，同时 style reward 高但 task reward 差，判别器可能失效。
- 如果两者都接近 -1，expert 也被判成 policy，优先检查 expert loader。

### 情况 C：`Loss/amp` 很低，但训练效果差

可能原因：

- 判别器太容易区分，policy 得不到有效梯度。
- 专家 motion 和任务 command 分布不匹配。
- style reward 权重太弱或被 `walk_mask` 大量屏蔽。

### 情况 D：`Loss/amp_grad_pen` 爆炸

可能原因：

- AMP 输入尺度异常。
- normalizer 更新不稳定。
- 专家数据存在尖峰速度或异常帧。
- 判别器学习过快。

### 情况 E：style reward 上升，task reward 下降

可能原因：

- 策略在模仿专家动作，但没有完成当前 command。
- 专家 condition 与 command condition 不匹配。
- AMP 权重相对任务 reward 过强。
- motion 数据中包含不适合当前地形/速度范围的动作。

## 12. 推荐看图顺序

每次看一个训练 run，建议按这个顺序：

1. `Train/mean_episode_length`
2. `Termination/fail`、`Termination/timeout`
3. `Train/mean_reward`、`Train/mean_task_reward`、`Train/mean_style_reward`
4. `Episode_Reward/track_lin_vel_xy_exp`、`Episode_Reward/track_ang_vel_z_exp`
5. `Loss/amp_policy_pred`、`Loss/amp_expert_pred`、`Loss/amp`、`Loss/amp_grad_pen`
6. `Policy/mean_noise_std`、`Loss/entropy`
7. `metric/trunk_angle`、`metric/gait_*`
8. `Episode_Reward/action_rate_l2`、`dof_acc_l2`、`feet_slide_update`
9. `dof_pos/*` 和 `dof_pos_histogram/*`
10. `Perf/*`

一个比较健康的 r11_walk run，应该呈现：

- episode length 上升；
- fail 下降、timeout 上升；
- task/style reward 同时改善；
- 判别器 expert/policy 输出有区分，但不数值爆炸；
- 动作噪声下降；
- 躯干角下降；
- gait 从乱跳/双脚拖地逐步转向单脚交替；
- 关节分布不过度顶限；
- 性能曲线稳定。

