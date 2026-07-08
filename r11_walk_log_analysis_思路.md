# r11_walk TensorBoard Log 分析思路

本文档先说明分析 `python legged_lab/scripts/train.py --task=r11_walk --headless --logger=tensorboard --num_envs=8192` 训练日志时的思路。更完整的逐项解释见 `r11_walk_tensorboard_log_guide.md`。

## 1. 先确认这些 log 从哪里来

当前任务的训练日志主要由下面几处代码写入：

- `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py`
  - 负责主训练循环、采样、调用 PPO/AMP update、写 TensorBoard。
  - 写入 `Loss/*`、`Train/*`、`Policy/*`、`Perf/*`，并把环境 `extras["log"]` 中的内容写入 TensorBoard。
- `rsl_rl/rsl_rl/algorithms/amp_ppo_symmetry_break.py`
  - 负责 PPO loss、AMP discriminator loss、symmetry augmentation/loss 的计算。
  - 返回 `value_function`、`surrogate`、`entropy`、`amp`、`amp_grad_pen`、`amp_policy_pred`、`amp_expert_pred`、`symmetry`。
- `rsl_rl/rsl_rl/modules/discriminator.py`
  - 负责 AMP 判别器网络、style reward 计算、task reward 与 style reward 融合。
- `legged_lab/envs/r11/r11_env.py`
  - 构造 r11 policy observation、AMP observation、condition one-hot、`walk_mask`，并写入 trunk/gait 等指标。
- `legged_lab/envs/base/base_env.py`
  - 写入 termination、joint position、joint histogram、gait 基础统计。
- `legged_lab/envs/r11/env_cfg/r11_env_cfg.py`
  - 定义 r11 的 reward terms，因此产生 `Episode_Reward/*`。

所以看曲线时，不要只看 TensorBoard 的名字，要把它拆成四类来源：

1. PPO 本身是否学得稳定：`Loss/value_function`、`Loss/surrogate`、`Loss/entropy`、`Loss/learning_rate`、`Policy/mean_noise_std`。
2. AMP 判别器是否合理：`Loss/amp`、`Loss/amp_policy_pred`、`Loss/amp_expert_pred`、`Loss/amp_grad_pen`、`Train/mean_style_reward`。
3. 任务是否真的跑起来：`Train/mean_reward`、`Train/mean_task_reward`、`Train/mean_episode_length`、`Termination/*`、`Episode_Reward/*`。
4. 动作和身体状态是否健康：`metric/*`、`dof_pos/*`、`dof_pos_histogram/*`。

## 2. 判断训练效果的优先级

不要用单一曲线判断当前训练好坏。推荐按以下顺序看：

### 第一步：生存能力

优先看：

- `Train/mean_episode_length`
- `Termination/fail`
- `Termination/timeout`
- `Episode_Reward/termination_penalty`

如果 episode length 长期很低、`Termination/fail` 很高，说明策略还没有学会稳定站立/移动。这时 reward 再高也要谨慎，因为可能是短 episode 下的局部假象。

### 第二步：任务奖励是否在改善

重点看：

- `Train/mean_task_reward`
- `Episode_Reward/track_lin_vel_xy_exp`
- `Episode_Reward/track_ang_vel_z_exp`
- `Episode_Reward/body_orientation_l2`
- `Episode_Reward/lin_vel_z_l2`
- `Episode_Reward/action_rate_l2`

`mean_task_reward` 来自环境 reward，经 `amp_task_reward_lerp` 加权后记录。它代表策略是否更会跟踪速度命令、减少摔倒、减少无用动作和不健康姿态。

### 第三步：AMP style reward 是否给了有效引导

重点看：

- `Train/mean_style_reward`
- `Loss/amp_policy_pred`
- `Loss/amp_expert_pred`
- `Loss/amp`
- `Loss/amp_grad_pen`

判别器不是越强越好，也不是越弱越好。理想状态是：

- expert 输出比 policy 更接近正类；
- policy 输出逐渐向 expert 靠近；
- style reward 上升但不过早饱和；
- AMP loss 不爆炸、不长期为 0；
- grad penalty 有约束作用但不主导整个优化。

### 第四步：动作是否变得可部署

重点看：

- `Policy/mean_noise_std`
- `Loss/entropy`
- `Episode_Reward/action_rate_l2`
- `Episode_Reward/dof_acc_l2`
- `Episode_Reward/energy`
- `dof_pos/*`
- `dof_pos_histogram/*`

如果奖励上升但动作抖、关节长期顶限位、脚频繁滑动或躯干角很大，这种策略通常不可靠。

## 3. r11 当前任务的 AMP 特别注意点

当前 r11 的 AMP observation 是：

```text
right_arm_pos, left_arm_pos,
right_leg_pos, left_leg_pos,
right_arm_vel, left_arm_vel,
right_leg_vel, left_leg_vel,
amp_condition_onehot
```

专家数据由 `AMPLoader_r11` 读取，policy 侧由 `r11Env.get_amp_obs_for_expert_trans()` 生成。两边必须保持同样的顺序和维度，否则判别器会学到错误映射。

当前 policy 侧会额外带一个 `walk_mask`：

```text
AMP state 46 维 + walk_mask 1 维
```

`walk_mask=1` 时，该 transition 参与 AMP policy loss，并获得 style reward；`walk_mask=0` 时，主要交给 task reward 学。这样做是为了避免没有对应专家数据的 idle/yaw/run 状态污染 AMP 判别器。

## 4. 当前训练日志的一个快速读法

我读取了最近一次 `logs/r11_walk/20260528_153747` 的 scalar tag，看到它包含：

- `Episode_Reward/*`
- `Loss/*`
- `Train/*`
- `Termination/*`
- `Policy/*`
- `Perf/*`
- `metric/*`
- `dof_pos/*`
- `dof_pos_histogram/*`

该 run 中的一些末端现象是：

- `Train/mean_episode_length` 从约 `12` 增长到约 `1741`，说明生存能力明显改善。
- `Train/mean_reward` 从负值增长到约 `45`，总体优化方向是对的。
- `Train/mean_task_reward` 和 `Train/mean_style_reward` 都在上升，说明 task reward 与 AMP style reward 都在提供正向信号。
- `Loss/amp_policy_pred` 保持在负值附近，`Loss/amp_expert_pred` 为正值，说明判别器能区分 policy 与 expert。
- `metric/trunk_angle` 从约 `5.2 deg` 降到约 `1.9 deg`，躯干稳定性在改善。

但这不等于策略已经最终可用。还要继续看：

- `Termination/fail` 是否继续下降；
- `Episode_Reward/action_rate_l2`、`dof_acc_l2`、`feet_slide_update` 是否不会持续恶化；
- `dof_pos_histogram/*` 是否没有长期顶到关节限位；
- `Loss/amp_expert_pred` 与 `Loss/amp_policy_pred` 是否不会完全塌缩到同一值。

## 5. 我的诊断原则

判断 r11 训练是否正常，核心不是“所有曲线都单调上升”，而是：

1. episode length 能稳定变长。
2. task reward 和 style reward 都能贡献增长。
3. 判别器能区分 expert/policy，但没有把 PPO 推到不稳定。
4. 动作噪声、熵、动作平滑惩罚逐步下降。
5. gait、trunk、dof 分布符合机器人实际运动，而不是靠奇怪姿态刷 reward。

