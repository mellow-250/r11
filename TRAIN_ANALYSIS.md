# R11 Walk Training 问题分析与后续计划

> 当前训练实验：`r11_walk`  
> 机器人：SLS R11 A2（23 DOF）  
> 算法：AMP + PPO + 对称性增强（AMPPPO_symmetry_break）

---

## 一、当前核心问题：脚 Roll 外翻

### 现象
脚内侧悬空、外侧着地，即 `ankle_roll_joint` 在支撑相持续偏向外侧（外翻/supination）。

### 根因
当前奖励体系对踝关节 roll 没有任何约束：

| 问题 | 说明 |
|------|------|
| `ankle_roll_joint` 无偏差惩罚 | 注释掉的 `joint_deviation_feet` 覆盖全踝关节但未启用，且无专门针对 roll 的 term |
| 足底方向无约束 | `body_orientation_euler_L2` 只作用在 `torso_pitch` 躯干上，从不检查脚体姿态 |
| `joint_deviation_hip` 权重偏低 | 只有 -0.15，髋关节 roll 偏移会传导到踝部，间接加剧外翻 |
| AMP 参考动作可能本身含 roll 偏差 | 如果 `walk_train/*.npz` 里的 `ankle_roll` 数据不是 0，策略会往那个方向靠 |

---

## 二、奖励修改方案（优先级排序）

### 步骤 1 —— 最直接修复（先只做这一步观察效果）

在 `r11_env_cfg.py` 的 `r11RewardCfg` 中添加：

```python
joint_deviation_ankle_roll = RewTerm(
    func=mdp.joint_deviation_l1,
    weight=-0.3,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*ankle_roll.*"])},
)
```

- 起点 weight=-0.3，若步态受限（步幅缩短）则调小到 -0.1
- `ankle_roll_joint` 的 zero position 即脚底水平，偏离 zero = 脚倾斜

### 步骤 2 —— 足底方向惩罚（步骤 1 不够时叠加）

```python
foot_orientation = RewTerm(
    func=mdp.body_orientation_euler_L2,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll_link")},
    weight=-0.5,
)
```

从脚体的 roll/pitch 欧拉角入手，不依赖关节 zero 设置，物理意义更直接。

### 步骤 3 —— 拆分 hip_roll 惩罚（可选）

当前 `joint_deviation_hip` 把 `hip_yaw` 和 `hip_roll` 混在一起权重只有 -0.15。
将 `hip_roll` 单独拆出并增强（weight=-0.3），同时保留原 `joint_deviation_hip` 只管 `hip_yaw`。
这能减少从髋部传导的整腿侧倾。

### 步骤 4 —— 踝扭矩惩罚（辅助）

`ankle_torque` 函数已经存在但未使用，可以启用：

```python
ankle_torque = RewTerm(func=mdp.ankle_torque, weight=-1e-4)
```

脚倾斜时踝关节会产生大扭矩来维持姿态，惩罚扭矩间接逼迫脚摆平。

---

## 三、调参顺序与判断标准

```
步骤 1 → 训练 ~1500 iter，观察 ankle_roll 关节均值是否趋近 0
    ↓ 若改善不明显
步骤 2（叠加）→ 再训 1000 iter
    ↓ 若躯干歪斜加重（hip 补偿）
步骤 3（拆分 hip_roll 项）
    ↓ 始终可以叠加
步骤 4（踝扭矩，辅助微调）
```

**不要一次全加**，每次只改一项，否则无法判断哪个 term 起作用。

---

## 四、AMP 训练数据核查

当前训练数据：`legged_lab/envs/r11/datasets/23/walk_train/`

```
backward.npz        walk_forward.npz
rotate_right.npz    walk_forward1.npz
side_left.npz       walk_fast_forward.npz
side_right.npz      stand.npz
```

**需要确认的事项：**

1. **检查 `ankle_roll` 通道数值**
   用 `inspect_npz_info.py` 或直接 `np.load` 查看 `walk_forward.npz` 的 `dof_pos`，
   确认 `ankle_roll` 列（索引 17、18）在整段动作里是否接近 0。
   如果参考动作本身有明显 roll 偏移，策略会把它学进去，奖励修改效果会打折扣。

2. **单一动作 vs 混合动作**
   当前 8 个动作混合训练，`amp_task_reward_lerp=0.85` 表示 task reward 占主导。
   如果 `rotate_right` / `side_left` 等动作的步态特征与 `walk_forward` 差异大，
   可以先只用 `walk_forward.npz` + `walk_forward1.npz` 做稳定性实验，
   待脚姿态收敛后再逐步加回其余动作。

---

## 五、其他训练配置检查点

### 5.1 AMP 权重平衡

```python
amp_reward_coef = 0.3       # AMP 判别器奖励系数
amp_task_reward_lerp = 0.85 # task reward 占比
```

当前 task reward 占 85%，AMP 占 15%（0.3 × (1-0.85) / ... 视具体实现而定）。
若外翻来自参考动作本身，可以临时降低 `amp_reward_coef` 或缩小 AMP 权重，
让 task reward 里的 ankle_roll 惩罚有更大话语权。

### 5.2 `min_normalized_std`

```python
min_normalized_std = [0.05] * 20
```

所有 20 个 DOF 的最小标准差相同。考虑给 `ankle_roll`（索引 17、18）
设置略大的 std（如 0.1），增加踝部探索，让策略更容易找到平足姿态。

### 5.3 地形

当前用 `GRAVEL_TERRAINS_CFG`（碎石地形）。
如果脚 roll 问题还没解决，建议先切回 `terrain_type = "plane"` 平地训练，
排除地形干扰后再回到碎石地形。

---

## 六、指标监控建议

训练时重点关注 Wandb / Tensorboard 中以下曲线：

| 指标 | 期望趋势 |
|------|---------|
| `rew/joint_deviation_ankle_roll`（新加） | 绝对值趋小 |
| `rew/foot_orientation`（如启用） | 绝对值趋小 |
| `rew/joint_deviation_hip` | 不因踝约束被 hip 补偿而变大 |
| `metric/trunk_angle` | 保持稳定，不随踝约束上升 |
| `rew/feet_stumble` | 不应因踝约束导致绊脚增多 |
| AMP discriminator loss | 不应崩溃（过度 task reward 会让 AMP 对抗失效） |

---

## 七、总结：下一步行动清单

- [ ] **立即**：在 `r11_env_cfg.py` 加入 `joint_deviation_ankle_roll`（weight=-0.3）
- [ ] **可选先行**：切回平地地形，排除地形干扰
- [ ] **训练 1500 iter 后**：检查 ankle_roll 均值和 trunk_angle，判断是否需要步骤 2/3
- [ ] **数据核查**：`np.load` 检查 walk_train 里 ankle_roll 通道是否有系统性偏移
- [ ] **问题收敛后**：切回碎石地形，验证泛化性
