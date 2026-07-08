# r11 23dof Mirror Info 设置说明

本文说明 `mirror_info_r11_23dof.py` 中的 `joint_names`、`mirrored_names`、`mirror_negative_dofs` 应该如何设置，以及它和旧的 `mirror_info.py` 为什么不同。

## 文件关系

当前 r11 symmetry 使用的是：

```python
import rsl_rl.utils.symmetry.mirror_info_r11_23dof as mirror_info
```

位置在：

```text
rsl_rl/rsl_rl/utils/symmetry/sym_r11_23dof_matrix.py
```

所以：

- `mirror_info.py`：旧 Tiangong/Dex 23dof 的镜像配置。
- `mirror_info_r11_23dof.py`：r11 23dof 的镜像配置。

两者同样是 23dof，但不能共用 `mirror_negative_dofs`，因为机器人 URDF 的关节轴方向不一样。

## 三个核心字段

### joint_names

`joint_names` 必须严格等于 policy obs/action 中使用的关节顺序。

对 r11 来说，这个顺序来自 Isaac Lab 中 `robot.joint_names`，也就是训练时 `joint_pos/joint_vel/action` 的顺序。

当前 r11 23dof 顺序是：

```python
joint_names = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "torso_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "torso_pitch_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
]
```

注意：这里不是 URDF 文件中的原始出现顺序，而是 Isaac Lab 实际 articulation 的 DOF 顺序。只要 action 或 obs 的关节顺序变化，这里必须同步改。

### mirrored_names

`mirrored_names[i]` 表示 `joint_names[i]` 镜像后应该对应哪个关节。

规则很简单：

- 左腿关节对应右腿同名关节。
- 右腿关节对应左腿同名关节。
- 左臂关节对应右臂同名关节。
- 右臂关节对应左臂同名关节。
- 躯干中线关节对应自己。

例如：

```python
joint_names[0] = "left_hip_pitch_joint"
mirrored_names[0] = "right_hip_pitch_joint"
```

这表示镜像时，左髋 pitch 的数值会被放到右髋 pitch 上。

再例如：

```python
joint_names[2] = "torso_yaw_joint"
mirrored_names[2] = "torso_yaw_joint"
```

躯干 yaw 是身体中线关节，镜像后还是自己，只需要判断符号是否取反。

### mirror_negative_dofs

`mirror_negative_dofs` 表示镜像时哪些关节数值需要乘以 `-1`。

这是最容易错的地方。它不是简单按关节名字判断，也不是所有 pitch 都不取反、所有 roll 都取反。正确规则要结合 URDF 轴方向。

镜像矩阵的效果可以理解为：

```text
q_mirror[target_joint] = sign * q[source_joint]
```

其中：

- `target_joint` 由 `mirrored_names` 决定。
- `sign = -1` 表示 source joint 在 `mirror_negative_dofs` 里。
- `sign = +1` 表示 source joint 不在 `mirror_negative_dofs` 里。

## 如何根据 URDF 轴方向判断是否取负

以左右对称关节为例，有两个信息：

1. 镜像几何会改变某些旋转轴的方向。
2. URDF 里左右关节自己的 `<axis xyz="...">` 也可能相同或相反。

判断步骤：

1. 找到一对左右关节，例如 `left_knee_pitch_joint` 和 `right_knee_pitch_joint`。
2. 查看 URDF 中它们的 `<axis xyz="...">`。
3. 判断一个左侧正角度动作，镜像到右侧后，要用右侧正角度还是负角度才能得到镜像姿态。
4. 如果要用负角度，就把这对关节都加入 `mirror_negative_dofs`。
5. 如果要用正角度，就不要加入。

换句话说，`mirror_negative_dofs` 的判断目标不是“轴是不是一样”，而是“同一个物理动作镜像过去后，目标关节坐标值是否需要变号”。

## r11 URDF 轴方向

从 `legged_lab/assets/r11_a2_23dof/r11_a2_23dof.urdf` 读取到的 23 个关节轴如下：

```text
left_hip_pitch_joint:      0 -1 0
right_hip_pitch_joint:     0  1 0

left_hip_roll_joint:      -1  0 0
right_hip_roll_joint:     -1  0 0

left_hip_yaw_joint:        0.10897 0 0.99405
right_hip_yaw_joint:       0.10897 0 0.99405

left_knee_pitch_joint:     0 -1 0
right_knee_pitch_joint:    0  1 0

left_ankle_pitch_joint:    0  1 0
right_ankle_pitch_joint:   0  1 0

left_ankle_roll_joint:     1  0 0
right_ankle_roll_joint:    1  0 0

torso_yaw_joint:           0  0 1
torso_roll_joint:          1  0 0
torso_pitch_joint:         0  1 0

left_shoulder_pitch_joint:  0  1 0
right_shoulder_pitch_joint: 0 -1 0

left_shoulder_roll_joint:  -1  0 0
right_shoulder_roll_joint: -1  0 0

left_shoulder_yaw_joint:    0  0 1
right_shoulder_yaw_joint:   0  0 -1

left_elbow_pitch_joint:     0 -1 0
right_elbow_pitch_joint:    0  1 0
```

## r11 推荐的 mirror_negative_dofs

当前 r11 推荐配置是：

```python
mirror_negative_dofs = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "torso_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
]
```

没有取负的关节是：

```python
[
    "torso_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
]
```

直觉解释如下：

- 髋 pitch、膝 pitch、肩 pitch、肘 pitch：r11 URDF 左右轴方向相反，因此镜像坐标值要取负。
- 髋 roll、髋 yaw、踝 roll、肩 roll：这些是左右镜像时通常会改变符号的侧向/扭转自由度，因此取负。
- torso yaw、torso roll：中线关节，左右镜像会改变 yaw/roll 符号，因此取负。
- torso pitch：前后俯仰在左右镜像下不变，因此不取负。
- ankle pitch：当前 r11 左右轴相同，且左右镜像后的踝 pitch 坐标保持同号，因此不取负。
- shoulder yaw：r11 URDF 左右 shoulder yaw 轴相反，几何镜像带来的符号变化与轴方向差异抵消，因此不取负。

## 为什么旧 mirror_info.py 的 mirror_negative_dofs 更少

旧 `mirror_info.py` 是 Tiangong/Dex 23dof 配置，关节名和 URDF 轴方向与 r11 不同。

旧配置中：

```python
mirror_negative_dofs = [
    "hip_roll_l_joint", "hip_roll_r_joint",
    "hip_yaw_l_joint", "hip_yaw_r_joint",
    "ankle_roll_l_joint", "ankle_roll_r_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "shoulder_roll_l_joint", "shoulder_roll_r_joint",
    "shoulder_yaw_l_joint", "shoulder_yaw_r_joint",
]
```

它比较少，是因为那套机器人里很多左右 pitch 关节的坐标定义已经天然对齐，镜像后不需要额外取负。

r11 不一样。r11 的以下左右 pitch 类关节轴在 URDF 中是相反的：

```text
left_hip_pitch_joint:       0 -1 0
right_hip_pitch_joint:      0  1 0
left_knee_pitch_joint:      0 -1 0
right_knee_pitch_joint:     0  1 0
left_shoulder_pitch_joint:  0  1 0
right_shoulder_pitch_joint: 0 -1 0
left_elbow_pitch_joint:     0 -1 0
right_elbow_pitch_joint:    0  1 0
```

所以 r11 的 `mirror_negative_dofs` 必须加入这些 pitch 类关节。否则镜像数据增强时，左侧弯腿/摆臂镜像到右侧后会变成错误方向。

## 一个实用检查方法

设置完后，建议做两个检查。

### 检查 1：镜像两次应该回到原值

对任意 action：

```python
a2 = mirror_action(mirror_action(a))
```

理论上 `a2` 应该接近 `a`。

如果不接近，通常说明：

- `mirrored_names` 不是严格左右互换。
- 某个关节只在一侧取负，另一侧没取负。
- `joint_names` 顺序和真实 action 顺序不一致。

### 检查 2：单关节正角度可视化

对每一对左右关节做人工可视化：

1. 只给左侧某关节一个正角度，例如 `left_knee_pitch_joint = +0.3`。
2. 根据当前 mirror 规则得到右侧镜像角。
3. 在仿真里看右侧姿态是否是左侧姿态的左右镜像。

如果方向反了，就调整这对关节是否在 `mirror_negative_dofs` 中。

## 修改 mirror_info 时的安全顺序

建议每次改 symmetry 配置都按这个顺序：

1. 打印 Isaac Lab 实际 `robot.joint_names`。
2. 用它更新 `joint_names`。
3. 按左右对应关系更新 `mirrored_names`。
4. 从 URDF 抽取每个关节 axis。
5. 对每一对左右关节判断镜像后坐标是否取负。
6. 更新 `mirror_negative_dofs`。
7. 跑“镜像两次回原值”检查。
8. 再开启 symmetry 训练或 play 可视化。

## 最重要的结论

`mirror_info.py` 和 `mirror_info_r11_23dof.py` 的区别不只是命名不同，而是关节坐标系不同。

同为 23dof：

- `mirrored_names` 解决“左边对应右边哪个关节”。
- `mirror_negative_dofs` 解决“镜像过去后这个关节坐标值要不要乘 -1”。

前者主要由身体拓扑决定，后者必须结合 URDF `<axis xyz="...">` 和实际正方向可视化来确定。
