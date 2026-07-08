# AMPLoader 来源说明

## 📍 AMPLoader 类的位置

### 完整链路

```
amp_on_policy_runner.py (第 112 行)
  ↓
amp_data: AMPLoader = amp_loader_class(...)
  ├─ amp_loader_class = eval(train_cfg["amp_loader_class"])
  │  └─ train_cfg["amp_loader_class"] 来自配置文件（字符串形式）
  │     通常是 "AMPLoader"
  │
  └─ AMPLoader 从何而来？
     ↓
     第 38 行: from rsl_rl.datasets import *
     ↓
     rsl_rl/datasets/__init__.py (第 1 行)
     ↓
     from .motion_loader import AMPLoader
     ↓
     rsl_rl/datasets/motion_loader.py (第 44 行)
     ↓
     class AMPLoader: ...
```

---

## 🗂️ 代码导入流程详解

### 步骤 1️⃣: amp_on_policy_runner.py 中的导入

**文件**: `/home/mig/run/r11_a2/rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` (第 38 行)

```python
from rsl_rl.datasets import *  # 导入所有数据集相关类
```

这一行导入了 `rsl_rl.datasets` 包中的所有公开类。

### 步骤 2️⃣: datasets/__init__.py 中的定义

**文件**: `/home/mig/run/r11_a2/rsl_rl/rsl_rl/datasets/__init__.py`

```python
from .motion_loader import AMPLoader
from .motion_loader_for_display import AMPLoaderDisplay
from .amp_loader_humanoid_12dof import AMP_Loader_humanoid_12dof
```

通过 `__init__.py` 文件，`AMPLoader` 被暴露为 `rsl_rl.datasets` 的公开接口。

### 步骤 3️⃣: motion_loader.py 中的类定义

**文件**: `/home/mig/run/r11_a2/rsl_rl/rsl_rl/datasets/motion_loader.py` (第 44 行)

```python
class AMPLoader:
    JOINT_POS_SIZE = 20
    JOINT_VEL_SIZE = 20
    END_EFFECTOR_POS_SIZE = 0
    # ... 更多代码
    
    def __init__(
        self,
        device,
        time_between_frames,
        fix_wights=False,
        data_dir="",
        preload_transitions=False,
        num_preload_transitions=1000000,
        motion_files=glob.glob("datasets/motion_amp_expert/*"),
    ):
        """Expert dataset provides AMP observations from Dog mocap dataset."""
        # ... 初始化代码
```

---

## 🔄 运行时的动态加载

### 在 amp_on_policy_runner.py 中使用

**文件**: `amp_on_policy_runner.py` (行 111-120)

```python
# 1️⃣ 从配置中获取类名字符串
amp_loader_class = eval(train_cfg["amp_loader_class"])
# train_cfg["amp_loader_class"] 通常是字符串 "AMPLoader"

# 2️⃣ 使用 eval() 将字符串转换为实际的类
# eval("AMPLoader") → <class 'rsl_rl.datasets.motion_loader.AMPLoader'>

# 3️⃣ 调用类构造函数创建实例
amp_data: AMPLoader = amp_loader_class(
    device,
    time_between_frames=self.env.step_dt,
    preload_transitions=True,
    num_preload_transitions=train_cfg["amp_num_preload_transitions"],
    motion_files=train_cfg["amp_motion_files"],
    fix_wights=train_cfg["motion_fix_wights"],
)
```

### 配置文件中的参数

这些参数通常来自 agent 配置文件（如 `r11_agent_cfg.py`）：

```python
# 例如在 legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py 中
amp_loader_class = "AMPLoader"  # 类名（字符串）
amp_motion_files = glob.glob("path/to/motion/files/*.pkl")  # 动作文件列表
amp_num_preload_transitions = 1000000  # 预加载转移数
motion_fix_wights = True  # 是否修复权重
```

---

## 📦 AMPLoader 类的完整结构

### 初始化参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `device` | str | 必需 | 运行设备 (cuda:0 或 cpu) |
| `time_between_frames` | float | 必需 | 帧之间的时间间隔（秒） |
| `fix_wights` | bool | False | 是否修复权重 |
| `data_dir` | str | "" | 数据目录 |
| `preload_transitions` | bool | False | 是否预加载转移 |
| `num_preload_transitions` | int | 1000000 | 预加载转移数 |
| `motion_files` | list | 默认路径 | 运动数据文件列表 |

### 类属性

```python
class AMPLoader:
    JOINT_POS_SIZE = 20          # 关节位置维度
    JOINT_VEL_SIZE = 20          # 关节速度维度
    END_EFFECTOR_POS_SIZE = 0    # 末端执行器位置维度
    
    # 索引定义
    JOINT_POSE_START_IDX = 0
    JOINT_POSE_END_IDX = 20
    
    JOINT_VEL_START_IDX = 20
    JOINT_VEL_END_IDX = 40
    
    END_POS_START_IDX = 40
    END_POS_END_IDX = 40
    
    CONDITION_DIM = 6            # 条件维度
```

---

## 🎯 为什么使用 eval()？

### 设计目的

```python
amp_loader_class = eval(train_cfg["amp_loader_class"])
```

这种设计允许在**配置文件中指定加载器类名**，实现以下好处：

1. **灵活性** - 无需修改代码就可以切换数据加载器
2. **可扩展性** - 可以添加新的加载器实现
3. **配置驱动** - 所有参数都来自配置文件

### 可用的 AMPLoader 类

根据 `datasets/__init__.py`，项目中有多个 AMPLoader 实现：

| 类名 | 文件 | 说明 |
|------|------|------|
| **AMPLoader** | motion_loader.py | 标准 AMP 加载器 |
| **AMPLoaderDisplay** | motion_loader_for_display.py | 用于显示/可视化的加载器 |
| **AMP_Loader_humanoid_12dof** | amp_loader_humanoid_12dof.py | 12 DOF 人形机器人加载器 |

### 使用不同加载器

```python
# 在配置文件中切换
amp_loader_class = "AMPLoader"                    # 标准加载器
# 或
amp_loader_class = "AMP_Loader_humanoid_12dof"   # 12DOF 加载器
```

---

## 📊 完整的导入链

```
┌──────────────────────────────────────┐
│  amp_on_policy_runner.py             │
│  第 38 行                            │
│  from rsl_rl.datasets import *       │
└──────────────┬───────────────────────┘
               │
               ↓
┌──────────────────────────────────────┐
│  rsl_rl/datasets/__init__.py         │
│  第 1 行                             │
│  from .motion_loader import AMPLoader│
└──────────────┬───────────────────────┘
               │
               ↓
┌──────────────────────────────────────┐
│  rsl_rl/datasets/motion_loader.py    │
│  第 44 行                            │
│  class AMPLoader: ...                │
│    - JOINT_POS_SIZE = 20             │
│    - JOINT_VEL_SIZE = 20             │
│    - def __init__(...)               │
└──────────────────────────────────────┘
```

---

## 🔍 类型注解

```python
# amp_on_policy_runner.py 第 112 行
amp_data: AMPLoader = amp_loader_class(...)
         ^^^^^^^^^^^
         这是类型注解
         告诉 IDE 和类型检查器
         amp_data 是 AMPLoader 类型
```

这个类型注解：
- ✅ 帮助 IDE 提供自动补全
- ✅ 便于静态类型检查
- ✅ 改进代码可读性
- ✅ 文档化变量用途

---

## 📁 相关文件位置总结

| 文件 | 位置 | 说明 |
|------|------|------|
| **AMPLoader 定义** | `rsl_rl/datasets/motion_loader.py` (L44) | 核心类定义 |
| **导出接口** | `rsl_rl/datasets/__init__.py` (L1) | 包的公开接口 |
| **使用位置** | `rsl_rl/runners/amp_on_policy_runner.py` (L38, L111) | 导入和使用 |
| **配置指定** | `legged_lab/envs/*/agent_cfg/*.py` | 配置文件中指定类名 |

---

## 🚀 实例化完整过程

```python
# 配置文件中
train_cfg = {
    "amp_loader_class": "AMPLoader",  # 字符串形式
    "amp_motion_files": ["motion1.pkl", "motion2.pkl"],
    "amp_num_preload_transitions": 1000000,
    "motion_fix_wights": True,
}

# amp_on_policy_runner.py 中
# 步骤 1: 获取类对象
amp_loader_class = eval(train_cfg["amp_loader_class"])
# eval("AMPLoader") → <class 'AMPLoader'>

# 步骤 2: 调用构造函数
amp_data = amp_loader_class(
    device="cuda:0",
    time_between_frames=0.01,
    preload_transitions=True,
    num_preload_transitions=1000000,
    motion_files=["motion1.pkl", "motion2.pkl"],
    fix_wights=True,
)

# 结果: amp_data 是一个 AMPLoader 实例
# 可以调用其方法: amp_data.get_observation(), etc.
```

---

## ⚠️ 注意事项

### 1. eval() 的安全性

```python
amp_loader_class = eval(train_cfg["amp_loader_class"])
```

⚠️ 使用 `eval()` 需要确保 `train_cfg["amp_loader_class"]` 是**受信任的来源**

✅ 安全做法：
- 只在内部配置文件中使用
- 验证输入值在允许列表中
- 使用类型检查

### 2. 导入必须在作用域内

```python
# ❌ 错误 - eval() 找不到 AMPLoader
amp_loader_class = eval(train_cfg["amp_loader_class"])

# ✅ 正确 - 已通过 from rsl_rl.datasets import * 导入
from rsl_rl.datasets import *
amp_loader_class = eval(train_cfg["amp_loader_class"])
```

---

## 总结

**`AMPLoader` 指定的位置链**：

1. **类定义**: `rsl_rl/datasets/motion_loader.py` 第 44 行
2. **导出接口**: `rsl_rl/datasets/__init__.py` 第 1 行  
3. **导入使用**: `rsl_rl/runners/amp_on_policy_runner.py` 第 38 行
4. **运行时加载**: `rsl_rl/runners/amp_on_policy_runner.py` 第 111 行 (`eval()`)
5. **配置指定**: 各 agent 配置文件（`amp_loader_class` 参数）

整个过程是：**配置 → eval() 字符串 → 类对象 → 实例化**
