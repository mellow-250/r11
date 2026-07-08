# 关闭对称训练的方法

## 核心原理

在 `rsl_rl/algorithms/ppo.py` 中，对称性的启用判断如下：

```python
# 行 88
use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
```

**即**：只要 `use_data_augmentation` 或 `use_mirror_loss` 任何一个为 `True`，就会使用对称性训练。

---

## 方案对比

### 方案 1️⃣: 改变算法类名（最彻底）

```python
def __post_init__(self):
    super().__post_init__()
    # ❌ 改为
    self.algorithm.class_name = "AMPPPO"
    # ✅ 从
    # self.algorithm.class_name = "AMPPPO_symmetry_break"
    
    # 对称性配置可以删除或保留（都不会被使用）
    # self.algorithm.symmetry_cfg = ...
```

**工作原理**:
- 使用 `AMPPPO` 而不是 `AMPPPO_symmetry_break`
- 完全绕过对称性模块初始化
- 对称性相关代码不会被加载

**代码路径**:
```
AmpOnPolicyRunner.__init__()
  ↓
if self.alg_cfg["class_name"] in ["PPO", "AMPPPO", "AMPPPO_symmetry_break"]:
    # 如果是 AMPPPO，symmetry_cfg 不会被处理
    
if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
    # ← 这个检查会被跳过
    self.alg_cfg["symmetry_cfg"]["_env"] = env
```

**影响**:
- ✅ 完全禁用对称性
- ✅ 节省计算资源
- ✅ 代码最简洁

---

### 方案 2️⃣: 设置 symmetry_cfg = None（推荐）

```python
def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO_symmetry_break"  # 保持原样
    
    # 设置为 None
    self.algorithm.symmetry_cfg = None  # ← 关键改动
```

**工作原理**:
- 保持使用 `AMPPPO_symmetry_break` 算法类
- 但 `symmetry_cfg = None` 时，在初始化中会跳过对称性设置

**代码路径**:
```python
# ppo.py 行 86-102
if symmetry_cfg is not None:  # ← None 时跳过
    # ... 对称性初始化代码
    self.symmetry = symmetry_cfg
else:
    self.symmetry = None  # ← 对称性被禁用
```

**影响**:
- ✅ 完全禁用对称性
- ✅ 保留 AMPPPO_symmetry_break 框架
- ✅ 适合快速开关测试

---

### 方案 3️⃣: 禁用所有对称功能（细粒度控制）

```python
def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO_symmetry_break"
    
    self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=False,  # 禁用数据增强
        use_mirror_loss=False,         # 禁用镜像损失
        mirror_loss_coeff=0.0,         # 镜像损失权重为0
        symmetry_class="sym_r11_23dof_matrix",
    )
```

**工作原理**:
- `use_data_augmentation = False` → 不进行对称数据增强
- `use_mirror_loss = False` → 不计算镜像损失
- 两者都 False 时，`use_symmetry = False`

**代码路径**:
```python
# ppo.py 行 88
use_symmetry = False or False  # = False ✓

# 对称性仍然被初始化，但不会被使用
if not use_symmetry:
    print("Symmetry not used for learning. We will use it for logging instead.")
    # ← 对称性仍在，但只用于日志记录
```

**影响**:
- ✅ 禁用对称性训练
- ⚠️ 对称性框架仍被初始化（略增加开销）
- ✅ 易于快速开启/关闭对称功能
- ✅ 便于 A/B 测试对比

---

## 详细对比表

| 方面 | 方案1<br/>(改算法名) | 方案2<br/>(=None) | 方案3<br/>(禁用标志) |
|------|--------|--------|--------|
| **对称训练** | ❌ 禁用 | ❌ 禁用 | ❌ 禁用 |
| **算法类名** | AMPPPO | AMPPPO_symmetry_break | AMPPPO_symmetry_break |
| **代码改动** | 改 1 行 | 改 1 行 | 改 2 行 | 
| **初始化开销** | 最小 | 最小 | 正常 |
| **计算开销** | 最小 | 最小 | 最小 |
| **框架完整性** | 不完整 | 保留 | 保留 |
| **易于测试** | 一般 | ⭐⭐⭐ | ⭐⭐⭐ |
| **推荐指数** | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ |

---

## 🎯 推荐方案

### 对于快速测试：**方案 2**（设置为 None）

```python
def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO_symmetry_break"
    self.algorithm.symmetry_cfg = None  # ← 一行代码禁用对称性
```

**优点**:
- ✅ 一行代码改动
- ✅ 保留框架一致性
- ✅ 快速开启/关闭切换
- ✅ 便于 A/B 测试

### 对于生产环境：**方案 1**（改算法名）

```python
def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO"  # 不使用对称性
    # 删除或注释掉 symmetry_cfg
```

**优点**:
- ✅ 完全不加载对称性代码
- ✅ 最小化资源占用
- ✅ 代码最清晰

---

## 验证是否成功禁用

### 检查 1: 日志输出

运行训练时，如果看到以下输出，说明对称性已禁用：

```
# 如果看不到这个日志，对称性就被禁用了
"Symmetry not used for learning. We will use it for logging instead."

# 或者直接看 self.symmetry 是否为 None
```

### 检查 2: 代码检查

```python
# 在 AmpOnPolicyRunner.learn() 中添加
print(f"Symmetry module: {self.alg.symmetry}")
# 输出应该是 None

print(f"Symmetry config: {self.alg_cfg.get('symmetry_cfg')}")
# 输出应该是 None
```

### 检查 3: 监听损失函数

在 TensorBoard 中：
- ❌ 如果看到 `Loss/symmetry` 或 `Loss/mirror_loss`，说明对称性仍在使用
- ✅ 如果看不到这些损失，说明对称性已禁用

---

## 对称性的影响

### 启用对称性时的训练过程

```
Rollout
  ↓
数据增强（对称化）← use_data_augmentation
  ↓
镜像损失计算 ← use_mirror_loss
  ↓
总损失 = PPO损失 + 镜像损失 × mirror_loss_coeff
  ↓
梯度更新
```

### 禁用对称性时的训练过程

```
Rollout
  ↓
✓ 不进行数据增强
✓ 不计算镜像损失
  ↓
总损失 = PPO损失 (仅此而已)
  ↓
梯度更新
```

---

## 代码位置参考

### 相关文件

| 文件 | 位置 | 说明 |
|------|------|------|
| 配置文件 | `legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py` | 设置算法类和对称性配置 |
| 算法初始化 | `rsl_rl/algorithms/ppo.py` (86-102) | 对称性初始化逻辑 |
| 对称性检查 | `rsl_rl/algorithms/ppo.py` (88) | 判断是否使用对称性 |
| 数据增强 | `rsl_rl/algorithms/ppo.py` (249) | 执行数据增强 |
| 镜像损失 | `rsl_rl/algorithms/ppo.py` (370) | 计算镜像损失 |

---

## 完整修改示例

### 原始代码

```python
# legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py

def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO_symmetry_break"
    self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True,
        use_mirror_loss=False,
        mirror_loss_coeff=1.0,
        symmetry_class="sym_r11_23dof_matrix",
    )
```

### 禁用对称性（方案2 - 推荐）

```python
# legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py

def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO_symmetry_break"
    self.algorithm.symmetry_cfg = None  # ← 禁用对称性
```

### 禁用对称性（方案1）

```python
# legged_lab/envs/r11/agent_cfg/r11_agent_cfg.py

def __post_init__(self):
    super().__post_init__()
    self.algorithm.class_name = "AMPPPO"  # ← 改为不带对称性的算法
    # self.algorithm.symmetry_cfg 删除或注释掉
```

---

## 总结

| 需求 | 推荐方案 | 代码修改 |
|------|---------|--------|
| 快速关闭对称性 | 方案2 | `self.algorithm.symmetry_cfg = None` |
| 永久关闭对称性 | 方案1 | 改为 `"AMPPPO"` |
| 细粒度调整 | 方案3 | 改 `use_data_augmentation` 和 `use_mirror_loss` |

**最简单的做法**：将这一行改为 `None`

```python
self.algorithm.symmetry_cfg = None
```

就可以完全禁用对称性训练！ 🚀
