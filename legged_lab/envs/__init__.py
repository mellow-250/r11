from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.Dex.Dex_env import DexEnv
from legged_lab.envs.r11.r11_env import r11Env
from legged_lab.envs.r11_20dof.r11_20dof_env import r11_20dofEnv
from legged_lab.envs.r11_21dof.r11_21dof_env import r11_21dofEnv
from legged_lab.envs.r11_12dof.r11_12dof_env import r11_12dofEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg


from legged_lab.utils.task_registry import task_registry


from legged_lab.envs.Dex.env_cfg.dex_env_cfg import DexEnvCfg, DexRoughEnvCfg
from legged_lab.envs.Dex.agent_cfg.dex_agent_cfg import DexAgentCfg, DexRoughAgentCfg
from legged_lab.envs.r11.env_cfg.r11_env_cfg import r11EnvCfg
from legged_lab.envs.r11.agent_cfg.r11_agent_cfg import r11AgentCfg
from legged_lab.envs.r11_20dof.env_cfg.r11_20dof_env_cfg import r11_20dofEnvCfg
from legged_lab.envs.r11_20dof.agent_cfg.r11_20dof_agent_cfg import r11_20dofAgentCfg
from legged_lab.envs.r11_21dof.env_cfg.r11_21dof_env_cfg import r11_21dofEnvCfg
from legged_lab.envs.r11_21dof.agent_cfg.r11_21dof_agent_cfg import r11_21dofAgentCfg
from legged_lab.envs.r11_12dof.env_cfg.r11_12dof_env_cfg import r11_12dofEnvCfg
from legged_lab.envs.r11_12dof.agent_cfg.r11_12dof_agent_cfg import r11_12dofAgentCfg

task_registry.register("Dex_walk", DexEnv, DexEnvCfg(), DexAgentCfg())
task_registry.register("Dex_walk_rough", DexEnv, DexRoughEnvCfg(), DexRoughAgentCfg())

task_registry.register("r11_walk", r11Env, r11EnvCfg(), r11AgentCfg())
task_registry.register("r11_20dof_walk", r11_20dofEnv, r11_20dofEnvCfg(), r11_20dofAgentCfg())
task_registry.register("r11_21dof_walk", r11_21dofEnv, r11_21dofEnvCfg(), r11_21dofAgentCfg())
task_registry.register("r11_12dof_walk", r11_12dofEnv, r11_12dofEnvCfg(), r11_12dofAgentCfg())