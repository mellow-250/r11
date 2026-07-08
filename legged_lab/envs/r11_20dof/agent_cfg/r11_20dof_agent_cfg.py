import glob

from isaaclab.utils import configclass

from legged_lab.envs.base.base_env_config import BaseAgentCfg
from rsl_rl.utils.symmetry.symmetry_cfg import RslRlSymmetryCfg


@configclass
class r11_20dofAgentCfg(BaseAgentCfg):
    experiment_name: str = "r11_20dof_walk"
    runner_class_name = "AmpOnPolicyRunner"

    amp_reward_coef = 0.3
    amp_loader_class = "AMPLoader_r11"
    motion_fix_wights = True
    amp_motion_files = glob.glob("legged_lab/envs/r11/datasets/20/*.npz")
    
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.85
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "AMPPPO_symmetry_break"
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            mirror_loss_coeff=1.0,
            symmetry_class="sym_r11_20dof_matrix",
        )


@configclass
class r11_20dofRoughAgentCfg(r11_20dofAgentCfg):
    experiment_name: str = "r11_20dof_rough"
    wandb_project: str = "r11_20dof_rough"
