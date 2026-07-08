from isaaclab.utils import configclass
from legged_lab.envs.base.base_env_config import BaseAgentCfg
from rsl_rl.utils.symmetry.symmetry_cfg import RslRlSymmetryCfg
import glob

@configclass
class Dex_12dof_no_amp_sym_AgentCfg(BaseAgentCfg):
    experiment_name: str = "Dex_walk_12dof_no_amp_sym"
    runner_class_name = "OnPolicyRunner"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.001

@configclass
class Dex_12dof_no_sym_AgentCfg(BaseAgentCfg):
    experiment_name: str = "Dex_walk_12dof_no_sym"
    runner_class_name = "AmpOnPolicyRunner"

    # amp parameter
    amp_reward_coef = 0.3
    amp_loader_class = "AMP_Loader_humanoid_12dof"
    motion_fix_wights = False
    amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_npz/fbxslowwalk1_dexv3_fix/*.npz")
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.9
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "AMPPPO_symmetry_break"
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=False,
            mirror_loss_coeff=1.0,
            symmetry_class="sym_tiangong_12dof_matrix",
        )
        self.algorithm.entropy_coef = 0.001

@configclass
class Dex_12dof_AgentCfg(BaseAgentCfg):
    experiment_name: str = "Dex_walk_12dof"
    runner_class_name = "AmpOnPolicyRunner"

    # amp parameter
    amp_reward_coef = 0.3
    amp_loader_class = "AMP_Loader_humanoid_12dof"
    motion_fix_wights = False
    amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_npz/fbxslowwalk1_dexv3_fix/*.npz")
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.9
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "AMPPPO_symmetry_break"
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            mirror_loss_coeff=1.0,
            symmetry_class="sym_tiangong_12dof_matrix",
        )
        self.algorithm.entropy_coef = 0.001
