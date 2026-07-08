from isaaclab.utils import configclass
from legged_lab.envs.base.base_env_config import BaseAgentCfg
from rsl_rl.utils.symmetry.symmetry_cfg import RslRlSymmetryCfg
import glob

@configclass
class DexAgentCfg(BaseAgentCfg):
    experiment_name: str = "Dex_walk"
    runner_class_name = "AmpOnPolicyRunner"

    # amp parameter
    amp_reward_coef = 0.3
    amp_loader_class = "AMPLoader"
    motion_fix_wights = True
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_npz/fbxslowwalk1_dexv3_fix/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_npz/fbxslowwalk1_dexv3_fix_0117/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_npz/fbxslowwalk1_dexv3_fix_no_rot/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk&run/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk&run_walk2/*.npz")


    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk&run_slowwalk/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk_slowwalk/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk&run_slowwalk+run/*.npz")

    amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk&run_fix_slowwalk/*.npz")
    # amp_motion_files = glob.glob("legged_lab/envs/Dex/datasets/motion_walk_fix_slowwalk/*.npz")


    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.85
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "AMPPPO_symmetry_break"
        # self.algorithm.class_name = "AMPPPO"
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            mirror_loss_coeff=1.0,
            symmetry_class="sym_tiangong_23dof_matrix",
            # symmetry_class="sym_tiangong_21dof_matrix",
        )
        # self.algorithm.entropy_coef = 0.001

@configclass
class DexRoughAgentCfg(DexAgentCfg):
    experiment_name: str = "Dex_rough"
    wandb_project: str = "Dex_rough"

    # def __post_init__(self):
    #     super().__post_init__()
    #     self.algorithm.class_name = "AMPPPO"
    #     # self.policy.class_name = "ActorCriticRecurrent"
    #     # self.policy.actor_hidden_dims = [256, 256, 128]
    #     # self.policy.critic_hidden_dims = [256, 256, 128]
    #     # self.policy.rnn_hidden_size = 256
    #     # self.policy.rnn_num_layers = 1
    #     # self.policy.rnn_type = "lstm"
