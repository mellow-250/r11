

#pkl转npz
python legged_lab/scripts/retarget/dataset_retarget.py --robot r11_29dof --input_dir motion/pkl/ --output_dir motion/npz/29/ --config_file legged_lab/scripts/retarget/config/r11_29dof.yaml 

  #单个数据转换、切割
  python3 legged_lab/scripts/retarget/dataset_retarget.py \
    --robot g1 \
    --input_file /path/to/in.pkl \
    --output_file /path/to/out.npz \
    --config_file scripts/tools/retarget/config/g1_29dof.yaml \
    --loop clamp \
    --start_frame 100 \
    --end_frame 800

#训练  
python legged_lab/scripts/train.py --task=r11_walk  --headless --logger=tensorboard --num_envs=8192
python legged_lab/scripts/play.py --task=r11_walk  --num_envs=1

# 指定GPU卡号运行
CUDA_VISIBLE_DEVICES=1 python robolab/scripts/rsl_rl/train.py --task=Atom01-BeyondMimic --headless --logger=tensorboard --num_envs=8192
#多卡
python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 robolab/scripts/rsl_rl/train.py --task=Atom01-AMP --headless --logger=tensorboard --num_envs=8192 --distributed

#sim2sim
python sim2sim/sim2sim_amp_20dof.py   --policy  /home/mig/run/r11_a2/logs/r11_20dof_walk/20260603_091339/exported/20260603_091339_26000.onnx

