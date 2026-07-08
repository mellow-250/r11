# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from Isaac Lab Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

import argparse
import os
import time

import torch
import re
import numpy as np
import onnx
from isaaclab.app import AppLauncher
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner
from rsl_rl.utils.symmetry import *

from legged_lab.utils import task_registry

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")

parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")

# ========== 相机跟随参数 ==========
parser.add_argument(
    "--follow_robot_camera",
    action="store_true",
    default=False,
    help="Follow a robot with the viewer camera (only works in non-headless mode).",
)
parser.add_argument("--camera_follow_env_id", type=int, default=0, help="Environment index to follow.")
parser.add_argument("--camera_follow_offset_x", type=float, default=3.0, help="Camera offset x in robot yaw frame.")
parser.add_argument("--camera_follow_offset_y", type=float, default=-3.0, help="Camera offset y in robot yaw frame.")
parser.add_argument("--camera_follow_offset_z", type=float, default=2.5, help="Camera offset z in world frame.")
parser.add_argument("--camera_follow_lookahead", type=float, default=-0.5, help="Look-ahead distance in robot yaw frame.")
# ===================================

# ========== 视频录制参数 ==========
parser.add_argument("--record_video", action="store_true", default=False,
                    help="Record simulation to video file")
parser.add_argument("--video_path", type=str, default="output.mp4",
                    help="Path to save the recorded video file")
parser.add_argument("--video_length", type=float, default=10.0,
                    help="Length of the video recording in seconds")
# ===================================

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# ========== 录制时强制启用渲染（必须在 AppLauncher 之前处理 headless） ==========
if args_cli.record_video:
    args_cli.headless = False  # 必须关闭 headless 才能渲染
# ==============================================

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ========== 录制时设置 offscreen 渲染（适用于无显示器服务器） ==========
if args_cli.record_video and args_cli.headless is False:
    import carb
    carb_settings = carb.settings.get_settings()
    carb_settings.set_bool("/app/renderer/headless", False)
    carb_settings.set_bool("/app/renderer/offscreen", True)
# ======================================================================

# Defer heavy Omniverse / IsaacLab imports until after SimulationApp is instantiated
from isaaclab.utils.math import quat_apply, quat_conjugate
# from legged_lab.assets.tg_evt_marathon2.tiangong import DEX_V3_CFG, D3_ACTION_SCALE
from isaaclab.assets import Articulation
from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path
from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils.cli_args import update_rsl_rl_cfg
# from legged_lab.assets.tiangong2dex_urdf.tiangong import DEX_V3_CFG, D3_ACTION_SCALE
# from legged_lab.assets.EVT2.tiangong import DEX_V3_CFG, D3_ACTION_SCALE  # ← 之前用错了！写入了 TienKung 的参数
# from legged_lab.assets.tg_evt_marathon2.tiangong import DEX_V3_CFG, D3_ACTION_SCALE

# from legged_lab.assets.tiangong2dex_urdf_evt.tiangong import DEX_V3_CFG, D3_ACTION_SCALE
from isaaclab.assets import Articulation

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.utils.cli_args import update_rsl_rl_cfg


# ----------------- ONNX metadata 工具函数 ----------------- #

def list_to_str(x):
    """把 list/ndarray 展成逗号分隔的字符串，方便写进 ONNX metadata。"""
    return ",".join(str(float(v)) for v in np.array(x).ravel())


def set_metadata(model, key, value: str):
    prop = model.metadata_props.add()
    prop.key = key
    prop.value = value


def add_metadata_to_onnx(onnx_path: str, env):
    """从 env 里 robot.cfg.actuators 抽出 per-DOF 的 default_pos / kp / kd / action_scale，
    严格按 joint_names 的顺序写进 ONNX metadata。
    """
    robot: Articulation = env.scene["robot"]

    # 关节名（lab 端真正的 DOF 顺序）
    joint_names = list(robot.joint_names)
    num_dofs = len(joint_names)

    # 1) 默认关节角度：直接用 Articulation 的 default_joint_pos（已经是 DOF 顺序）
    default_joint_pos = robot.data.default_joint_pos[0].cpu().numpy()  # [num_dofs]

    # 2) 初始化 per-DOF kp / kd / action_scale，全都按 joint_names 排
    joint_stiffness = np.zeros(num_dofs, dtype=float)
    joint_damping = np.zeros(num_dofs, dtype=float)
    action_scale = np.ones(num_dofs, dtype=float)

    # 3) 从 robot 自身的 actuator 配置（robot.cfg.actuators）解析正则，
    #    不再依赖硬编码的外部 DEX_V3_CFG
    robot_actuators = robot.cfg.actuators  # dict[str, ImplicitActuatorCfg]
    for actuator_cfg in robot_actuators.values():
        stiff_cfg = actuator_cfg.stiffness
        damp_cfg = actuator_cfg.damping
        effort_cfg = actuator_cfg.effort_limit_sim
        patterns = actuator_cfg.joint_names_expr  # list[str]，正则或精确名

        for pattern in patterns:
            r = re.compile(pattern)
            for i, name in enumerate(joint_names):
                if not r.match(name):
                    continue

                # stiffness：dict 时用字典 key 的正则去匹配关节名
                if isinstance(stiff_cfg, dict):
                    k = 0.0
                    for stiff_pattern, stiff_val in stiff_cfg.items():
                        if re.compile(stiff_pattern).match(name):
                            k = stiff_val
                            break
                else:
                    k = stiff_cfg

                # damping：dict 时用字典 key 的正则去匹配关节名
                if isinstance(damp_cfg, dict):
                    d = 0.0
                    for damp_pattern, damp_val in damp_cfg.items():
                        if re.compile(damp_pattern).match(name):
                            d = damp_val
                            break
                else:
                    d = damp_cfg

                # effort：dict 时用字典 key 的正则去匹配关节名
                if isinstance(effort_cfg, dict):
                    e = 0.0
                    for eff_pattern, eff_val in effort_cfg.items():
                        if re.compile(eff_pattern).match(name):
                            e = eff_val
                            break
                else:
                    e = effort_cfg

                s_val = float(k) if isinstance(k, (int, float)) else 0.0
                a = 0.25 if (e > 0 and s_val > 0) else 1.0

                joint_stiffness[i] = float(k)
                joint_damping[i] = float(d)
                action_scale[i] = float(a)

    # 4) 写进 ONNX metadata（全是 joint_names 顺序）
    model = onnx.load(onnx_path)

    set_metadata(model, "joint_names", ",".join(joint_names))
    set_metadata(model, "default_joint_pos", list_to_str(default_joint_pos))
    set_metadata(model, "joint_stiffness", list_to_str(joint_stiffness))
    set_metadata(model, "joint_damping", list_to_str(joint_damping))
    set_metadata(model, "action_scale", list_to_str(action_scale))

    onnx.save(model, onnx_path)
    print(f"[INFO] Metadata written to {onnx_path}")


def build_exported_onnx_name(resume_path: str) -> str:
    """Build a stable ONNX filename from the run directory and checkpoint id."""
    run_name = os.path.basename(os.path.dirname(resume_path))
    checkpoint_stem = os.path.splitext(os.path.basename(resume_path))[0]
    match = re.match(r"model_(.+)", checkpoint_stem)
    checkpoint_id = match.group(1) if match else checkpoint_stem
    return f"{run_name}_{checkpoint_id}.onnx"


def select_existing_names(available_names, candidates, label):
    available = set(available_names)
    for names in candidates:
        if all(name in available for name in names):
            return names
    raise ValueError(
        f"Could not find matching {label} names. "
        f"Tried {candidates}. Available names: {list(available_names)}"
    )

def _capture_frame():
    """
    从 Isaac Sim 主视口捕获当前帧的 RGB 图像。
    返回 numpy 数组 (H, W, 4) uint8，失败时返回 None。
    参考 rl_amp-main 项目的实现。
    """
    from threading import Event

    try:
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_buffer

        viewport = get_active_viewport()
        if viewport is None:
            from omni.kit.viewport.utility import get_viewport_from_window_name
            viewport = get_viewport_from_window_name("Viewport")
        if viewport is None:
            return None

        result = [None]
        event = Event()

        def on_captured(buffer, buffer_size, width, height, byte_format):
            import ctypes
            try:
                arr = np.frombuffer(buffer, dtype=np.uint8).reshape((height, width, 4))
            except TypeError:
                ptr = ctypes.pythonapi.PyCapsule_GetPointer(buffer, None)
                buf = (ctypes.c_uint8 * buffer_size).from_address(ptr)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
            result[0] = arr
            event.set()

        capture_viewport_to_buffer(viewport, on_captured, is_hdr=False)

        import omni.kit.app
        for _ in range(10):
            if event.is_set():
                break
            omni.kit.app.get_app().update()
        else:
            event.wait(timeout=1.0)

        return result[0]

    except Exception:
        pass

    # Fallback: 使用 capture_viewport_to_file 方法
    try:
        import tempfile
        import imageio.v3 as iio
        from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

        viewport = get_active_viewport()
        if viewport is None:
            return None

        tmp_path = os.path.join(tempfile.gettempdir(), "isaac_frame.png")
        capture_viewport_to_file(viewport, tmp_path, is_hdr=False)

        for _ in range(20):
            if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                break
            time.sleep(0.01)

        if os.path.exists(tmp_path):
            frame = iio.imread(tmp_path)
            os.remove(tmp_path)
            return frame
    except Exception:
        pass

    return None


def _set_camera_to_robot_body(env, env_id=0, offset_xyz=(-3.0, 0.0, 1.5), lookahead=1.0):
    """
    将视口摄像机对准机器人的实际身体位置（跟随 yaw 旋转）。
    使用 env.sim.set_camera_view，与 Xvision 一致。
    """
    if env_id < 0 or env_id >= env.num_envs:
        return

    root_state = env.robot.data.root_state_w[env_id].detach().cpu().numpy()
    root_pos = root_state[:3]
    root_quat = root_state[3:7]

    # 计算 yaw 角
    w, x, y, z = root_quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))

    off_x, off_y, off_z = offset_xyz
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    eye = np.array([
        root_pos[0] + cos_yaw * off_x - sin_yaw * off_y,
        root_pos[1] + sin_yaw * off_x + cos_yaw * off_y,
        root_pos[2] + off_z,
    ], dtype=np.float32)

    target_z = root_pos[2] + 0.4
    horizontal_distance = float(
        np.hypot(
            (root_pos[0] + cos_yaw * lookahead) - eye[0],
            (root_pos[1] + sin_yaw * lookahead) - eye[1],
        )
    )
    eye[2] = max(eye[2], target_z + horizontal_distance)

    target = np.array([
        root_pos[0] + cos_yaw * lookahead,
        root_pos[1] + sin_yaw * lookahead,
        target_z,
    ], dtype=np.float32)

    if not hasattr(_set_camera_to_robot_body, "_called_once"):
        _set_camera_to_robot_body._called_once = True
        print(f"[CAMERA] eye={eye.tolist()}, target={target.tolist()}, yaw={yaw:.3f}")
    env.sim.set_camera_view(eye=eye.tolist(), target=target.tolist())


def play():
    runner: OnPolicyRunner
    env_cfg: BaseEnvCfg  # noqa:F405

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)
    env_cfg.device = "cpu"  # enable drag

    env_cfg.domain_rand.action_delay.enable = False

    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.events.push_robot = None
    env_cfg.scene.max_episode_length_s = 40.0
    env_cfg.scene.num_envs = 1
    env_cfg.scene.env_spacing = 2.5
    env_cfg.commands.ranges.lin_vel_x = (0.1,0.1)
    env_cfg.commands.ranges.lin_vel_y = (0.1, 0.1)
    # env_cfg.commands.ranges.heading = (-0.5, 0.5)
    env_cfg.commands.rel_standing_envs = 0.
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    env_cfg.scene.terrain_generator = None
    env_cfg.scene.terrain_type = "plane"

    if env_cfg.scene.terrain_generator is not None:
        env_cfg.scene.terrain_generator.num_rows = 2
        env_cfg.scene.terrain_generator.num_cols = 2
        env_cfg.scene.terrain_generator.curriculum = False
        # env_cfg.scene.terrain_generator.difficulty_range = (0.4, 0.4)

    # ========== 录制模式：覆盖设置为单个环境 ==========
    if args_cli.record_video:
        env_cfg.scene.num_envs = 1
        env_cfg.scene.max_episode_length_s = args_cli.video_length + 2.0
    # ================================================

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.seed = agent_cfg.seed

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)

    robot: Articulation = env.scene["robot"]
    joint_names = list(robot.joint_names)
    # # default_joint_pos = robot.joint_pos[0].cpu().numpy().tolist()
    # # joint_stiffness = robot.ctrl_stiffness[0].cpu().numpy().tolist()
    # # joint_damping   = robot.ctrl_damping[0].cpu().numpy().tolist()
    # # action_scale = float(robot.cfg.control.action_scale)

    # # robot: Articulation = env.scene["robot"]
    # # 关节名字（DOF 顺序）
    # # try:
    #     # 新版 Isaac Lab 直接有 joint_names
    # # joint_names = robot.joint_names
    # # except AttributeError:
    #     # 如果没有，就从 PhysX 视图拿
    #     # joint_names = robot.root_physx_view.get_dof_names().tolist()
    # print("\n========== Joint order used by env (dof_pos/dof_vel/actions) ==========")
    # for i, name in enumerate(joint_names):
    #     print(f"{i:2d}: {name}")
    # print("====================================================================\n")

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.resume_path is not None:
        resume_path = args_cli.resume_path
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Loading experiment from directory: {resume_path}")
    log_dir = os.path.dirname(resume_path)

    # runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # runner.load(resume_path, load_optimizer=False)
    runner_class: OnPolicyRunner | AmpOnPolicyRunner = eval(agent_cfg.runner_class_name)
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    onnx_filename = build_exported_onnx_name(resume_path)
    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(
        runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename=onnx_filename
    )
    onnx_path = os.path.join(export_model_dir, onnx_filename)
    add_metadata_to_onnx(onnx_path, env)

    # ======= 读取一次 ONNX，检查 metadata 内容 =======
    model = onnx.load(onnx_path)
    meta = {p.key: p.value for p in model.metadata_props}

    print("\n========== ONNX metadata keys ==========")
    for k in meta.keys():
        print("  ", k)
    print("========================================\n")

    # 解析 joint_names
    joint_names_meta = meta["joint_names"].split(",")
    print("joint_names (from ONNX metadata):")
    for i, name in enumerate(joint_names_meta):
        print(f"{i:2d}: {name}")
    print()

    # 解析几个向量，并打印长度和前几个元素看一下
    def parse_float_list(s):
        return [float(x) for x in s.split(",") if x.strip() != ""]

    default_pos_meta = parse_float_list(meta["default_joint_pos"])
    kp_meta = parse_float_list(meta["joint_stiffness"])
    kd_meta = parse_float_list(meta["joint_damping"])
    act_scale_meta = parse_float_list(meta["action_scale"])

    print("\n========== ONNX Metadata: default_joint_pos ==========")
    print(default_pos_meta)
    print("======================================================\n")

    print("========== ONNX Metadata: joint_stiffness (kp) ==========")
    print(kp_meta)
    print("=========================================================\n")

    print("========== ONNX Metadata: joint_damping (kd) ==========")
    print(kd_meta)
    print("========================================================\n")

    print("========== ONNX Metadata: action_scale ==========")
    print(act_scale_meta)
    print("================================================\n")

    if not args_cli.headless:
        from legged_lab.utils.keyboard import Keyboard

        keyboard = Keyboard(env)  # noqa:F841

    # ========== 初始化视频录制器 ==========
    video_writer = None
    if args_cli.record_video:
        try:
            import imageio
            fps = int(1.0 / env.step_dt)  # 使用 env 的真实控制频率
            log_video_path = os.path.join(log_dir, os.path.basename(args_cli.video_path))
            video_writer = imageio.get_writer(log_video_path, fps=fps)
            print(f"[INFO] Recording video to {log_video_path} (fps={fps}, length={args_cli.video_length}s)")
        except ImportError:
            print("[ERROR] imageio not installed. Install: pip install imageio[ffmpeg]")
            return
    # ===================================

    # ========== 录制模式：根据 env_origin 固定机位 ==========
    if args_cli.record_video:
        for _ in range(20):
            simulation_app.update()
        origin = env.scene.env_origins[0]
        target_pos = (float(origin[0]), float(origin[1]), float(origin[2]) + 0.5)
        cam_eye = (float(origin[0]) + 8.0, float(origin[1]) - 6.0, float(origin[2]) + 6.0)
        env.sim.set_camera_view(eye=cam_eye, target=target_pos)
        print(f"[INFO] Camera positioned: eye={cam_eye}, target={target_pos}")
    # =======================================================================

    obs, _ = env.get_observations()

    ankle_roll_body_ids = torch.as_tensor(env.feet_body_ids, device=env.device, dtype=torch.long)
    ankle_roll_sensor_ids = torch.as_tensor(env.feet_cfg.body_ids, device=env.device, dtype=torch.long)
    ankle_roll_body_names = select_existing_names(
        env.robot.data.body_names,
        [
            ["ankle_roll_l_link", "ankle_roll_r_link"],
            ["left_ankle_roll_link", "right_ankle_roll_link"],
        ],
        "ankle roll body",
    )
    knee_joint_ids, _ = robot.find_joints(
        name_keys=select_existing_names(
            robot.joint_names,
            [
                ["knee_pitch_l_joint", "knee_pitch_r_joint"],
                ["left_knee_pitch_joint", "right_knee_pitch_joint"],
            ],
            "knee joint",
        ),
        preserve_order=True,
    )
    knee_joint_ids = torch.as_tensor(knee_joint_ids, device=env.device, dtype=torch.long)
    knee_joint_names = [robot.joint_names[i] for i in knee_joint_ids.cpu().tolist()]
    prev_ankle_roll_contact = (
        torch.max(
            torch.norm(env.contact_sensor.data.net_forces_w_history[0, :, ankle_roll_sensor_ids], dim=-1),
            dim=0,
        )[0]
        > 0.5
    ).clone()


    # symmetry_class = eval(agent_cfg.algorithm.symmetry_cfg.symmetry_class)
    # symmetry_module = symmetry_class(env.device)

    from legged_lab.envs.Dex.Dex_env import DexEnv
    env: DexEnv
    import math

    count = 0
    frame_idx = 0
    step_count = 0
    max_steps = int(args_cli.video_length / env.step_dt) if args_cli.record_video else float('inf')

    enable_follow_camera = (not args_cli.headless) and args_cli.follow_robot_camera
    if enable_follow_camera:
        print(f"[INFO] Follow camera enabled (env_id={args_cli.camera_follow_env_id}).")
    else:
        print("[INFO] Camera follow NOT enabled. Use --follow_robot_camera to enable it.")

    # printed_once = False
    while simulation_app.is_running():
        frame_idx += 1
        step_count += 1
        if enable_follow_camera:
            _set_camera_to_robot_body(
                env,
                env_id=int(args_cli.camera_follow_env_id),
                offset_xyz=(
                    float(args_cli.camera_follow_offset_x),
                    float(args_cli.camera_follow_offset_y),
                    float(args_cli.camera_follow_offset_z),
                ),
                lookahead=float(args_cli.camera_follow_lookahead),
            )
        # stand and walk
        count = (count + 1) % 2000
        if count < 500:
            vx = 0.8
            # vy = 0.5
        else:
            vx = 0.0

        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)

        # 在 step() 之后设置 command，因为 step() 内部会调用 compute() 重新采样并覆盖
        env.command_generator.vel_command_b[:, 0] = vx
        env.command_generator.vel_command_b[:, 1] = 0.
        env.command_generator.vel_command_b[:, 2] = 0.
        env.command_generator.command[:, 0] = vx
        env.command_generator.command[:, 1] = 0.
        env.command_generator.command[:, 2] = 0.
        # 重新获取观测，确保 command 生效
        obs, _ = env.get_observations()
        # ===== 写 log 到 txt（两位小数） =====
        # with open("debug_log.txt", "a") as f:
        #     cmd = env.command_generator.command[0].cpu().numpy()
        #     base_lin_vel = env.robot.data.root_lin_vel_b[0].cpu().numpy()

        #     cmd_str = f"[{cmd[0]:.2f}, {cmd[1]:.2f}, {cmd[2]:.2f}]"
        #     f.write(f"cmd: {cmd_str}, base_vx: {base_lin_vel[0]:.2f}\n")
        # ====================================
        # if not printed_once:
        #     # Isaac Lab 里的关节状态，一般就挂在 articulation.data 上
        #     dof_pos = robot.data.joint_pos[0].cpu().numpy()  # 第 0 个 env
        #     dof_vel = robot.data.joint_vel[0].cpu().numpy()

        #     print("\n========== First env: dof_pos / dof_vel / action ==========")
        #     for i, name in enumerate(joint_names):
        #         # 注意 actions shape 一般是 [num_env, action_dim]，且 action_dim == num_dof 或子集
        #         act_val = actions[0, i].item() if i < actions.shape[1] else float('nan')
        #         print(
        #             f"{i:2d}: {name:30s} | "
        #             f"q = {dof_pos[i]: .4f} | dq = {dof_vel[i]: .4f} | act = {act_val: .4f}"
        #         )
        #     print("===========================================================\n")
        #     printed_once = True

        # ===== 视频录制：每帧重新定位固定机位 + 捕获 =====
        if args_cli.record_video and video_writer is not None:
            origin = env.scene.env_origins[0]
            target_pos = (float(origin[0]), float(origin[1]), float(origin[2]) + 0.5)
            cam_eye = (float(origin[0]) + 8.0, float(origin[1]) - 6.0, float(origin[2]) + 6.0)
            env.sim.set_camera_view(eye=cam_eye, target=target_pos)

            frame = _capture_frame()
            if frame is not None:
                video_writer.append_data(frame)

            if step_count >= max_steps:
                break
        ankle_roll_contact = (
            torch.max(
                torch.norm(env.contact_sensor.data.net_forces_w_history[0, :, ankle_roll_sensor_ids], dim=-1),
                dim=0,
            )[0]
            > 0.5
        )
        touchdown = ankle_roll_contact & (~prev_ankle_roll_contact)
        if torch.any(touchdown):
            root_pos_w = env.robot.data.root_state_w[0, 0:3]
            root_quat_w = env.robot.data.root_state_w[0, 3:7]
            ankle_roll_pos_w = env.robot.data.body_state_w[0, ankle_roll_body_ids, :3]
            ankle_roll_pos_b = quat_apply(
                quat_conjugate(root_quat_w).unsqueeze(0).repeat(ankle_roll_pos_w.shape[0], 1),
                ankle_roll_pos_w - root_pos_w.unsqueeze(0),
            )
            ankle_roll_x_dist = ankle_roll_pos_b[:, 0]
            front_idx = int(torch.argmax(ankle_roll_x_dist).item())
            rear_idx = int(torch.argmin(ankle_roll_x_dist).item())
            touchdown_links = [
                ankle_roll_body_names[i] for i, is_touchdown in enumerate(touchdown.tolist()) if is_touchdown
            ]
            knee_angles = env.robot.data.joint_pos[0, knee_joint_ids]
            print(
                f"[frame {frame_idx}] touchdown={touchdown_links} | "
                f"front_foot={ankle_roll_body_names[front_idx]} x={ankle_roll_x_dist[front_idx].item():.6f}, "
                f"rear_foot={ankle_roll_body_names[rear_idx]} x={ankle_roll_x_dist[rear_idx].item():.6f}, "
                f"{ankle_roll_body_names[0]}.x_b={ankle_roll_x_dist[0].item():.6f}, "
                f"{ankle_roll_body_names[1]}.x_b={ankle_roll_x_dist[1].item():.6f}, "
                f"{knee_joint_names[0]}={knee_angles[0].item():.6f}, "
                f"{knee_joint_names[1]}={knee_angles[1].item():.6f}"
            )
        prev_ankle_roll_contact = ankle_roll_contact.clone()
        # if count % print_interval == 0:
        #     force_w = env.contact_sensor.data.net_forces_w[0, left_foot_id]  # [fx, fy, fz], world frame
        #     force_norm = torch.norm(force_w).item()
        #     print(
        #         f"ankle_roll_l_link force_w = "
        #         f"[{force_w[0].item():.3f}, {force_w[1].item():.3f}, {force_w[2].item():.3f}] "
        #         f"| norm = {force_norm:.3f}"
        #     )
        # obs_m = symmetry_module.mirror_obs_history(obs, symmetry_module.policy_history, symmetry_module.mirror_policy_obs)
        # obs_r = obs.reshape(1, symmetry_module.policy_history, -1)
        # obs_r_m = obs_m.reshape(1, symmetry_module.policy_history, -1)
        # # diff_L2 = (obs_r - obs_r_m).norm(dim=-1)[:,-1]
        # diff_L2 = (obs_r - obs_r_m)[:, :, 9:9 + env.robot.num_joints].norm(dim=-1)[:, -1]  # 最新的obs在最后
        # print("obs symmetry diff:", diff_L2[0].item())

    # ===== 关闭视频录制器 =====
    if video_writer is not None:
        video_writer.close()
        print(f"[INFO] Video saved!")
    # ==========================

if __name__ == "__main__":
    play()
    simulation_app.close()