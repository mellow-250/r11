# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.

"""sim2sim for r11_12dof_walk: run the 12-DOF (legs only) ONNX policy in MuJoCo.

Joint order matches the IsaacSim training order (left/right interleaved, BFS):
    0: left_hip_pitch    1: right_hip_pitch
    2: left_hip_roll     3: right_hip_roll
    4: left_hip_yaw      5: right_hip_yaw
    6: left_knee_pitch   7: right_knee_pitch
    8: left_ankle_pitch  9: right_ankle_pitch
   10: left_ankle_roll  11: right_ankle_roll

Policy obs (45-dim per step, 10-step history = 450):
    ang_vel(3) + projected_gravity(3) + command(3) + joint_pos(12) + joint_vel(12) + action(12)
"""

import argparse
import os
import sys
import time

import mujoco
import mujoco_viewer
import numpy as np
import onnxruntime as ort


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(
    REPO_ROOT, "legged_lab/assets/r11_a2_12dof/r11_a2_12dof.xml"
)


# IsaacSim training joint order (interleaved left/right, BFS traversal)
TRAIN_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]

# Default joint positions (from SLS_R11_A2_12DOF_CFG.init_state.joint_pos)
DEFAULT_JOINT_POS = np.array(
    [
        0.1,    # left_hip_pitch
        -0.1,   # right_hip_pitch
        0.0,    # left_hip_roll
        0.0,    # right_hip_roll
        0.0,    # left_hip_yaw
        0.0,    # right_hip_yaw
        -0.3,   # left_knee_pitch
        0.3,    # right_knee_pitch
        -0.2,   # left_ankle_pitch
        -0.2,   # right_ankle_pitch
        0.0,    # left_ankle_roll
        0.0,    # right_ankle_roll
    ],
    dtype=np.float64,
)

INIT_BASE_POS = np.array([0.0, 0.0, 1.016], dtype=np.float64)
INIT_BASE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

# PD gains from SLS_R11_A2_12DOF_CFG.actuators
#   hip:  Kp=260, Kd=6,  effort=168
#   knee: Kp=230, Kd=8,  effort=168
#   ankle:Kp=200, Kd=5,  effort=96
STIFFNESS = np.array(
    [
        260.0,  # left_hip_pitch
        260.0,  # right_hip_pitch
        260.0,  # left_hip_roll
        260.0,  # right_hip_roll
        260.0,  # left_hip_yaw
        260.0,  # right_hip_yaw
        230.0,  # left_knee_pitch
        230.0,  # right_knee_pitch
        200.0,  # left_ankle_pitch
        200.0,  # right_ankle_pitch
        200.0,  # left_ankle_roll
        200.0,  # right_ankle_roll
    ],
    dtype=np.float64,
)

DAMPING = np.array(
    [
        6.0,   # left_hip_pitch
        6.0,   # right_hip_pitch
        6.0,   # left_hip_roll
        6.0,   # right_hip_roll
        6.0,   # left_hip_yaw
        6.0,   # right_hip_yaw
        8.0,   # left_knee_pitch
        8.0,   # right_knee_pitch
        5.0,   # left_ankle_pitch
        5.0,   # right_ankle_pitch
        5.0,   # left_ankle_roll
        5.0,   # right_ankle_roll
    ],
    dtype=np.float64,
)

EFFORT_LIMITS = np.array(
    [
        168.0,  # left_hip_pitch
        168.0,  # right_hip_pitch
        168.0,  # left_hip_roll
        168.0,  # right_hip_roll
        168.0,  # left_hip_yaw
        168.0,  # right_hip_yaw
        168.0,  # left_knee_pitch
        168.0,  # right_knee_pitch
        96.0,   # left_ankle_pitch
        96.0,   # right_ankle_pitch
        96.0,   # left_ankle_roll
        96.0,   # right_ankle_roll
    ],
    dtype=np.float64,
)

COMMAND_LIMITS = np.array(
    [
        [-0.5, 1.2],
        [-0.8, 0.8],
        [-0.8, 0.8],
    ],
    dtype=np.float64,
)


class SimToSimCfg:
    """Parameters that must stay aligned with r11_12dof_walk training."""

    class sim:
        sim_duration = 10000000
        num_action = 12
        num_obs_per_step = 45  # 9 + 3*12
        actor_obs_history_length = 10
        # MuJoCo integrates contacts more robustly with the XML's 2 ms timestep.
        # The policy is still evaluated at 10 ms, matching r11_12dof_walk's step_dt.
        dt = 0.002
        decimation = 5
        clip_observations = 100.0
        clip_actions = 100.0
        action_scale = 0.25


class MujocoRunner:
    """Run the r11_12dof_walk ONNX policy in MuJoCo with keyboard commands."""

    def __init__(self, cfg: SimToSimCfg, policy_path: str, model_path: str):
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = self.cfg.sim.dt
        self.data = mujoco.MjData(self.model)

        self.policy_session = self._load_policy(policy_path)
        self.input_name = self.policy_session.get_inputs()[0].name
        self.output_name = self.policy_session.get_outputs()[0].name

        self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data)
        self.viewer._render_every_frame = False

        self._build_mujoco_mappings()
        self.init_variables()
        self._set_default_pose()

    def _load_policy(self, policy_path: str) -> ort.InferenceSession:
        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [provider for provider in providers if provider in available]
        if not providers:
            providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(policy_path, providers=providers)
        print(f"[INFO] ONNXRuntime providers: {session.get_providers()}")
        return session

    def _build_mujoco_mappings(self) -> None:
        if len(TRAIN_JOINT_NAMES) != self.cfg.sim.num_action:
            raise RuntimeError("TRAIN_JOINT_NAMES length does not match num_action.")
        if self.model.nu != self.cfg.sim.num_action:
            raise RuntimeError(f"Expected {self.cfg.sim.num_action} MuJoCo actuators, got {self.model.nu}.")

        self.qpos_ids = np.zeros(self.cfg.sim.num_action, dtype=np.int64)
        self.qvel_ids = np.zeros(self.cfg.sim.num_action, dtype=np.int64)
        self.actuator_ids = np.zeros(self.cfg.sim.num_action, dtype=np.int64)

        for i, name in enumerate(TRAIN_JOINT_NAMES):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if joint_id < 0:
                raise RuntimeError(f"Joint not found in MuJoCo model: {name}")
            if actuator_id < 0:
                raise RuntimeError(f"Actuator not found in MuJoCo model: {name}")
            self.qpos_ids[i] = self.model.jnt_qposadr[joint_id]
            self.qvel_ids[i] = self.model.jnt_dofadr[joint_id]
            self.actuator_ids[i] = actuator_id

    def init_variables(self) -> None:
        self.control_dt = self.cfg.sim.decimation * self.cfg.sim.dt
        self.dof_pos = np.zeros(self.cfg.sim.num_action, dtype=np.float64)
        self.dof_vel = np.zeros(self.cfg.sim.num_action, dtype=np.float64)
        self.action = np.zeros(self.cfg.sim.num_action, dtype=np.float32)
        self.ctrl = np.zeros(self.model.nu, dtype=np.float64)
        self.command_vel = np.zeros(3, dtype=np.float64)
        self.obs_history = np.zeros(
            self.cfg.sim.num_obs_per_step * self.cfg.sim.actor_obs_history_length,
            dtype=np.float32,
        )
        self.listener = None

    def _set_default_pose(self) -> None:
        self.data.qpos[0:3] = INIT_BASE_POS
        self.data.qpos[3:7] = INIT_BASE_QUAT_WXYZ
        self.data.qpos[self.qpos_ids] = DEFAULT_JOINT_POS
        mujoco.mj_forward(self.model, self.data)

    def get_obs(self) -> np.ndarray:
        self.dof_pos = self.data.qpos[self.qpos_ids].copy()
        self.dof_vel = self.data.qvel[self.qvel_ids].copy()

        ang_vel = self.data.sensor("imu-pelvis-angular-velocity").data.astype(np.float64)
        quat_xyzw = self.data.sensor("imu_pelvis_orientation").data[[1, 2, 3, 0]].astype(np.float64)
        projected_gravity = self.quat_rotate_inverse(quat_xyzw, np.array([0.0, 0.0, -1.0]))

        obs = np.concatenate(
            [
                ang_vel,
                projected_gravity,
                self.command_vel,
                self.dof_pos - DEFAULT_JOINT_POS,
                self.dof_vel,
                np.clip(self.action, -self.cfg.sim.clip_actions, self.cfg.sim.clip_actions),
            ],
            axis=0,
        ).astype(np.float32)

        if obs.size != self.cfg.sim.num_obs_per_step:
            raise RuntimeError(f"Unexpected obs size: {obs.size}, expected {self.cfg.sim.num_obs_per_step}.")

        self.obs_history = np.roll(self.obs_history, shift=-self.cfg.sim.num_obs_per_step)
        self.obs_history[-self.cfg.sim.num_obs_per_step :] = obs
        return np.clip(self.obs_history, -self.cfg.sim.clip_observations, self.cfg.sim.clip_observations)

    def infer_action(self, obs_history: np.ndarray) -> np.ndarray:
        policy_input = obs_history.reshape(1, -1).astype(np.float32)
        action = self.policy_session.run([self.output_name], {self.input_name: policy_input})[0]
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size < self.cfg.sim.num_action:
            raise RuntimeError(f"Policy output has {action.size} actions, expected {self.cfg.sim.num_action}.")
        return np.clip(action[: self.cfg.sim.num_action], -self.cfg.sim.clip_actions, self.cfg.sim.clip_actions)

    def compute_pd_torque(self) -> np.ndarray:
        target_pos = DEFAULT_JOINT_POS + self.action.astype(np.float64) * self.cfg.sim.action_scale
        dof_pos = self.data.qpos[self.qpos_ids]
        dof_vel = self.data.qvel[self.qvel_ids]
        torque_by_train_order = (target_pos - dof_pos) * STIFFNESS - dof_vel * DAMPING
        torque_by_train_order = np.clip(torque_by_train_order, -EFFORT_LIMITS, EFFORT_LIMITS)
        self.ctrl[:] = 0.0
        self.ctrl[self.actuator_ids] = torque_by_train_order
        return self.ctrl

    def run(self) -> None:
        self.setup_keyboard_listener()
        self.listener.start()

        try:
            while self.data.time < self.cfg.sim.sim_duration and self.viewer.is_alive:
                obs_history = self.get_obs()
                self.action[:] = self.infer_action(obs_history)

                for _ in range(self.cfg.sim.decimation):
                    step_start_time = time.time()
                    self.data.ctrl[:] = self.compute_pd_torque()
                    mujoco.mj_step(self.model, self.data)
                    self.viewer.render()

                    sleep_time = self.cfg.sim.dt - (time.time() - step_start_time)
                    if sleep_time > 0.0:
                        time.sleep(sleep_time)
        finally:
            if self.listener is not None:
                self.listener.stop()
            self.viewer.close()

    @staticmethod
    def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        q_w = q[-1]
        q_vec = q[:3]
        a = v * (2.0 * q_w**2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c

    def adjust_command_vel(self, idx: int, increment: float) -> None:
        self.command_vel[idx] += increment
        self.command_vel[idx] = np.clip(self.command_vel[idx], COMMAND_LIMITS[idx, 0], COMMAND_LIMITS[idx, 1])
        self.print_command()

    def zero_command_vel(self) -> None:
        self.command_vel[:] = 0.0
        self.print_command()

    def print_command(self) -> None:
        print(
            "[COMMAND] "
            f"vx={self.command_vel[0]: .2f}, "
            f"vy={self.command_vel[1]: .2f}, "
            f"yaw={self.command_vel[2]: .2f}"
        )

    def setup_keyboard_listener(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            raise RuntimeError(
                "Keyboard control requires pynput with a working X/DISPLAY session. "
                "Run this script from the desktop terminal that owns the viewer display."
            ) from exc

        def on_press(key):
            try:
                if key.char == "8":
                    self.adjust_command_vel(0, 0.1)
                elif key.char == "2":
                    self.adjust_command_vel(0, -0.1)
                elif key.char == "4":
                    self.adjust_command_vel(1, -0.1)
                elif key.char == "6":
                    self.adjust_command_vel(1, 0.1)
                elif key.char == "7":
                    self.adjust_command_vel(2, -0.1)
                elif key.char == "9":
                    self.adjust_command_vel(2, 0.1)
                elif key.char == "5":
                    self.zero_command_vel()
            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the r11_12dof_walk ONNX policy in MuJoCo.")
    parser.add_argument("--policy", type=str, required=True, help="Path to exported ONNX policy.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to MuJoCo XML model.")
    parser.add_argument("--duration", type=float, default=100.0, help="Simulation duration in seconds.")
    parser.add_argument("--check", action="store_true", help="Validate model/policy dimensions without opening viewer.")
    return parser.parse_args()


def check_setup(policy_path: str, model_path: str) -> None:
    model = mujoco.MjModel.from_xml_path(model_path)
    session = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
    input_shape = session.get_inputs()[0].shape
    output_shape = session.get_outputs()[0].shape

    missing_joints = []
    missing_actuators = []
    for name in TRAIN_JOINT_NAMES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) < 0:
            missing_joints.append(name)
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) < 0:
            missing_actuators.append(name)

    expected_obs = SimToSimCfg.sim.num_obs_per_step * SimToSimCfg.sim.actor_obs_history_length
    print(f"[CHECK] model nq={model.nq}, nv={model.nv}, nu={model.nu}, njnt={model.njnt}")
    print(f"[CHECK] policy input shape={input_shape}, output shape={output_shape}")
    print(f"[CHECK] expected policy input dim={expected_obs}, expected action dim={SimToSimCfg.sim.num_action}")
    control_dt = SimToSimCfg.sim.dt * SimToSimCfg.sim.decimation
    print(
        f"[CHECK] physics dt={SimToSimCfg.sim.dt}, "
        f"decimation={SimToSimCfg.sim.decimation}, control dt={control_dt}"
    )
    print(f"[CHECK] init base pos={INIT_BASE_POS.tolist()}")
    if missing_joints or missing_actuators:
        raise RuntimeError(f"Missing joints={missing_joints}, missing actuators={missing_actuators}")
    if model.nu != SimToSimCfg.sim.num_action:
        raise RuntimeError(f"Expected {SimToSimCfg.sim.num_action} actuators, got {model.nu}.")

    dummy_obs = np.zeros((1, expected_obs), dtype=np.float32)
    output_name = session.get_outputs()[0].name
    input_name = session.get_inputs()[0].name
    action = session.run([output_name], {input_name: dummy_obs})[0]
    action = np.asarray(action).reshape(-1)
    if action.size < SimToSimCfg.sim.num_action:
        raise RuntimeError(f"Expected at least {SimToSimCfg.sim.num_action} policy actions, got {action.size}.")
    print(f"[CHECK] dummy inference action dim={action.size}")
    print("[CHECK] OK")


if __name__ == "__main__":
    args = parse_args()

    if not args.policy.endswith(".onnx"):
        print(f"[ERROR] Expected an ONNX policy file: {args.policy}")
        sys.exit(1)
    if not os.path.isfile(args.policy):
        print(f"[ERROR] Policy file not found: {args.policy}")
        sys.exit(1)
    if not os.path.isfile(args.model):
        print(f"[ERROR] MuJoCo model file not found: {args.model}")
        sys.exit(1)

    sim_cfg = SimToSimCfg()
    sim_cfg.sim.sim_duration = args.duration

    print(f"[INFO] Loaded policy: {args.policy}")
    print(f"[INFO] Loaded model: {args.model}")
    print("[INFO] Keyboard: 8/2 vx, 4/6 vy, 7/9 yaw, 5 zero command")

    if args.check:
        check_setup(args.policy, args.model)
        sys.exit(0)

    runner = MujocoRunner(cfg=sim_cfg, policy_path=args.policy, model_path=args.model)
    runner.run()
