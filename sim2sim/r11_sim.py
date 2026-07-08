import argparse
import os
import sys
import time

import mujoco
import mujoco_viewer
import numpy as np
import onnxruntime as ort


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(REPO_ROOT, "legged_lab/assets/r11_a2_20dof/r11_a2_20dof.xml")


# IsaacLab r11_20dof_walk policy/action order.
POLICY_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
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

DEFAULT_JOINT_POS = np.array(
    [
        0.1,
        -0.1,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.3,
        0.3,
        0.3,
        -0.3,
        -0.2,
        -0.2,
        -0.25,
        0.25,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.97,
        0.97,
    ],
    dtype=np.float64,
)

STIFFNESS = np.array(
    [
        260.0,
        260.0,
        260.0,
        260.0,
        260.0,
        260.0,
        230.0,
        230.0,
        50.0,
        50.0,
        200.0,
        200.0,
        50.0,
        50.0,
        200.0,
        200.0,
        50.0,
        50.0,
        40.0,
        40.0,
    ],
    dtype=np.float64,
)

DAMPING = np.array(
    [
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,
        6.0,
        8.0,
        8.0,
        1.0,
        1.0,
        5.0,
        5.0,
        1.0,
        1.0,
        5.0,
        5.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ],
    dtype=np.float64,
)

EFFORT_LIMITS = np.array(
    [
        168.0,
        168.0,
        168.0,
        168.0,
        168.0,
        168.0,
        168.0,
        168.0,
        40.0,
        40.0,
        96.0,
        96.0,
        40.0,
        40.0,
        96.0,
        96.0,
        40.0,
        40.0,
        25.0,
        25.0,
    ],
    dtype=np.float64,
)

INIT_BASE_POS = np.array([0.0, 0.0, 1.016], dtype=np.float64)
INIT_BASE_QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

COMMAND_LIMITS = np.array(
    [
        [-0.5, 1.2],
        [-0.8, 0.8],
        [-0.8, 0.8],
    ],
    dtype=np.float64,
)


class SimCfg:
    sim_duration = 100.0
    dt = 0.002
    decimation = 5
    num_actions = 20
    num_obs_per_step = 69
    history_length = 10
    action_scale = 0.25
    clip_actions = 100.0
    clip_observations = 100.0


class Command:
    vx = 0.0
    vy = 0.0
    yaw = 0.0
    camera_follow = True
    reset_requested = False

    @classmethod
    def values(cls) -> np.ndarray:
        return np.array([cls.vx, cls.vy, cls.yaw], dtype=np.float64)

    @classmethod
    def update(cls, index: int, delta: float) -> None:
        values = cls.values()
        values[index] = np.clip(values[index] + delta, COMMAND_LIMITS[index, 0], COMMAND_LIMITS[index, 1])
        cls.vx, cls.vy, cls.yaw = values.tolist()
        cls.print()

    @classmethod
    def zero(cls) -> None:
        cls.vx = 0.0
        cls.vy = 0.0
        cls.yaw = 0.0
        cls.print()

    @classmethod
    def print(cls) -> None:
        print(f"[COMMAND] vx={cls.vx: .2f}, vy={cls.vy: .2f}, yaw={cls.yaw: .2f}")


class OnnxPolicy:
    def __init__(self, policy_path: str):
        available = ort.get_available_providers()
        providers = [provider for provider in ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider in available]
        if not providers:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(policy_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        print(f"[INFO] ONNXRuntime providers: {self.session.get_providers()}")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        action = self.session.run([self.output_name], {self.input_name: obs.astype(np.float32)})[0]
        return np.asarray(action, dtype=np.float32).reshape(-1)

    @property
    def input_shape(self):
        return self.session.get_inputs()[0].shape

    @property
    def output_shape(self):
        return self.session.get_outputs()[0].shape


class R11MujocoSim:
    def __init__(self, policy_path: str, model_path: str, duration: float, headless: bool, debug: bool):
        self.cfg = SimCfg()
        self.cfg.sim_duration = duration
        self.headless = headless
        self.debug = debug

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.model.opt.timestep = self.cfg.dt
        self.data = mujoco.MjData(self.model)
        self.policy = OnnxPolicy(policy_path)

        self.qpos_ids = np.zeros(self.cfg.num_actions, dtype=np.int64)
        self.qvel_ids = np.zeros(self.cfg.num_actions, dtype=np.int64)
        self.actuator_ids = np.zeros(self.cfg.num_actions, dtype=np.int64)
        self._build_mappings()

        self.action = np.zeros(self.cfg.num_actions, dtype=np.float32)
        self.target_pos = DEFAULT_JOINT_POS.copy()
        self.obs_history = np.zeros((self.cfg.history_length, self.cfg.num_obs_per_step), dtype=np.float32)
        self.first_obs = True
        self.viewer = None
        self.keyboard_listener = None

        self._set_default_pose()
        self.initial_qpos = self.data.qpos.copy()
        self.initial_qvel = self.data.qvel.copy()

    def _build_mappings(self) -> None:
        if len(POLICY_JOINT_NAMES) != self.cfg.num_actions:
            raise RuntimeError("POLICY_JOINT_NAMES length does not match num_actions.")
        if self.model.nu != self.cfg.num_actions:
            raise RuntimeError(f"Expected {self.cfg.num_actions} MuJoCo actuators, got {self.model.nu}.")

        for index, name in enumerate(POLICY_JOINT_NAMES):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if joint_id < 0:
                raise RuntimeError(f"Joint not found in MuJoCo model: {name}")
            if actuator_id < 0:
                raise RuntimeError(f"Actuator not found in MuJoCo model: {name}")
            self.qpos_ids[index] = self.model.jnt_qposadr[joint_id]
            self.qvel_ids[index] = self.model.jnt_dofadr[joint_id]
            self.actuator_ids[index] = actuator_id

    def _set_default_pose(self) -> None:
        self.data.qpos[0:3] = INIT_BASE_POS
        self.data.qpos[3:7] = INIT_BASE_QUAT_WXYZ
        self.data.qpos[self.qpos_ids] = DEFAULT_JOINT_POS
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def reset(self) -> None:
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        self.data.ctrl[:] = 0.0
        self.action[:] = 0.0
        self.target_pos[:] = DEFAULT_JOINT_POS
        self.obs_history.fill(0.0)
        self.first_obs = True
        Command.zero()
        mujoco.mj_forward(self.model, self.data)
        print("[RESET] robot state restored")

    def setup_viewer(self) -> None:
        if self.headless:
            return
        self.viewer = mujoco_viewer.MujocoViewer(self.model, self.data, mode="window", width=1920, height=1080)
        self.viewer._render_every_frame = False
        self.viewer.cam.distance = 4.0
        self.viewer.cam.azimuth = 45.0
        self.viewer.cam.elevation = -20.0
        self.viewer.cam.lookat = [0.0, 0.0, 1.0]

    def setup_keyboard(self) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            print(f"[WARN] Keyboard disabled: {exc}")
            return

        def on_press(key):
            try:
                if key.char == "8":
                    Command.update(0, 0.1)
                elif key.char == "2":
                    Command.update(0, -0.1)
                elif key.char == "4":
                    Command.update(1, -0.1)
                elif key.char == "6":
                    Command.update(1, 0.1)
                elif key.char == "7":
                    Command.update(2, -0.1)
                elif key.char == "9":
                    Command.update(2, 0.1)
                elif key.char == "5":
                    Command.zero()
                elif key.char == "0":
                    Command.reset_requested = True
                    print("[RESET] requested")
                elif key.char.lower() == "f":
                    Command.camera_follow = not Command.camera_follow
                    print(f"[CAMERA] follow={Command.camera_follow}")
            except AttributeError:
                pass

        self.keyboard_listener = keyboard.Listener(on_press=on_press)
        self.keyboard_listener.start()

    def get_obs(self) -> np.ndarray:
        dof_pos = self.data.qpos[self.qpos_ids].copy()
        dof_vel = self.data.qvel[self.qvel_ids].copy()
        quat_xyzw = self.data.sensor("imu_pelvis_orientation").data[[1, 2, 3, 0]].astype(np.float64)
        ang_vel = self.data.sensor("imu-pelvis-angular-velocity").data.astype(np.float64)
        projected_gravity = quat_rotate_inverse(quat_xyzw, np.array([0.0, 0.0, -1.0]))

        obs = np.concatenate(
            [
                ang_vel,
                projected_gravity,
                Command.values(),
                dof_pos - DEFAULT_JOINT_POS,
                dof_vel,
                np.clip(self.action, -self.cfg.clip_actions, self.cfg.clip_actions),
            ],
            axis=0,
        ).astype(np.float32)
        if obs.size != self.cfg.num_obs_per_step:
            raise RuntimeError(f"Unexpected obs size: {obs.size}, expected {self.cfg.num_obs_per_step}.")

        if self.first_obs:
            self.obs_history[:] = obs
            self.first_obs = False
        else:
            self.obs_history[:-1] = self.obs_history[1:]
            self.obs_history[-1] = obs
        return np.clip(
            self.obs_history.reshape(1, -1),
            -self.cfg.clip_observations,
            self.cfg.clip_observations,
        )

    def update_policy(self) -> None:
        policy_input = self.get_obs()
        action = self.policy(policy_input)
        if action.size < self.cfg.num_actions:
            raise RuntimeError(f"Policy output has {action.size} actions, expected {self.cfg.num_actions}.")
        self.action[:] = np.clip(action[: self.cfg.num_actions], -self.cfg.clip_actions, self.cfg.clip_actions)
        self.target_pos[:] = DEFAULT_JOINT_POS + self.action.astype(np.float64) * self.cfg.action_scale

        if self.debug and self.data.time <= self.cfg.dt:
            print("[DEBUG] policy input dim:", policy_input.shape)
            print("[DEBUG] first obs:", self.obs_history[-1])
            print("[DEBUG] action:", self.action)
            print("[DEBUG] target_pos:", self.target_pos)

    def compute_torque(self) -> np.ndarray:
        dof_pos = self.data.qpos[self.qpos_ids]
        dof_vel = self.data.qvel[self.qvel_ids]
        torque = (self.target_pos - dof_pos) * STIFFNESS - dof_vel * DAMPING
        torque = np.clip(torque, -EFFORT_LIMITS, EFFORT_LIMITS)
        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        ctrl[self.actuator_ids] = torque
        return ctrl

    def update_camera(self) -> None:
        if self.viewer is None or not Command.camera_follow:
            return
        base_pos = self.data.qpos[0:3]
        self.viewer.cam.lookat = [float(base_pos[0]), float(base_pos[1]), float(base_pos[2])]

    def run(self) -> None:
        print("[INFO] Keyboard: 8/2 vx, 4/6 vy, 7/9 yaw, 5 zero command, 0 reset robot, f camera follow")
        self.setup_viewer()
        self.setup_keyboard()
        start_wall_time = time.time()
        num_steps = int(self.cfg.sim_duration / self.cfg.dt)

        try:
            for step in range(num_steps):
                if self.viewer is not None and not self.viewer.is_alive:
                    break
                if Command.reset_requested:
                    Command.reset_requested = False
                    self.reset()
                    start_wall_time = time.time() - self.data.time

                if step % self.cfg.decimation == 0:
                    self.update_policy()
                    self.update_camera()
                    if self.viewer is not None:
                        self.viewer.render()

                self.data.ctrl[:] = self.compute_torque()
                mujoco.mj_step(self.model, self.data)

                target_wall_time = self.data.time
                elapsed_wall_time = time.time() - start_wall_time
                if elapsed_wall_time < target_wall_time:
                    time.sleep(target_wall_time - elapsed_wall_time)
        finally:
            if self.keyboard_listener is not None:
                self.keyboard_listener.stop()
            if self.viewer is not None:
                self.viewer.close()


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def check_setup(policy_path: str, model_path: str) -> None:
    cfg = SimCfg()
    model = mujoco.MjModel.from_xml_path(model_path)
    policy = OnnxPolicy(policy_path)
    expected_obs = cfg.num_obs_per_step * cfg.history_length

    missing_joints = []
    missing_actuators = []
    for name in POLICY_JOINT_NAMES:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) < 0:
            missing_joints.append(name)
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) < 0:
            missing_actuators.append(name)

    print(f"[CHECK] model nq={model.nq}, nv={model.nv}, nu={model.nu}, njnt={model.njnt}")
    print(f"[CHECK] policy input shape={policy.input_shape}, output shape={policy.output_shape}")
    print(f"[CHECK] expected policy input dim={expected_obs}, expected action dim={cfg.num_actions}")
    print(f"[CHECK] physics dt={cfg.dt}, decimation={cfg.decimation}, control dt={cfg.dt * cfg.decimation}")
    print(f"[CHECK] missing_joints={missing_joints}")
    print(f"[CHECK] missing_actuators={missing_actuators}")
    if missing_joints or missing_actuators:
        raise RuntimeError("MuJoCo model is missing policy joints or actuators.")
    if model.nu != cfg.num_actions:
        raise RuntimeError(f"Expected {cfg.num_actions} actuators, got {model.nu}.")

    dummy_obs = np.zeros((1, expected_obs), dtype=np.float32)
    action = policy(dummy_obs)
    if action.size < cfg.num_actions:
        raise RuntimeError(f"Expected at least {cfg.num_actions} policy actions, got {action.size}.")
    print(f"[CHECK] dummy inference action dim={action.size}")
    print("[CHECK] OK")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run r11_20dof_walk ONNX policy in MuJoCo.")
    parser.add_argument("--policy", type=str, required=True, help="Path to exported ONNX policy.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to MuJoCo XML model.")
    parser.add_argument("--duration", type=float, default=100.0, help="Simulation duration in seconds.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--check", action="store_true", help="Validate model/policy dimensions without opening viewer.")
    parser.add_argument("--debug", action="store_true", help="Print the first observation/action/target.")
    return parser.parse_args()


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

    if args.check:
        check_setup(args.policy, args.model)
        sys.exit(0)

    sim = R11MujocoSim(
        policy_path=args.policy,
        model_path=args.model,
        duration=args.duration,
        headless=args.headless,
        debug=args.debug,
    )
    sim.run()
