"""
This module provides functionality to convert motion data from GMR format to Legged Lab format.

Ref: 
    - https://github.com/xbpeng/MimicKit/blob/main/tools/gmr_to_mimickit/gmr_to_mimickit.py
    - https://github.com/HybridRobotics/whole_body_tracking/blob/main/scripts/csv_to_npz.py

GMR Format:
    The input GMR format should be a pickle file containing a dictionary with keys:
    - 'fps': Frame rate (int)
    - 'root_pos': Root position array, shape (num_frames, 3)
    - 'root_rot': Root rotation quaternions, shape (num_frames, 4), format (x, y, z, w)
    - 'dof_pos': Degrees of freedom positions, shape (num_frames, num_dofs)
    - 'local_body_pos': Currently unused (can be None)
    - 'link_body_list': Currently unused (can be None)

Output Legged Lab Format:
    The output Legged Lab format is a dictionary with keys:
    - 'fps': Frame rate (int)
    - 'root_pos': Root position array, shape (num_frames, 3)
    - 'root_rot': Root rotation quaternions, shape (num_frames, 4), format (x, y, z, w)
    - 'dof_pos': Degrees of freedom positions, shape (num_frames, num_dofs)
    - 'dof_vel': Degrees of freedom velocities, shape (num_frames, num_dofs)
    - 'endpoint_pos_BCS': Endpoint positions in base coordinate system, shape (num_frames, num_endpoints, 3)


"""


import numpy as np
import pickle
import enum
import torch
import types
import warnings

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
import isaaclab.utils.math as math_utils
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


class LoopMode(enum.Enum):
    CLAMP = 0
    WRAP = 1


def _compute_dof_vel(dof_pos: np.ndarray, fps: float) -> np.ndarray:
    """Compute DOF velocities with the same shape/order as dof_pos."""
    if dof_pos.shape[0] <= 1:
        return np.zeros_like(dof_pos)
    dt = 1.0 / float(fps)
    return np.gradient(dof_pos, dt, axis=0)


def _convert_quat_wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion array from wxyz to xyzw."""
    return np.concatenate([quat[..., 1:], quat[..., :1]], axis=-1)


def _quat_rotate_inverse_wxyz(quat_wxyz: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by the inverse of wxyz quaternions."""
    q_w = quat_wxyz[..., 0:1]
    q_vec = -quat_wxyz[..., 1:4]
    t = 2.0 * torch.cross(q_vec, vec, dim=-1)
    return vec + q_w * t + torch.cross(q_vec, t, dim=-1)


def _reduce_gmr_29dof_to_23dof(dof_pos: np.ndarray) -> np.ndarray:
    """Drop arm extra DOFs from 29-DoF GMR order to match 23-DoF order.

    Expected 29-DoF order:
    - left leg (0:6), right leg (6:12), torso (12:15)
    - left arm: shoulder_pitch/roll/yaw, elbow_pitch, elbow_yaw, wrist_pitch, wrist_roll (15:22)
    - right arm: shoulder_pitch/roll/yaw, elbow_pitch, elbow_yaw, wrist_pitch, wrist_roll (22:29)

    Target 23-DoF keeps only:
    - left/right leg, torso
    - left/right arm: shoulder_pitch/roll/yaw + elbow_pitch
    """
    select_indices = [
        # left leg
        0, 1, 2, 3, 4, 5,
        # right leg
        6, 7, 8, 9, 10, 11,
        # torso
        12, 13, 14,
        # left arm (keep first 4)
        15, 16, 17, 18,
        # right arm (keep first 4)
        22, 23, 24, 25,
    ]
    return dof_pos[:, select_indices]


def _ensure_numpy_core_compatibility():
    """Register numpy._core aliases for legacy pickle compatibility."""
    import sys

    if "numpy._core" in sys.modules:
        return

    core_module = getattr(np, "core", None)
    if core_module is None:
        return

    shim = types.ModuleType("numpy._core")
    shim.__dict__.update(core_module.__dict__)
    sys.modules["numpy._core"] = shim
    for name in ("multiarray", "umath", "numerictypes", "_multiarray_umath"):
        submodule = getattr(core_module, name, None)
        if submodule is not None:
            sys.modules[f"numpy._core.{name}"] = submodule


def extract_gmr_data(
    gmr_file_path: str, 
    gmr_dof_names: list[str],
    lab_dof_names: list[str],
    loop_mode: LoopMode,
    start_frame: int = 0,
    end_frame: int = -1,
):
    _ensure_numpy_core_compatibility()
    # Support both GMR pickle (.pkl) and numpy archive (.npz) formats.
    is_npz = False
    if gmr_file_path.endswith('.npz'):
        is_npz = True
        data = np.load(gmr_file_path, allow_pickle=True)
        keys = list(data.files)
        print(f"Loaded NPZ file '{gmr_file_path}' with keys: {keys}")
        # fps
        if 'fps' in data:
            fps = int(data['fps'].tolist())
        else:
            fps = 30
            warnings.warn(f"No 'fps' found in {gmr_file_path}; defaulting to {fps} fps.")

        # root pos / rot
        root_pos = None
        root_rot_quat = None
        for k in ('root_pos', 'root_positions'):
            if k in data:
                root_pos = np.asarray(data[k])
                break
        for k in ('root_rot', 'root_rot_quat', 'root_quat'):
            if k in data:
                root_rot_quat = np.asarray(data[k])
                break
        # Defer filling defaults for root_pos/root_rot until after dof_pos is known
        # (we will infer frame count from dof_pos below).

        # dof_pos via joint_names + dof_pos or per-joint arrays
        dof_pos = None
        # This flag indicates whether the NPZ branch already produced dof_pos in the
        # target `lab_dof_names` order. If True, we will skip the later gmr->lab remapping.
        npz_produced_lab_order = False

        if 'joint_names' in data and 'dof_pos' in data:
            joint_names = [str(x) for x in data['joint_names']]
            dof_all = np.asarray(data['dof_pos'])
            # Prefer to construct dof_pos in the GMR ordering (gmr_dof_names) so that
            # later mapping logic is identical to the pickle path.
            if set(gmr_dof_names).issubset(set(joint_names)):
                indices = [joint_names.index(n) for n in gmr_dof_names]
                dof_pos = dof_all[:, indices]
            elif set(lab_dof_names).issubset(set(joint_names)):
                # If joint_names already match lab order, construct dof_pos in lab order
                indices = [joint_names.index(n) for n in lab_dof_names]
                dof_pos = dof_all[:, indices]
                npz_produced_lab_order = True
            else:
                raise ValueError(f"NPZ joint_names do not contain expected DOF names (neither gmr_dof_names nor lab_dof_names). File: {gmr_file_path}")
        elif 'dof_pos' in data:
            # No joint_names provided but a dof_pos array exists. Try to infer ordering
            # from the number of columns: prefer GMR ordering if it matches expected
            # GMR DOF count, otherwise accept LAB ordering if it matches that count.
            dof_all = np.asarray(data['dof_pos'])
            if dof_all.ndim == 2:
                ncols = dof_all.shape[1]
                if ncols == len(gmr_dof_names):
                    # assume GMR ordering
                    dof_pos = dof_all
                elif ncols == len(lab_dof_names):
                    # assume already in lab ordering
                    dof_pos = dof_all
                    npz_produced_lab_order = True
                else:
                    raise ValueError(
                        f"NPZ 'dof_pos' has {ncols} columns which matches neither gmr_dof_names ({len(gmr_dof_names)}) nor lab_dof_names ({len(lab_dof_names)}). File: {gmr_file_path}"
                    )
            else:
                raise ValueError(f"NPZ 'dof_pos' has unexpected shape: {dof_all.shape}. File: {gmr_file_path}")
        else:
            # check per-joint arrays (assume keys are joint names)
            if all(name in keys for name in gmr_dof_names):
                # build columns in gmr_dof_names order
                cols = [np.asarray(data[name]) for name in gmr_dof_names]
                lengths = [c.shape[0] for c in cols]
                if len(set(lengths)) != 1:
                    raise ValueError(f"Per-joint arrays in {gmr_file_path} have mismatched lengths: {lengths}")
                dof_pos = np.stack(cols, axis=1)
            elif all(name in keys for name in lab_dof_names):
                # build columns in lab order
                cols = [np.asarray(data[name]) for name in lab_dof_names]
                lengths = [c.shape[0] for c in cols]
                if len(set(lengths)) != 1:
                    raise ValueError(f"Per-joint arrays in {gmr_file_path} have mismatched lengths: {lengths}")
                dof_pos = np.stack(cols, axis=1)
                npz_produced_lab_order = True
            else:
                raise ValueError(f"NPZ file {gmr_file_path} does not contain 'dof_pos' with 'joint_names' or per-joint arrays matching gmr_dof_names or lab_dof_names.")

        # ---------------------------------------------------------------------
        # Optional: apply a small bias correction to hip joints based on joint name
        # This adjusts columns whose joint name contains 'hip' (case-insensitive).
        # Change HIP_BIAS to the desired value (radians or position units depending on DOF).
        # ---------------------------------------------------------------------
        hip_pitch_bias = -0.2  # default bias to apply to hip joints; adjust as needed
   
        
        joint_order = None
        try:
            # Determine the joint name ordering that corresponds to columns of dof_pos
            if 'joint_names' in data and 'dof_pos' in data:
                # if we constructed dof_pos from gmr_dof_names or lab_dof_names, reflect that
                if set(gmr_dof_names).issubset(set(joint_names)):
                    joint_order = list(gmr_dof_names)
                elif set(lab_dof_names).issubset(set(joint_names)):
                    joint_order = list(lab_dof_names)
            elif 'dof_pos' in data:
                # inferred ordering by column count
                if dof_all.ndim == 2:
                    ncols = dof_all.shape[1]
                    if ncols == len(gmr_dof_names):
                        joint_order = list(gmr_dof_names)
                    elif ncols == len(lab_dof_names):
                        joint_order = list(lab_dof_names)
            else:
                # per-joint arrays
                if all(name in keys for name in gmr_dof_names):
                    joint_order = list(gmr_dof_names)
                elif all(name in keys for name in lab_dof_names):
                    joint_order = list(lab_dof_names)

            # Apply bias if we successfully determined an order
            if joint_order is not None and dof_pos is not None:
                hip_indices = [
                    i for i, nm in enumerate(joint_order)
                    if 'hip_pitch' in nm.lower()
                ]
                # hip_indices = [i for i, nm in enumerate(joint_order) if 'hip_pitch_.*_joint' in nm.lower()]
                if len(hip_indices) > 0:
                    # dof_pos is a numpy array here; broadcasting will apply along frames
                    dof_pos[:, hip_indices] = dof_pos[:, hip_indices] + hip_pitch_bias
        except Exception as e:
            # Non-fatal: warn and continue; don't block conversion for debugging issues
            warnings.warn(f"Failed to apply hip bias correction for {gmr_file_path}: {e}")

    else:
        with open(gmr_file_path, "rb") as f:
            gmr_data = pickle.load(f)
        # Extract data from GMR format
        fps = gmr_data['fps']
        root_pos = gmr_data['root_pos']  # Shape: (num_frames, 3)
        root_rot_quat = gmr_data['root_rot']  # Shape: (num_frames, 4), quaternion format
        dof_pos = gmr_data['dof_pos']    # Shape: (num_frames, num_dofs)
        print(f"dof_pos shape from GMR pickle: {dof_pos.shape}")
        #yaw 换轴方向，正负号互换
        dof_pos[:, 15]= -dof_pos[:, 15]
        # #dof 32-29
        # select_indices = [
        #     # left leg
        #     0, 1, 2, 3, 4, 5,
        #     # right leg
        #     6, 7, 8, 9, 10, 11,
        #     # torso
        #     12, 13, 14,
        #     # left arm (keep first 4)
        #     18, 19, 20, 21,22, 23, 24,
        #     # right arm (keep first 4)
        #     25, 26, 27, 28,
        # ]
        
        # dof_pos = dof_pos[:, select_indices]
        # dof_pos[:, 12] = dof_pos[:, 12]-0.5
        # dof_pos[:, 16] = dof_pos[:, 16]-0.5
        
        # dof_pos[:, 15] = dof_pos[:, 15]-1.57
        # dof_pos[:, 19] = dof_pos[:, 19]+1.57
        

    # If root_pos or root_rot_quat missing (NPZ case), infer from dof_pos length
    if 'dof_pos' in locals() and dof_pos is not None:
        num_frames_inferred = dof_pos.shape[0]
        if root_pos is None:
            root_pos = np.zeros((num_frames_inferred, 3), dtype=float)
        if root_rot_quat is None:
            # identity quaternion in x, y, z, w
            root_rot_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=float), (num_frames_inferred, 1))
    else:
        # fallback: ensure variables exist to avoid AttributeError later
        if root_pos is None:
            root_pos = np.zeros((0, 3), dtype=float)
        if root_rot_quat is None:
            root_rot_quat = np.zeros((0, 4), dtype=float)

    # For r11_23dof config, if source motion is 29-DoF, drop extra arm DoFs
    # (elbow_yaw/wrist_pitch/wrist_roll on each side) and keep 23-DoF order.
    if dof_pos.ndim == 2 and dof_pos.shape[1] == 29 and len(gmr_dof_names) == 23:
        dof_pos = _reduce_gmr_29dof_to_23dof(dof_pos)
        print("Detected 29-DoF GMR input; reduced to 23-DoF using fixed index mapping.")

    # Log the type and shape of each extracted term
    print("\n" + "="*60)
    print("📥 LOADED GMR DATA")
    print("="*60)
    print(f"⏱️  FPS:           type={type(fps).__name__}, value={fps}")
    print(f"📍 Root Position: type={type(root_pos).__name__}, shape={root_pos.shape}")
    print(f"🔄 Root Rotation: type={type(root_rot_quat).__name__}, shape={root_rot_quat.shape}")
    print(f"🦴 DOF Position:  type={type(dof_pos).__name__}, shape={dof_pos.shape}")
    print("="*60 + "\n")

    # Verify shapes
    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"Expected root_pos shape (num_frames, 3), got {root_pos.shape}")
        
    if root_rot_quat.ndim != 2 or root_rot_quat.shape[1] != 4:
        raise ValueError(f"Expected root_rot_quat shape (num_frames, 4), got {root_rot_quat.shape}")
        
    if dof_pos.ndim != 2:
        raise ValueError(f"Expected dof_pos to be 2D array, got {dof_pos.ndim}D")
    
    num_frames = dof_pos.shape[0]
    if end_frame == -1 or end_frame > num_frames:
        end_frame = num_frames
    assert 0 <= start_frame < end_frame <= num_frames, "Invalid start_frame or end_frame."
    
    # Map DOF ordering: `dof_pos` is expected to be in GMR ordering when coming from
    # the pickle path; in the NPZ branch we tried to build `dof_pos` in gmr order when
    # possible. If the NPZ branch already produced lab-ordered columns, skip remapping.
    npz_produced_lab_order = locals().get('npz_produced_lab_order', False)

    if npz_produced_lab_order:
        dof_pos_lab = dof_pos
    else:
        gmr_to_lab_indices = []
        for lab_dof in lab_dof_names:
            if lab_dof in gmr_dof_names:
                gmr_index = gmr_dof_names.index(lab_dof)
                gmr_to_lab_indices.append(gmr_index)
            else:
                raise ValueError(f"DOF name '{lab_dof}' not found in GMR DOF names.")

        dof_pos_lab = dof_pos[:, gmr_to_lab_indices]
    

    
    output_data = {
        'fps': fps,
        'root_pos': root_pos[start_frame:end_frame],
        'root_rot': root_rot_quat[start_frame:end_frame],
        'dof_pos': dof_pos_lab[start_frame:end_frame],
        'dof_vel': _compute_dof_vel(dof_pos_lab[start_frame:end_frame], fps),
        'loop_mode': loop_mode.value,
    }
    
    return output_data


def run_simulator(
        simulation_app, 
        sim: sim_utils.SimulationContext, 
        scene: InteractiveScene, 
        motion_data_dicts: list[dict[str, np.ndarray]], 
        key_body_names: list[str]):
    
    robot: Articulation = scene["robot"]
    # marker
    marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/FrameVisualizerFromScript",
        markers={
            "red_sphere": sim_utils.SphereCfg(
                radius=0.03, 
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))
            ),
        }
    )
    marker: VisualizationMarkers = VisualizationMarkers(marker_cfg)
    
    # # get the motion data
    num_motions = len(motion_data_dicts)
    assert num_motions == scene.num_envs, "Number of motions must match number of environments."
    fps = motion_data_dicts[0]['fps']
    
    root_pos_w_list = []
    root_quat_list = []
    dof_pos_list = []
    dof_vel_list = []
    num_frames_list = []
    
    for motion_data in motion_data_dicts:
        # assert motion_data['fps'] == fps, "All motions must have the same fps."
        root_pos_w_list.append(torch.from_numpy(motion_data['root_pos']).to(scene.device).float())
        
        root_quat_tensor = torch.from_numpy(motion_data['root_rot']).to(scene.device).float()
        root_quat_tensor = math_utils.convert_quat(root_quat_tensor, "wxyz") # convert to w, x, y, z format
        root_quat_tensor = math_utils.quat_unique(root_quat_tensor)
        root_quat_tensor = math_utils.normalize(root_quat_tensor)
        root_quat_list.append(root_quat_tensor)
        
        # motion_data['dof_pos'][21]=motion_data['dof_pos'][21]-1.57
        # motion_data['dof_pos'][22]=motion_data['dof_pos'][22]+1.57
        dof_pos_list.append(torch.from_numpy(motion_data['dof_pos']).to(scene.device).float())
        dof_vel = motion_data.get('dof_vel')
        if dof_vel is None:
            dof_vel = _compute_dof_vel(np.asarray(motion_data['dof_pos']), motion_data['fps'])
            motion_data['dof_vel'] = dof_vel
        dof_vel_list.append(torch.from_numpy(dof_vel).to(scene.device).float())
        num_frames_list.append(motion_data['dof_pos'].shape[0])

    max_num_frames = max(num_frames_list)
    
    lab_body_names = robot.data.body_names
    # print(f"[INFO]: Legged Lab body names: {lab_body_names}")
    key_body_indices = []
    for name in key_body_names:
        if name in lab_body_names:
            key_body_indices.append(lab_body_names.index(name))
        else:
            raise ValueError(f"Key body name '{name}' not found in Legged Lab body names.")
        
    endpoint_pos_b_list = [
        torch.zeros((num_frames, len(key_body_indices), 3), device=scene.device) 
        for num_frames in num_frames_list
    ]
    
    count = 0
    sim_time = 0.0
    dt = sim.cfg.dt
    
    while simulation_app.is_running():
        
        root_states = robot.data.default_root_state.clone()
        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = torch.zeros_like(robot.data.default_joint_vel)
        # print(f"joint_pos shape: {joint_pos.shape}, joint_vel shape: {joint_vel.shape}")
        for motion_idx in range(num_motions):
            num_frames = num_frames_list[motion_idx]            
            frame_idx = count if count < num_frames else num_frames - 1
            
            # set root state
            root_states[motion_idx, :3] = root_pos_w_list[motion_idx][frame_idx, :]
            root_states[motion_idx, :3] += scene.env_origins[motion_idx, :3]
            root_states[motion_idx, 3:7] = root_quat_list[motion_idx][frame_idx, :]
            root_states[motion_idx, 7:10] = 0.0  # zero linear velocity
            root_states[motion_idx, 10:13] = 0.0  # zero angular velocity
            
            # set joint state 
            joint_pos[motion_idx, :] = dof_pos_list[motion_idx][frame_idx, :]
            joint_vel[motion_idx, :] = dof_vel_list[motion_idx][frame_idx, :]
            
        robot.write_root_state_to_sim(root_states)
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        
        # step without physics
        sim.render()
        scene.update(dt)
        
        for motion_idx in range(num_motions):
            num_frames = num_frames_list[motion_idx]
            if count < num_frames:
                root_pos_w = robot.data.root_pos_w[motion_idx]
                root_quat_w = robot.data.root_quat_w[motion_idx]
                endpoint_delta_w = robot.data.body_pos_w[motion_idx, key_body_indices, :] - root_pos_w
                root_quat_for_endpoints = root_quat_w.expand(len(key_body_indices), 4)
                endpoint_pos_b = _quat_rotate_inverse_wxyz(root_quat_for_endpoints, endpoint_delta_w)
                endpoint_pos_b_list[motion_idx][count, :, :] = endpoint_pos_b
        
        vis_key_body_pos_w = robot.data.body_pos_w[:, key_body_indices, :]
        marker.visualize(
            translations=vis_key_body_pos_w.reshape(-1, 3)
        )
        
        count += 1
        sim_time += dt
        if count >= max_num_frames:
            break
        
    print(f"[INFO]: Simulation completed in {count} steps, total time: {sim_time:.2f} seconds.")
    
    for motion_data_dict, root_quat in zip(motion_data_dicts, root_quat_list):
        motion_data_dict['root_rot'] = _convert_quat_wxyz_to_xyzw(root_quat.cpu().numpy())
        
    for motion_data_dict, endpoint_pos_b in zip(motion_data_dicts, endpoint_pos_b_list):
        motion_data_dict['endpoint_pos_BCS'] = endpoint_pos_b.cpu().numpy()
        
    return motion_data_dicts
    
    
@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = None



    
