# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
Retargeting tool: convert GMR motion files to Legged Lab format.

Behavior:
 - Batch mode: reads all .pkl/.npz files from --input_dir (sorted), runs one simulation with all motions,
   and saves each converted motion dict to --output_dir as `.npz`.
 - Single-file mode: reads one --input_file (.pkl/.npz), runs one simulation env, and saves to --output_file
   (or --output_dir/<input_stem>.npz if --output_file is not provided).
 - Supports optional frame clipping via --start_frame and --end_frame.
"""

import argparse
import os
from pathlib import Path
import yaml

from isaaclab.app import AppLauncher

# append AppLauncher cli args
parser = argparse.ArgumentParser(description="Batch retarget GMR -> Legged Lab (multiple files).")
parser.add_argument(
    "--robot",
    type=str,
    default="atom01", 
    help="Robot name to use (default: atom01)",
)
parser.add_argument(
    "--input_dir",
    type=str,
    default="source/legged_lab/legged_lab/data/MotionData/atom01_gmr",
    help="Directory containing input GMR .pkl files",
)
parser.add_argument(
    "--input_file",
    type=str,
    default=None,
    help="Single input GMR file (.pkl/.npz). If set, single-file mode is used.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="source/legged_lab/legged_lab/data/MotionData/atom01_lab",
    help="Directory to write converted .npz files",
)
parser.add_argument(
    "--output_file",
    type=str,
    default=None,
    help="Output .npz path for single-file mode. Defaults to <output_dir>/<input_stem>.npz.",
)
parser.add_argument(
    "--config_file",
    type=str,
    default="legged_lab/scripts/retarget/config/r11_23dof.yaml",
    help="Path to YAML config containing gmr_dof_names, lab_dof_names, lab_key_body_names",
)
parser.add_argument(
    "--loop",
    type=str,
    choices=["wrap", "clamp"],
    default="clamp",
    help="Loop mode for motion (default: clamp)",
)
parser.add_argument(
    "--start_frame",
    type=int,
    default=0,
    help="Start frame for clipping (inclusive).",
)
parser.add_argument(
    "--end_frame",
    type=int,
    default=-1,
    help="End frame for clipping (exclusive). Use -1 for full length.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

"""Launch Omniverse App"""
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import sys
import numpy as np
import torch
import warnings
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

# load robot cfg as single_retarget does
if args_cli.robot == "g1":
    from legged_lab.assets.unitree import G1_CFG as ROBOT_CFG
elif args_cli.robot == "r11_23dof":
    from legged_lab.assets.r11_a2_23dof.r11_a2 import SLS_R11_A2_23DOF_CFG as ROBOT_CFG   
elif args_cli.robot == "r11_29dof":
    from legged_lab.assets.r11_a2_23dof.r11_a2 import SLS_R11_A2_29DOF_CFG as ROBOT_CFG   
elif args_cli.robot == "r11_20dof":
    from legged_lab.assets.r11_a2_20dof.r11_a2 import SLS_R11_A2_20DOF_CFG as ROBOT_CFG  
elif args_cli.robot == "r11_21dof":
    from legged_lab.assets.r11_a2_21dof.r11_a2 import SLS_R11_A2_21DOF_CFG as ROBOT_CFG  

else:
    raise ValueError(f"Robot {args_cli.robot} not supported.")

# import functions from gmr_to_lab (must be in same directory)
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir))
try:
    from gmr_to_lab import LoopMode, extract_gmr_data, run_simulator, ReplayMotionsSceneCfg
except ImportError as e:
    print(f"Error importing from gmr_to_lab.py: {e}")
    raise


def list_input_files(input_dir: str):
    p = Path(input_dir)
    if not p.exists() or not p.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    # Support both .pkl and .npz motion files
    files = sorted([f for f in p.iterdir() if f.is_file() and f.suffix in [".pkl", ".npz"]])
    return files


def get_input_files():
    if args_cli.input_file is not None:
        p = Path(args_cli.input_file)
        if not p.exists() or not p.is_file():
            raise ValueError(f"Input file does not exist: {args_cli.input_file}")
        if p.suffix not in [".pkl", ".npz"]:
            raise ValueError(f"Input file must be .pkl or .npz: {args_cli.input_file}")
        return [p], True
    return list_input_files(args_cli.input_dir), False


def format_motion_walk_run_output(motion: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Keep the same saved field names/order as Dex motion_walk&run npz files."""
    required_keys = (
        "fps",
        "root_pos",
        "root_rot",
        "dof_pos",
        "dof_vel",
        "endpoint_pos_BCS",
    )
    missing_keys = [key for key in required_keys if key not in motion]
    if missing_keys:
        raise KeyError(f"Converted motion is missing required output fields: {missing_keys}")
    return {key: motion[key] for key in required_keys}


def main():
    # read config
    with open(args_cli.config_file, 'r') as f:
        config = yaml.safe_load(f)
    print("=== 配置文件中所有字段名 ===")
    for key in config.keys():
        print(f"- {key}")
    gmr_dof_names = config['gmr_dof_names']
    
    lab_dof_names = config['lab_dof_names']
    lab_key_body_names = config['lab_key_body_names']

    loop_mode = LoopMode.CLAMP if args_cli.loop == "clamp" else LoopMode.WRAP

    input_files, is_single_file_mode = get_input_files()
    if len(input_files) == 0:
        print(f"No .pkl files found in input directory: {args_cli.input_dir}")
        return

    Path(args_cli.output_dir).mkdir(parents=True, exist_ok=True)

    # load and convert all gmr files (entire motion)
    motion_data_dicts = []
    input_names = []
    fps_values = []

    print(f"Found {len(input_files)} files to convert.")
    for p in input_files:
        print(f"Loading and converting: {p.name}")
        motion = extract_gmr_data(
            gmr_file_path=str(p),
            gmr_dof_names=gmr_dof_names,
            lab_dof_names=lab_dof_names,
            loop_mode=loop_mode,
            start_frame=args_cli.start_frame,
            end_frame=args_cli.end_frame,
        )
        motion_data_dicts.append(motion)
        input_names.append(p.name)
        fps_values.append(motion['fps'])

    # check fps consistency
    if not all(f == fps_values[0] for f in fps_values):
        print(fps_values)
        warnings.warn("Motions have different fps. Using fps from first motion.")

    fps = fps_values[0]
    dt = 1.0 / fps

    # start simulation context
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args_cli.device))
    scene_cfg = ReplayMotionsSceneCfg(
        num_envs=len(motion_data_dicts),
        env_spacing=3.0,
        robot=ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot"),
    )
    scene = InteractiveScene(scene_cfg)
    
    robot = scene["robot"]


    sim.set_camera_view([4.0, 0.0, 5.0], [-0.5, 0.0, 0.5])

    sim.reset()
    
    print("==== IsaacSim Joint Names ====")
    for i, name in enumerate(robot.data.joint_names):
        print(i, name)
    
    print("Simulation starting ...")

    # run simulator with all motions
    motion_data_dicts = run_simulator(simulation_app, sim, scene, motion_data_dicts, lab_key_body_names)

    # save outputs
    print("Saving converted motions to output directory...")
    for name, motion in zip(input_names, motion_data_dicts):
        if is_single_file_mode and args_cli.output_file is not None:
            out_path = Path(args_cli.output_file)
        else:
            out_path = Path(args_cli.output_dir) / (Path(name).stem + ".npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **format_motion_walk_run_output(motion))
        print(f"Saved: {out_path}")

    print("Closing simulation app...")
    simulation_app.close()
    print("Done.")


if __name__ == '__main__':
    main()
