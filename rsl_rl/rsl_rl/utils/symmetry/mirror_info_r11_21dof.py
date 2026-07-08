import numpy as np


joint_names = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]
num_dofs = len(joint_names)

mirrored_names = [
    "right_hip_pitch_joint",
    "left_hip_pitch_joint",
    "torso_yaw_joint",
    "right_hip_roll_joint",
    "left_hip_roll_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_hip_yaw_joint",
    "left_hip_yaw_joint",
    "right_shoulder_roll_joint",
    "left_shoulder_roll_joint",
    "right_knee_pitch_joint",
    "left_knee_pitch_joint",
    "right_shoulder_yaw_joint",
    "left_shoulder_yaw_joint",
    "right_ankle_pitch_joint",
    "left_ankle_pitch_joint",
    "right_elbow_pitch_joint",
    "left_elbow_pitch_joint",
    "right_ankle_roll_joint",
    "left_ankle_roll_joint",
]

mirror_negative_dofs = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_knee_pitch_joint",
    "right_knee_pitch_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
]

mirror_origin_indices = np.arange(num_dofs).tolist()
mirrored_indices = [joint_names.index(name) for name in mirrored_names]
negative_dof_indices = [joint_names.index(name) for name in mirror_negative_dofs]
negative_dof_indices.sort()
negative_flag = [name in mirror_negative_dofs for name in joint_names]


if __name__ == "__main__":
    print(mirror_origin_indices)
    print(mirrored_indices)
    print(negative_dof_indices)
    print(negative_flag)
