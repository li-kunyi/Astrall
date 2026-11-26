import math
import os
import warnings

import torch


def should_optimize_pose(stage, iteration):
    return (stage == "stage2" and iteration > 2000) or (stage == "stage1" and iteration > 2000)


def apply_pose_delta(world_to_camera, rotation, translation):
    quaternion = rotation / torch.linalg.vector_norm(rotation)
    w, x, y, z = quaternion.unbind()
    delta_R = torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    )).reshape(3, 3)
    R = delta_R @ world_to_camera[:3, :3]
    t = delta_R @ world_to_camera[:3, 3] + translation
    return torch.cat((torch.cat((R, t[:, None]), dim=1), world_to_camera[3:4]), dim=0)


@torch.no_grad()
def update_pose(camera):
    matrix = apply_pose_delta(
        camera._world_view_transform.T, camera.cam_rot_delta, camera.cam_trans_delta
    )
    camera.update_RT(matrix[:3, :3], matrix[:3, 3])
    camera.cam_rot_delta.zero_()
    camera.cam_rot_delta[0] = 1.
    camera.cam_trans_delta.zero_()


def step_pose_optimizer(cameras, optimizer):
    for camera in cameras:
        for parameter in (camera.cam_rot_delta, camera.cam_trans_delta):
            if parameter.grad is None:
                raise RuntimeError(f"No pose gradient for camera {camera.image_name}")
            if not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Non-finite pose gradient for camera {camera.image_name}")
    optimizer.step()
    for camera in cameras:
        update_pose(camera)
    optimizer.zero_grad(set_to_none=True)


def pose_optimization_setup(cameras, opt, checkpoint=None):
    for name in ("cam_rotation_lr", "cam_translation_lr"):
        value = getattr(opt, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    cameras = sorted(cameras, key=lambda camera: camera.image_name)
    names = [camera.image_name for camera in cameras]
    if not names or len(set(names)) != len(names):
        raise ValueError("Pose optimization requires uniquely named training cameras")
    optimizer = torch.optim.Adam([
        {"params": [camera.cam_rot_delta for camera in cameras], "lr": opt.cam_rotation_lr},
        {"params": [camera.cam_trans_delta for camera in cameras], "lr": opt.cam_translation_lr},
    ])
    if checkpoint is not None and os.path.isfile(os.path.join(checkpoint, "gaussians.pth")):
        path = os.path.join(checkpoint, "camera_poses.pth")
        if os.path.isfile(path):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state.get("rotation_parameterization") != "unit_quaternion_wxyz_v1":
                warnings.warn(f"Legacy camera pose optimizer in {path}; resetting optimizer state")
                restore_pose_state(state, cameras)
            else:
                restore_pose_state(state, cameras, optimizer)
        else:
            warnings.warn(f"No camera poses in {checkpoint}; using original poses")
    return cameras, optimizer


def capture_pose_state(cameras, optimizer):
    return {
        "rotation_parameterization": "unit_quaternion_wxyz_v1",
        "camera_names": [camera.image_name for camera in cameras],
        "world_to_camera": [camera._world_view_transform.T.detach().cpu().clone() for camera in cameras],
        "optimizer": optimizer.state_dict(),
    }


def restore_pose_state(state, cameras, optimizer=None):
    if state.get("camera_names") != [camera.image_name for camera in cameras]:
        raise ValueError("Camera pose checkpoint does not match training cameras")
    matrices = state.get("world_to_camera", [])
    if len(matrices) != len(cameras):
        raise ValueError("Camera pose checkpoint has an invalid number of poses")
    with torch.no_grad():
        for camera, matrix in zip(cameras, matrices):
            if matrix.shape != (4, 4) or not torch.isfinite(matrix).all():
                raise ValueError(f"Invalid pose for camera {camera.image_name}")
            matrix = matrix.to(camera.cam_rot_delta.device)
            camera.update_RT(matrix[:3, :3], matrix[:3, 3])
            camera.cam_rot_delta.zero_()
            camera.cam_rot_delta[0] = 1.
            camera.cam_trans_delta.zero_()
    if optimizer is not None:
        if state.get("rotation_parameterization") != "unit_quaternion_wxyz_v1":
            raise ValueError("Camera pose optimizer checkpoint uses an incompatible rotation parameterization")
        optimizer.load_state_dict(state["optimizer"])


def save_pose_state(directory, cameras, optimizer):
    torch.save(capture_pose_state(cameras, optimizer), os.path.join(directory, "camera_poses.pth"))


def load_saved_poses(directory, cameras):
    path = os.path.join(directory, "camera_poses.pth")
    if os.path.isfile(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        restore_pose_state(state, sorted(cameras, key=lambda camera: camera.image_name))
