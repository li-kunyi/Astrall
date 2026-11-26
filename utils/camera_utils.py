#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.cameras import Camera
import numpy as np
from utils.graphics_utils import fov2focal
from PIL import Image
import cv2

WARNED = False


def _load_camera_image(cam_info):
    with Image.open(cam_info.image_path) as source:
        transform = getattr(cam_info, "image_transform", None)
        if transform is None:
            return source.copy()

        if transform["type"] == "undistort":
            image_data = np.asarray(source.convert("RGB"))
            undistorted = cv2.undistort(
                image_data / 255.0,
                transform["camera_matrix"],
                transform["distortion"],
                None,
                transform["camera_matrix"],
            )
            return Image.fromarray((undistorted * 255).astype(np.uint8), "RGB")

        if transform["type"] == "composite_alpha":
            image_data = np.asarray(source.convert("RGBA")) / 255.0
            background = np.asarray(transform["background"])
            composited = (
                image_data[:, :, :3] * image_data[:, :, 3:4]
                + background * (1 - image_data[:, :, 3:4])
            )
            return Image.fromarray((composited * 255).astype(np.uint8), "RGB")

        raise ValueError(f"Unknown camera image transform: {transform['type']}")


def _load_depth_map(cam_info, is_nerf_synthetic):
    depth = cv2.imread(cam_info.depth_path, -1)
    if depth is None:
        raise FileNotFoundError(f"Depth image not found or unreadable: {cam_info.depth_path}")
    scale = 512 if is_nerf_synthetic else float(2**16)
    return depth.astype(np.float32) / scale


def loadCam(args, id, cam_info, resolution_scale, is_nerf_synthetic, is_test_dataset):
    load_all_images = getattr(args, "load_all_images", True)
    image = _load_camera_image(cam_info) if load_all_images else None

    if cam_info.depth_path != "" and load_all_images:
        try:
            invdepthmap = _load_depth_map(cam_info, is_nerf_synthetic)

        except FileNotFoundError:
            print(f"Error: The depth file at path '{cam_info.depth_path}' was not found.")
            raise
        except Exception as e:
            print(f"An unexpected error occurred when trying to read depth at {cam_info.depth_path}: {e}")
            raise
    else:
        invdepthmap = None
    image_loader = None if load_all_images else lambda: _load_camera_image(cam_info)
    depth_loader = None
    if not load_all_images and cam_info.depth_path:
        depth_loader = lambda: _load_depth_map(cam_info, is_nerf_synthetic)
        
    orig_w, orig_h = cam_info.width, cam_info.height
    if args.resolution in [1, 2, 4, 8]:
        resolution = round(orig_w/(resolution_scale * args.resolution)), round(orig_h/(resolution_scale * args.resolution))
    else:  # should be a type that converts to float
        if args.resolution == -1:
            if orig_w > 1600:
                global WARNED
                if not WARNED:
                    print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K.\n "
                        "If this is not desired, please explicitly specify '--resolution/-r' as 1")
                    WARNED = True
                global_down = orig_w / 1600
            else:
                global_down = 1
        else:
            global_down = orig_w / args.resolution
    

        scale = float(global_down) * float(resolution_scale)
        resolution = (int(orig_w / scale), int(orig_h / scale))

    return Camera(resolution, colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, depth_params=cam_info.depth_params,
                  image=image, invdepthmap=invdepthmap,
                  image_name=cam_info.image_name, uid=id, image_path=cam_info.image_path,
                  data_device=args.data_device,
                  train_test_exp=args.train_test_exp, is_test_dataset=is_test_dataset, is_test_view=cam_info.is_test,
                  image_width=resolution[0], image_height=resolution[1],
                  image_loader=image_loader, depth_loader=depth_loader)

def cameraList_from_camInfos(cam_infos, resolution_scale, args, is_nerf_synthetic, is_test_dataset):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale, is_nerf_synthetic, is_test_dataset))

    return camera_list

def camera_to_JSON(id, camera : Camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    serializable_array_2d = [x.tolist() for x in rot]
    camera_entry = {
        'id' : id,
        'img_name' : camera.image_name,
        'width' : camera.width,
        'height' : camera.height,
        'position': pos.tolist(),
        'rotation': serializable_array_2d,
        'fy' : fov2focal(camera.FovY, camera.height),
        'fx' : fov2focal(camera.FovX, camera.width)
    }
    return camera_entry