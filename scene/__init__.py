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

import os
import random
import json
import copy
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:

    gaussians : GaussianModel

    def __init__(self, dataset_args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], include_feature=False, camera_resolutions=None):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = dataset_args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        if include_feature:
            llffhold=None
        else:
            llffhold=8
        if os.path.exists(os.path.join(dataset_args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](dataset_args.source_path, dataset_args.images, dataset_args.depths, dataset_args.eval, dataset_args.train_test_exp, llffhold=llffhold)
        elif os.path.exists(os.path.join(dataset_args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](dataset_args.source_path, dataset_args.white_background, dataset_args.depths, dataset_args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        if camera_resolutions is None:
            camera_configs = [(scale, dataset_args, scale) for scale in resolution_scales]
        else:
            camera_configs = []
            for resolution in dict.fromkeys(camera_resolutions):
                camera_args = copy.copy(dataset_args)
                camera_args.resolution = resolution
                camera_configs.append((resolution, camera_args, 1.0))
        for key, camera_args, resolution_scale in camera_configs:
            print("Loading Training Cameras")
            self.train_cameras[key] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, camera_args, scene_info.is_nerf_synthetic, False)
            print("Loading Test Cameras")
            self.test_cameras[key] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, camera_args, scene_info.is_nerf_synthetic, True)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"), dataset_args.train_test_exp)
        else:
            if getattr(dataset_args, "sky_mask", False):
                self.gaussians.create_from_pcd(
                    scene_info.point_cloud, scene_info.train_cameras + scene_info.test_cameras, self.cameras_extent,
                    downsample_factor=dataset_args.downsample_factor, sky_mask=True,
                )
            else:
                self.gaussians.create_from_pcd(scene_info.point_cloud, scene_info.train_cameras, self.cameras_extent, downsample_factor=dataset_args.downsample_factor)
        self.sky_bounds = getattr(self.gaussians, "sky_bounds", None)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
    
    def getCameras(self):
        return self.cameras
