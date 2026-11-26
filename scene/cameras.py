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

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrix
from utils.camera_pose import apply_pose_delta
from utils.general_utils import PILtoTorch
import cv2
import os
import pickle

class Camera(nn.Module):
    def __init__(self, resolution, colmap_id, R, T, FoVx, FoVy, depth_params, image, invdepthmap,
                 image_name, uid, image_path=None,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",
                 train_test_exp = False, is_test_dataset = False, is_test_view = False,
                 image_width=None, image_height=None, image_loader=None, depth_loader=None
                 ):
        super(Camera, self).__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.image_path = image_path
        self._image_loader = image_loader
        self._depth_loader = depth_loader
        self._depth_params = depth_params
        self._resolution = resolution
        self._train_test_exp = train_test_exp
        self._is_test_dataset = is_test_dataset
        self._is_test_view = is_test_view

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device" )
            self.data_device = torch.device("cuda")

        self.alpha_mask = None
        self.original_image = None
        if image is not None:
            self._set_image(image)
        else:
            if image_width is None or image_height is None:
                raise ValueError("Image dimensions are required when camera images are deferred.")
            self.image_width = image_width
            self.image_height = image_height

        self.invdepthmap = None
        self.depth_reliable = False
        self.depth_mask = None
        if invdepthmap is not None:
            self._set_depthmap(invdepthmap)

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale
        self.gt_depth_scale = nn.Parameter(torch.tensor(1.0, device="cuda"))
        self.gt_depth_shift = nn.Parameter(torch.tensor(0.0, device="cuda"))

        self.world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.cam_rot_delta = nn.Parameter(torch.tensor([1., 0., 0., 0.], device=self.world_view_transform.device))
        self.cam_trans_delta = nn.Parameter(torch.zeros(3, device=self.world_view_transform.device))
        self._pose_optimization_enabled = False
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        
        self.x = None
        self.y = None
        if image is not None:
            self._create_pixel_coordinates()

    @property
    def world_view_transform(self):
        if getattr(self, "_pose_optimization_enabled", False):
            return apply_pose_delta(
                self._world_view_transform.T, self.cam_rot_delta, self.cam_trans_delta
            ).T
        return self._world_view_transform

    @world_view_transform.setter
    def world_view_transform(self, value):
        self._world_view_transform = value

    @property
    def full_proj_transform(self):
        if getattr(self, "_pose_optimization_enabled", False):
            return self.world_view_transform @ self.projection_matrix
        return self._full_proj_transform

    @full_proj_transform.setter
    def full_proj_transform(self, value):
        self._full_proj_transform = value

    @property
    def camera_center(self):
        if getattr(self, "_pose_optimization_enabled", False):
            return self.world_view_transform.inverse()[3, :3]
        return self._camera_center

    @camera_center.setter
    def camera_center(self, value):
        self._camera_center = value

    def update_RT(self, R, t):
        R = R.to(device=self._world_view_transform.device, dtype=self._world_view_transform.dtype)
        t = t.to(device=self._world_view_transform.device, dtype=self._world_view_transform.dtype)
        self.R = R.detach().T
        self.T = t.detach()
        bottom = R.new_tensor([[0., 0., 0., 1.]])
        self._world_view_transform = torch.cat(
            (torch.cat((R.detach(), t.detach().unsqueeze(1)), dim=1), bottom), dim=0
        ).T
        self._full_proj_transform = self._world_view_transform @ self.projection_matrix
        self._camera_center = self._world_view_transform.inverse()[3, :3]

    def _set_image(self, image):
        resized_image_rgb = PILtoTorch(image, self._resolution)
        self.original_image = resized_image_rgb[:3, ...].clamp(0.0, 1.0).to(self.data_device)
        if resized_image_rgb.shape[0] == 4:
            self.alpha_mask = resized_image_rgb[3:4, ...].to(self.data_device)
        else:
            self.alpha_mask = torch.ones_like(self.original_image[0:1, ...])

        if self._train_test_exp and self._is_test_view:
            if self._is_test_dataset:
                self.alpha_mask[..., :self.alpha_mask.shape[-1] // 2] = 0
            else:
                self.alpha_mask[..., self.alpha_mask.shape[-1] // 2:] = 0

        self.image_width = self.original_image.shape[2]
        self.image_height = self.original_image.shape[1]

    def _set_depthmap(self, invdepthmap):
        self.depth_mask = torch.ones_like(self.alpha_mask)
        self.invdepthmap = cv2.resize(invdepthmap, self._resolution)
        self.invdepthmap[self.invdepthmap < 0] = 0
        self.depth_reliable = True

        if self._depth_params is not None:
            if (
                self._depth_params["scale"] < 0.2 * self._depth_params["med_scale"]
                or self._depth_params["scale"] > 5 * self._depth_params["med_scale"]
            ):
                self.depth_reliable = False
                self.depth_mask *= 0

            if self._depth_params["scale"] > 0:
                self.invdepthmap = (
                    self.invdepthmap * self._depth_params["scale"]
                    + self._depth_params["offset"]
                )

        if self.invdepthmap.ndim != 2:
            self.invdepthmap = self.invdepthmap[..., 0]
        self.invdepthmap = torch.from_numpy(self.invdepthmap[None]).to(self.data_device)

    def _create_pixel_coordinates(self):
        y, x = torch.meshgrid(
            torch.arange(0, self.image_height, device="cuda"),
            torch.arange(0, self.image_width, device="cuda"),
        )
        self.x = x.reshape(-1, 1)
        self.y = y.reshape(-1, 1)

    def load_image(self):
        if self.original_image is not None:
            return self.original_image
        if self._image_loader is None:
            raise RuntimeError(f"No deferred image loader is available for {self.image_name}.")

        self._set_image(self._image_loader())
        if self._depth_loader is not None:
            invdepthmap = self._depth_loader()
            if invdepthmap is not None:
                self._set_depthmap(invdepthmap)
        self._create_pixel_coordinates()
        return self.original_image

    def unload_image(self):
        if self._image_loader is None:
            return
        self.original_image = None
        self.alpha_mask = None
        self.x = None
        self.y = None
        if self._depth_loader is not None:
            self.invdepthmap = None
            self.depth_mask = None
            self.depth_reliable = False


    def get_instance_masks(self, instance_mask_dir, levels=['m']):
        image_name = os.path.splitext(self.image_name)[0]
        instance_mask_name = os.path.join(instance_mask_dir, image_name)

        masks = np.load(instance_mask_name + "_seg_map.npy", allow_pickle=True).item()
        instance_masks = {}
        for l in levels:
            instance_masks[l] = torch.from_numpy(masks[l]).cuda()
        return instance_masks
    
    def load_target_feature(self, target_feature_dir, H, W, level='l'):
        image_name = self.image_name.split('.')[0]

        target_feature_name = os.path.join(target_feature_dir, image_name.split('.')[0])
        
        masks = np.load(target_feature_name + '_seg_map.npy', allow_pickle=True).item()
        seg_map = torch.from_numpy(masks[level]).cuda()  # seg_map: torch.Size([H, W]), use level 'l'
        features = torch.from_numpy(np.load(target_feature_name + '_feats_compressed.npy', allow_pickle=True)).cuda().float() # feature_map: [N, D] or [N, h, w, D] (dinov3), use level 'l'

        seg_map = F.interpolate(seg_map.unsqueeze(0).unsqueeze(0).float(), 
                                size=(H, W), mode="nearest").squeeze(0).squeeze(0).long()

        feature_map, valid_mask = self.get_feature_map(seg_map, features)
       
        return feature_map, valid_mask, seg_map
    
    def get_feature_map(self, seg_map, feature_map):
        H, W = seg_map.shape

        y, x = torch.meshgrid(torch.arange(0, H, device='cuda'), torch.arange(0, W, device='cuda'))
        x = x.reshape(-1, 1)
        y = y.reshape(-1, 1)

        seg = seg_map[y, x].squeeze(-1).long()
        mask = seg != -1
        _point_feature = feature_map[seg].squeeze(0)
        mask = mask.reshape(H, W)
        
        point_feature = _point_feature.reshape(H, W, -1).permute(2, 0, 1)
       
        return point_feature, mask
        
class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height    
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
