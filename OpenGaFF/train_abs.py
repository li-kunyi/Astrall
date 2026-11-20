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
import math
import json
import hashlib
import tempfile
import warnings
import re
from datetime import datetime
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from gsplat import DefaultStrategy
from gsplat.strategy.ops import remove, reset_opa
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from utils.loss_utils import l1_loss, l2_loss, ssim, get_cluster_centroids, cosine_similarity, similarity_loss, uniformity_loss, contrastive_clustering_loss_fast
from utils.loss_utils import entropy_loss, consistency_loss
from utils.loss_utils import masked_wavelet_detail_loss
from utils.geometry_utils import depth_to_normal, depths_to_points
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from utils.viewpoint_sampler import ViewpointSampler, load_camera_image
from argparse import ArgumentParser, Namespace
from arguments.args_block import ModelParams, PipelineParams, OptimizationParams
from model.model import Attention
from model.light_refinement import LightRefinement
from utils.vis_utils import visualizer_ply, visualizer_rgb, visualizer_semantic, visualizer_slot
from preprocessor.cluster_language_slot import clustering
from sklearn.decomposition import PCA

def load_image_mask(viewpoint_cam, dataset):
    if viewpoint_cam.image_path is None:
        raise ValueError(f"Image path is unavailable for camera {viewpoint_cam.image_name}")

    image_dir = os.path.join(dataset.source_path, dataset.images or "images")
    relative_image_path = os.path.relpath(viewpoint_cam.image_path, image_dir)
    if relative_image_path == os.pardir or relative_image_path.startswith(os.pardir + os.sep):
        raise ValueError(f"Camera image path is outside the configured images directory: {viewpoint_cam.image_path}")

    relative_mask_path = os.path.splitext(relative_image_path)[0] + ".png"
    mask_path = os.path.join(dataset.source_path, "masks", relative_mask_path)
    with Image.open(mask_path) as mask_image:
        mask_image = mask_image.convert("L").resize(
            (viewpoint_cam.image_width, viewpoint_cam.image_height),
            Image.Resampling.NEAREST,
        )
        image_mask = torch.from_numpy(np.array(mask_image, copy=True)) > 0

    if not image_mask.any():
        raise ValueError(f"Mask contains no non-zero pixels: {mask_path}")
    return image_mask


def load_gt_depth(viewpoint_cam, dataset):
    if viewpoint_cam.image_path is None:
        raise ValueError(f"Image path is unavailable for camera {viewpoint_cam.image_name}")
    image_dir = os.path.join(dataset.source_path, dataset.images or "images")
    relative_path = os.path.relpath(viewpoint_cam.image_path, image_dir)
    if relative_path == os.pardir or relative_path.startswith(os.pardir + os.sep):
        raise ValueError(f"Camera image path is outside the configured images directory: {viewpoint_cam.image_path}")
    depth_path = os.path.join(dataset.source_path, "depths", os.path.splitext(relative_path)[0] + ".png")
    with Image.open(depth_path) as depth_image:
        if depth_image.format != "PNG" or depth_image.mode not in ("I", "I;16", "I;16B", "I;16L"):
            raise ValueError(f"Expected a single-channel 16-bit depth PNG: {depth_path}")
        depth_image = depth_image.resize(
            (viewpoint_cam.image_width, viewpoint_cam.image_height), Image.Resampling.NEAREST
        )
        depth = torch.from_numpy(np.array(depth_image, dtype=np.float32, copy=True)) / 1000.0
    if not (depth > 0).any():
        raise ValueError(f"Depth image contains no valid pixels: {depth_path}")
    return depth.unsqueeze(0)


def normal_consistency_loss(rendered_normal, depth_normal, margin=0, mask=None):
    if rendered_normal.ndim == 4 and rendered_normal.shape[0] == 1:
        rendered_normal = rendered_normal.squeeze(0)
    if (
        rendered_normal.ndim == 3
        and rendered_normal.shape != depth_normal.shape
        and rendered_normal.shape[0] == 3
        and rendered_normal.shape[1:] == depth_normal.shape[:2]
    ):
        rendered_normal = rendered_normal.permute(1, 2, 0)
    if rendered_normal.shape != depth_normal.shape:
        raise ValueError(
            "Rendered normal and depth-derived normal shapes differ: "
            f"{tuple(rendered_normal.shape)} vs {tuple(depth_normal.shape)}"
        )

    rendered_normal = F.normalize(rendered_normal.float(), dim=-1, eps=1e-6)
    depth_normal = F.normalize(depth_normal.float(), dim=-1, eps=1e-6)
    if margin > 0:
        rendered_normal = rendered_normal[margin:-margin, margin:-margin]
        depth_normal = depth_normal[margin:-margin, margin:-margin]
        if mask is not None:
            mask = mask[margin:-margin, margin:-margin]

    valid_mask = (
        torch.isfinite(rendered_normal).all(dim=-1)
        & torch.isfinite(depth_normal).all(dim=-1)
        & (torch.linalg.vector_norm(rendered_normal, dim=-1) > 1e-6)
        & (torch.linalg.vector_norm(depth_normal, dim=-1) > 1e-6)
    )
    if mask is not None:
        if mask.shape != valid_mask.shape:
            raise ValueError("Normal supervision mask has an unexpected shape")
        valid_mask = valid_mask & mask
    if not valid_mask.any():
        return 0.0

    cosine_loss = (
        1.0 - (rendered_normal * depth_normal).sum(dim=-1)
    )[valid_mask].mean()

    vector_l1_loss = l1_loss(
        rendered_normal[valid_mask],
        depth_normal[valid_mask],
    )
    return 0.8 * cosine_loss + 0.2 * vector_l1_loss


def gt_depth_losses(viewpoint_cam, gt_depth, image_mask, render_pkg, opt, loss_weight_scale=1.0):
    rendered_depth = render_pkg["depth"]
    if rendered_depth.shape != gt_depth.shape or gt_depth.ndim != 3 or gt_depth.shape[0] != 1:
        raise ValueError(f"Depth shapes differ for {viewpoint_cam.image_name}: "
                         f"{tuple(gt_depth.shape)} vs {tuple(rendered_depth.shape)}")
    valid = torch.isfinite(gt_depth[0]) & (gt_depth[0] > 0.1)
    valid = valid & torch.isfinite(rendered_depth[0]) & (rendered_depth[0] > 0.1)
    if image_mask is not None:
        valid = valid & image_mask
    corrected = viewpoint_cam.gt_depth_scale * gt_depth + viewpoint_cam.gt_depth_shift
    loss_mask = valid.clone()
    if opt.margin > 0:
        loss_mask[:opt.margin, :] = False
        loss_mask[-opt.margin:, :] = False
        loss_mask[:, :opt.margin] = False
        loss_mask[:, -opt.margin:] = False
    if not loss_mask.any():
        return 0.0, {"gt_depth_loss": 0.0}

    depth_loss = l1_loss(1/(rendered_depth[0][loss_mask]+1e-8), 1/(corrected[0][loss_mask]+1e-8))
    total = loss_weight_scale * opt.lambda_gt_depth * depth_loss
    metrics = {"gt_depth_loss": depth_loss}
    if opt.lambda_gt_depth_normal > 0:
        rendered_normal = render_pkg.get("normals")
        if rendered_normal is None:
            raise RuntimeError("GT depth normal supervision requires rendered normals from gsplat")
        depth_normal, _ = depth_to_normal(viewpoint_cam, corrected, world_frame=True)
        rendered_depth_normal, _ = depth_to_normal(viewpoint_cam, rendered_depth, world_frame=True)

        normal_mask = torch.zeros_like(valid)
        normal_mask[1:-1, 1:-1] = (
            valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
            & valid[1:-1, :-2] & valid[1:-1, 2:]
        )
        gt_normal_loss = normal_consistency_loss(
            rendered_depth_normal, depth_normal, margin=opt.margin, mask=normal_mask
        )
        total = total + loss_weight_scale * opt.lambda_gt_depth_normal * gt_normal_loss
        metrics["gt_depth_normal_loss"] = gt_normal_loss
    return total, metrics


def depth_calibration_setup(cameras, dataset, opt, checkpoint, lr_scale=1.0):
    keyed_cameras = []
    image_dir = os.path.join(dataset.source_path, dataset.images or "images")
    for camera in cameras:
        if camera.image_path is None:
            raise ValueError(f"Image path is unavailable for camera {camera.image_name}")
        key = os.path.relpath(camera.image_path, image_dir)
        if key == os.pardir or key.startswith(os.pardir + os.sep):
            raise ValueError(f"Camera image path is outside the configured images directory: {camera.image_path}")
        keyed_cameras.append((key, camera))
    keyed_cameras.sort(key=lambda item: item[0])
    keys = [key for key, _ in keyed_cameras]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Depth supervision requires uniquely named training cameras")
    parameters = [parameter for _, camera in keyed_cameras
                  for parameter in (camera.gt_depth_scale, camera.gt_depth_shift)]
    optimizer = torch.optim.Adam(parameters, lr=opt.gt_depth_lr * lr_scale)
    if checkpoint is not None and os.path.exists(os.path.join(checkpoint, "gaussians.pth")):
        state_path = os.path.join(checkpoint, "gt_depth_calibration.pth")
        if not os.path.exists(state_path):
            warnings.warn(f"No GT depth calibration in {checkpoint}; initializing scale and shift")
        else:
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["camera_keys"] != keys or len(state["parameters"]) != len(keys):
                raise ValueError("GT depth calibration checkpoint does not match training cameras")
            with torch.no_grad():
                for (_, camera), values in zip(keyed_cameras, state["parameters"]):
                    camera.gt_depth_scale.copy_(values[0])
                    camera.gt_depth_shift.copy_(values[1])
            optimizer.load_state_dict(state["optimizer"])
    return keyed_cameras, optimizer


def save_depth_calibration(checkpoint, keyed_cameras, optimizer):
    torch.save({
        "camera_keys": [key for key, _ in keyed_cameras],
        "parameters": [(camera.gt_depth_scale.detach().cpu(), camera.gt_depth_shift.detach().cpu())
                       for _, camera in keyed_cameras],
        "optimizer": optimizer.state_dict(),
    }, os.path.join(checkpoint, "gt_depth_calibration.pth"))


def remove_impulse_noise(image):
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Denoising expects a 3-channel CHW image")
    height, width = image.shape[-2:]
    if height == 0 or width == 0:
        return image.clone()
    radius = 24
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    spatial = torch.exp(-offsets.square() / (2 * 12.0 ** 2))
    result = image
    
    padded = F.pad(result.unsqueeze(0), (radius, radius, radius, radius), mode="replicate").squeeze(0)
    denoised = torch.empty_like(result)
    for top in range(0, height, 256):
        bottom = min(top + 256, height)
        for left in range(0, width, 256):
            right = min(left + 256, width)
            center = result[:, top:bottom, left:right]
            total = torch.zeros_like(center)
            weight_sum = torch.zeros_like(center[0])
            for y in range(2 * radius + 1):
                neighbors = torch.stack([
                    padded[:, top + y:bottom + y, left + x:right + x]
                    for x in range(2 * radius + 1)
                ])
                difference = neighbors - center.unsqueeze(0)
                weights = (spatial[y] * spatial[:, None, None] *
                            torch.exp(-difference.square().mean(dim=1) / (2 * 0.15 ** 2)))
                total = total + (weights.unsqueeze(1) * difference).sum(dim=0)
                weight_sum = weight_sum + weights.sum(dim=0)
            denoised[:, top:bottom, left:right] = center + total / weight_sum.unsqueeze(0)
    result = denoised
    return result


def appearance_losses(image, gt_image, image_mask, viewpoint_cam, opt,
                      refined_image=None):
    if refined_image is not None and refined_image.shape != image.shape:
        raise ValueError(
            f"Refined and rendered image shapes differ: {tuple(refined_image.shape)} vs {tuple(image.shape)}"
        )
    if getattr(opt, "denoise_gt_image", True):
        gt_image = remove_impulse_noise(gt_image)
    if opt.margin > 0:
        image_crop = image[:, opt.margin:-opt.margin, opt.margin:-opt.margin]
        l1_image_crop = (refined_image if refined_image is not None else image)[
            :, opt.margin:-opt.margin, opt.margin:-opt.margin
        ]
        gt_image_crop = gt_image[:, opt.margin:-opt.margin, opt.margin:-opt.margin]
        image_mask_crop = image_mask[opt.margin:-opt.margin, opt.margin:-opt.margin] if image_mask is not None else None
    else:
        image_crop, gt_image_crop, image_mask_crop = image, gt_image, image_mask
        l1_image_crop = refined_image if refined_image is not None else image
    if image_mask_crop is not None:
        if not image_mask_crop.any():
            raise ValueError(f"Mask has no valid pixels after applying the image margin: {viewpoint_cam.image_name}")
        Ll1 = l1_loss(l1_image_crop[:, image_mask_crop], gt_image_crop[:, image_mask_crop])
    else:
        Ll1 = l1_loss(l1_image_crop, gt_image_crop)
    ssim_value = ssim(image_crop, gt_image_crop, mask=image_mask_crop)
    loss = ((1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value))
    return loss, {"l1_loss": Ll1}, gt_image


def depth_normal_losses(render_pkg, viewpoint_cam, opt):
    rendered_normal = render_pkg["normals"]
    depth_normal, _ = depth_to_normal(viewpoint_cam, render_pkg["depth"], world_frame=True)
    normal_loss = normal_consistency_loss(rendered_normal, depth_normal, margin=opt.margin)
    render_pkg["rendered_normal"] = rendered_normal
    render_pkg["depth_normals"] = depth_normal
    return opt.lambda_normal * normal_loss, {"normal_loss": normal_loss}


def scaling_losses(render_pkg, gaussians, opt):
    scaling = gaussians.get_scaling[render_pkg["visibility_filter"]]
    scaling_loss = (torch.relu(scaling.max(dim=1).values - 0.1).square()).mean()
    return opt.lambda_scaling * scaling_loss, {"scaling_loss": scaling_loss}


def instance_losses(viewpoint_cam, gaussians, pipe, bg, dataset, opt, level, image_mask, render_pkg):
    ins_pkg = render(viewpoint_cam, gaussians, pipe, bg, render_instance=True, render_rgb=False)
    instance_feature = ins_pkg["render_ins_feature"]
    render_pkg["render_ins_feature"] = instance_feature
    _, H, W = instance_feature.shape
    feature_image_mask = None
    if image_mask is not None:
        feature_image_mask = F.interpolate(
            image_mask.float().unsqueeze(0).unsqueeze(0), size=(H, W), mode="nearest",
        ).squeeze(0).squeeze(0).bool()
    gt_feature, valid_mask, gt_instance_masks = viewpoint_cam.load_target_feature(dataset.lf_path, H, W, level=level)
    gt_instance_masks = F.interpolate(
        gt_instance_masks.unsqueeze(0).unsqueeze(0).float(), size=(H, W), mode="nearest",
    ).squeeze(0).squeeze(0)
    instance_mask_flat = gt_instance_masks.cuda().long()
    if feature_image_mask is not None:
        instance_mask_flat[~feature_image_mask] = -1
    instance_mask_flat = instance_mask_flat.flatten(0, 1)
    instance_feature_flat = instance_feature.reshape(opt.ins_feature_dim, -1).permute(1, 0)
    if opt.use_preprocessed_feature:
        cons_loss = consistency_loss(instance_feature_flat, instance_mask_flat)
        feature_valid_mask = valid_mask & feature_image_mask if feature_image_mask is not None else valid_mask
        valid_instance_feature = instance_feature[:, feature_valid_mask].permute(1, 0)
        valid_gt_feature = gt_feature[:, feature_valid_mask].permute(1, 0)
        ins_loss = cosine_similarity(valid_instance_feature, valid_gt_feature) + l1_loss(valid_instance_feature, valid_gt_feature)
        return opt.lambda_cons * cons_loss + opt.lambda_ins * ins_loss, {
            "ins_loss": ins_loss, "cons_loss": cons_loss,
        }
    ins_loss = contrastive_clustering_loss_fast(instance_feature_flat, instance_mask_flat)
    return opt.lambda_cons * ins_loss, {"ins_loss": ins_loss}


GAUSSIAN_ATTRIBUTES = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
GAUSSIAN_STATS = ("max_radii2D", "xyz_gradient_accum", "denom")
STAGE2_LEARNING_RATE_SCALE = 1.0
STRATEGY_PARAMETERS = {
    "means": ("_xyz", "xyz"),
    "scales": ("_scaling", "scaling"),
    "quats": ("_rotation", "rotation"),
    "opacities": ("_opacity", "opacity"),
    "features_dc": ("_features_dc", "f_dc"),
    "features_rest": ("_features_rest", "f_rest"),
}


def partition_viewpoints(cameras, num_blocks, overlap=0):
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    if overlap < 0:
        raise ValueError("block_overlap must be non-negative")
    groups = {}
    for camera in cameras:
        name = os.path.splitext(camera.image_name)[0]
        match = re.fullmatch(r"(.+)_cam([012])", name)
        if match is None:
            raise ValueError(f"Expected an image name ending in _cam0, _cam1 or _cam2: {camera.image_name}")
        groups.setdefault(match.group(1), []).append(camera)
    if len(groups) < num_blocks:
        raise ValueError(f"Cannot split {len(groups)} viewpoints into {num_blocks} non-empty blocks")
    ordered = [sorted(groups[key], key=lambda camera: camera.image_name) for key in sorted(groups)]
    quotient, remainder = divmod(len(ordered), num_blocks)
    if num_blocks > 1 and overlap > quotient + (remainder >= num_blocks - 1):
        raise ValueError("block_overlap cannot exceed the size of a preceding block")
    blocks, offset = [], 0
    for index in range(num_blocks):
        size = quotient + (index < remainder)
        start = offset - overlap if index else offset
        blocks.append([camera for group in ordered[start:offset + size] for camera in group])
        offset += size
    return blocks


def move_gaussians(gaussians, device):
    gaussians.optimizer = None
    gaussians.ins_optimizer = None
    for name in GAUSSIAN_ATTRIBUTES:
        value = getattr(gaussians, name)
        setattr(gaussians, name, torch.nn.Parameter(value.detach().to(device)))
    for name in GAUSSIAN_STATS:
        setattr(gaussians, name, torch.empty(0, device=device))


@torch.no_grad()
def block_visibility(cameras, gaussians, pipe, background):
    move_gaussians(gaussians, background.device)
    try:
        visible = torch.zeros(
            gaussians.get_xyz.shape[0], dtype=torch.bool, device=background.device,
        )
        for camera in cameras:
            visible |= render(camera, gaussians, pipe, background, render_instance=False,
                              render_normals=False)["visibility_filter"]

        if not visible.any():
            raise ValueError("No Gaussians are visible from the cameras in this block")
        return visible.cpu()
    finally:
        move_gaussians(gaussians, "cpu")


def extract_block_gaussians(gaussians, visible, opt, device):
    block = GaussianModel(gaussians.max_sh_degree, gaussians.optimizer_type, opt)
    block.active_sh_degree = gaussians.active_sh_degree
    block.spatial_lr_scale = gaussians.spatial_lr_scale
    for name in GAUSSIAN_ATTRIBUTES:
        setattr(block, name, torch.nn.Parameter(getattr(gaussians, name).detach()[visible].to(device)))
    block.max_radii2D = torch.zeros(block.get_xyz.shape[0], device=block.get_xyz.device)
    block.training_setup(opt)
    return block


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_run_signature(stage1_file, blocks, dataset, opt, pipe):
    optimization = vars(opt).copy()
    for name in ("stage1_resolution", "stage2_resolution", "stage3_resolution"):
        if optimization.get(name, 0) == 0:
            optimization.pop(name, None)
    optimization.pop("merge_voxel_size", None)
    if optimization.get("num_render_views", 1) == 1:
        optimization.pop("num_render_views", None)
    use_light_refinement = optimization.pop("use_light_refinement", False)
    if not use_light_refinement:
        for suffix in (1, 2, 3):
            optimization.pop(f"light_refine_lr_init_{suffix}", None)
            optimization.pop(f"light_refine_lr_final_{suffix}", None)
    config = {
        "densification": "gsplat_default_v1",
        "stage2_learning_rate_scale": STAGE2_LEARNING_RATE_SCALE,
        "stage1_sha256": file_sha256(stage1_file),
        "blocks": [[camera.image_name for camera in block] for block in blocks],
        "dataset": vars(dataset),
        "optimization": optimization,
        "pipeline": {key: value for key, value in vars(pipe).items() if key != "debug"},
    }
    if use_light_refinement:
        config["light_refinement"] = {
            "architecture": "residual_cnn_v1",
            "embedding_dim": LightRefinement.embedding_dim,
        }

    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def share_depth_calibration(camera_sets):
    cameras = camera_sets[0]
    by_name = {camera.image_name: camera for camera in cameras}
    if len(by_name) != len(cameras):
        raise ValueError("Depth calibration requires unique camera names")
    for views in camera_sets[1:]:
        if len(views) != len(by_name) or {camera.image_name for camera in views} != set(by_name):
            raise ValueError("Training cameras differ across stage resolutions")
        for camera in views:
            original = by_name[camera.image_name]
            camera.gt_depth_scale = original.gt_depth_scale
            camera.gt_depth_shift = original.gt_depth_shift


def _light_refinement_checkpoint_state(light_refinement, camera_names):
    return {
        "architecture": "residual_cnn_v1",
        "embedding_dim": LightRefinement.embedding_dim,
        "camera_names": list(camera_names),
        "state_dict": {
            key: value.detach().cpu() for key, value in light_refinement.state_dict().items()
        },
    }


def save_light_refinement_checkpoint(checkpoint, light_refinement, light_optimizer, camera_names):
    state = _light_refinement_checkpoint_state(light_refinement, camera_names)
    state["optimizer"] = light_optimizer.state_dict()
    torch.save(state, os.path.join(checkpoint, "light_refinement.pth"))


def load_light_refinement_checkpoint(checkpoint, light_refinement, light_optimizer, camera_names):
    path = os.path.join(checkpoint, "light_refinement.pth")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("architecture") != "residual_cnn_v1":
        raise ValueError(f"Unsupported light-refinement checkpoint architecture: {path}")
    if state.get("embedding_dim") != LightRefinement.embedding_dim:
        raise ValueError(f"Light-refinement embedding dimension does not match: {path}")
    if state.get("camera_names") != list(camera_names):
        raise ValueError(f"Light-refinement checkpoint cameras do not match training cameras: {path}")
    if "optimizer" not in state:
        raise ValueError(f"Light-refinement checkpoint is missing optimizer state: {path}")
    light_refinement.load_state_dict(state["state_dict"])
    light_optimizer.load_state_dict(state["optimizer"])


def save_block_ply(path, block):
    ply_path = os.path.splitext(path)[0] + ".ply"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(ply_path), suffix=".ply", delete=False) as file:
            temporary = file.name
        block.save_ply(temporary)
        os.replace(temporary, ply_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def save_block(path, block, signature, cameras, gt_depth,
               light_refinement=None, light_optimizer=None, light_camera_names=None):
    if (light_refinement is None) != (light_optimizer is None):
        raise ValueError("Light refinement model and optimizer must be saved together")
    if light_refinement is not None and light_camera_names is None:
        raise ValueError("Light-refinement checkpoint requires the training camera names")
    state = {
        "signature": signature,
        "merge_format": "spatial_voxel_v1",
        "active_sh_degree": block.active_sh_degree,
        "spatial_lr_scale": block.spatial_lr_scale,
        "gaussians": {name: getattr(block, name).detach().cpu() for name in GAUSSIAN_ATTRIBUTES},
        "depth_calibration": ([(camera.gt_depth_scale.detach().cpu().clone(),
                                camera.gt_depth_shift.detach().cpu().clone())
                               for camera in cameras] if gt_depth else None),
    }
    if light_refinement is not None:
        state["light_refinement"] = _light_refinement_checkpoint_state(
            light_refinement, light_camera_names,
        )
        state["light_optimizer"] = light_optimizer.state_dict()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_block_ply(path, block)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".tmp", delete=False) as file:
            temporary = file.name
            torch.save(state, file)
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def load_block(path, signature, cameras, gt_depth, restore_depth=True):
    state = torch.load(path, map_location="cpu")
    if state["signature"] != signature:
        raise ValueError(f"Stage 2 block checkpoint does not match the current run: {path}")
    if state.get("merge_format") != "spatial_voxel_v1":
        raise ValueError(f"Stage 2 block checkpoint predates spatial merging; retrain the block: {path}")
    calibration = state["depth_calibration"]
    if gt_depth:
        if calibration is None or len(calibration) != len(cameras):
            raise ValueError(f"Invalid depth calibration in block checkpoint: {path}")
        if restore_depth:
            with torch.no_grad():
                for camera, (scale, shift) in zip(cameras, calibration):
                    camera.gt_depth_scale.copy_(scale)
                    camera.gt_depth_shift.copy_(shift)
    elif calibration is not None:
        raise ValueError(f"Unexpected depth calibration in block checkpoint: {path}")
    return state


def merge_block_gaussians(paths, signature, blocks, dataset, opt):
    voxel_size = opt.merge_voxel_size
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("merge_voxel_size must be finite and positive")
    if not paths or len(paths) != len(blocks):
        raise ValueError("Stage 2 block paths and camera lists must be non-empty and match")
    merged = {name: [] for name in GAUSSIAN_ATTRIBUTES}
    voxel_coords = []
    counts = []
    active_sh_degree = None
    spatial_lr_scale = None
    for path, cameras in zip(paths, blocks):
        state = load_block(path, signature, cameras, opt.gt_depth)
        if active_sh_degree is not None and (state["active_sh_degree"] != active_sh_degree
                                             or state["spatial_lr_scale"] != spatial_lr_scale):
            raise ValueError(f"Inconsistent Gaussian metadata in block checkpoint: {path}")
        active_sh_degree = state["active_sh_degree"]
        spatial_lr_scale = state["spatial_lr_scale"]
        xyz = state["gaussians"]["_xyz"]
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"Invalid Gaussian positions in block checkpoint: {path}")
        cells = torch.floor(xyz.to(torch.float64) / voxel_size)
        if not torch.isfinite(cells).all() or (cells.abs() >= 2**62).any():
            raise ValueError(f"Invalid Gaussian voxel coordinates in block checkpoint: {path}")
        counts.append(len(xyz))
        voxel_coords.append(cells.to(torch.int64))
        for name in GAUSSIAN_ATTRIBUTES:
            tensor = state["gaussians"][name]
            if tensor.shape[0] != len(xyz):
                raise ValueError(f"Inconsistent Gaussian attribute lengths in block checkpoint: {path}")
            merged[name].append(tensor)
    if sum(counts) == 0:
        raise ValueError("No Gaussians remain in stage 2 block checkpoints")

    if len(paths) > 1:
        if sum(counts) > (2**63 - 1) // len(paths):
            raise ValueError("Too many Gaussian/block pairs for spatial merging")
        _, voxel_ids = torch.unique(
            torch.cat(voxel_coords), dim=0, return_inverse=True,
        )
        num_voxels = int(voxel_ids.max().item()) + 1
        block_ids = torch.repeat_interleave(torch.arange(len(paths)), torch.tensor(counts))
        pairs = torch.unique(voxel_ids * len(paths) + block_ids)
        # A random pair ordering makes the first block in each voxel uniformly random.
        shuffled_pairs = pairs[torch.randperm(len(pairs))]
        pair_voxels = torch.div(shuffled_pairs, len(paths), rounding_mode="floor")
        first = torch.full((num_voxels,), len(pairs), dtype=torch.long)
        first.scatter_reduce_(
            0, pair_voxels, torch.arange(len(pairs)), reduce="amin", include_self=True,
        )
        selected_blocks = shuffled_pairs[first] % len(paths)
        masks = (selected_blocks[voxel_ids] == block_ids).split(counts)
        for name in GAUSSIAN_ATTRIBUTES:
            merged[name] = [tensor[mask] for tensor, mask in zip(merged[name], masks)]

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    gaussians.active_sh_degree = active_sh_degree
    gaussians.spatial_lr_scale = spatial_lr_scale
    for name, tensors in merged.items():
        setattr(gaussians, name, torch.nn.Parameter(torch.cat(tensors, dim=0)))
    return gaussians


def gaussian_optimizer_views(gaussians):
    optimizer = gaussians.optimizer
    if not isinstance(optimizer, torch.optim.Adam):
        raise ValueError("gsplat densification requires the default Adam optimizer")
    groups = {group["name"]: group for group in optimizer.param_groups}
    params, optimizers = {}, {}
    for key, (attribute, group_name) in STRATEGY_PARAMETERS.items():
        group = groups[group_name]
        param = getattr(gaussians, attribute)
        if len(group["params"]) != 1 or group["params"][0] is not param:
            raise ValueError(f"Gaussian optimizer group {group_name} does not match {attribute}")
        params[key] = param
        # gsplat requires one optimizer per parameter; share the real group's state and settings.
        view = torch.optim.Adam([param], lr=0.0)
        view.param_groups = [group]
        view.state = optimizer.state
        optimizers[key] = view
    return params, optimizers


def setup_densification(gaussians, opt, scene_scale):
    params, optimizers = gaussian_optimizer_views(gaussians)
    strategy = DefaultStrategy(
        prune_opa=0.05,
        grow_grad2d=opt.densify_grad_threshold,
        grow_scale3d=opt.percent_dense,
        refine_start_iter=opt.densify_from_iter,
        refine_stop_iter=opt.densify_until_iter,
        refine_every=opt.densification_interval,
        reset_every=opt.opacity_reset_interval,
        absgrad=opt.abs_grad,
    )
    strategy.check_sanity(params, optimizers)
    return strategy, strategy.initialize_state(scene_scale=scene_scale), params, optimizers


def _set_stage2_learning_rates(gaussians, opt):
    groups = {group["name"]: group for group in gaussians.optimizer.param_groups}
    learning_rates = {
        "f_dc": opt.feature_lr,
        "f_rest": opt.feature_lr / 20.0,
        "opacity": opt.opacity_lr,
        "scaling": opt.scaling_lr,
        "rotation": opt.rotation_lr,
    }
    for name, learning_rate in learning_rates.items():
        groups[name]["lr"] = learning_rate * STAGE2_LEARNING_RATE_SCALE


def _light_refinement_lr_schedule(stage, iterations, opt):
    stage_index = {"stage1": 1, "stage2": 2, "stage3": 3}.get(stage)
    if stage_index is None:
        return None
    if iterations <= 0:
        raise ValueError(f"{stage} light-refinement iterations must be positive")
    return get_expon_lr_func(
        lr_init=getattr(opt, f"light_refine_lr_init_{stage_index}"),
        lr_final=getattr(opt, f"light_refine_lr_final_{stage_index}"),
        lr_delay_mult=1.0,
        max_steps=iterations,
    )


def sync_densification_parameters(gaussians, params):
    old_count = gaussians.get_xyz.shape[0]
    for key, (attribute, _) in STRATEGY_PARAMETERS.items():
        setattr(gaussians, attribute, params[key])
    if gaussians.get_xyz.shape[0] != old_count:
        count = gaussians.get_xyz.shape[0]
        device = gaussians.get_xyz.device
        gaussians.max_radii2D = torch.zeros(count, device=device)
        gaussians.xyz_gradient_accum = torch.zeros((count, 1), device=device)
        gaussians.denom = torch.zeros((count, 1), device=device)


def reset_stage3_opacity(gaussians):
    params, optimizers = gaussian_optimizer_views(gaussians)
    reset_opa(params, optimizers, {}, value=0.1)
    sync_densification_parameters(gaussians, params)


def prune_stage3_gaussians(gaussians):
    mask = (gaussians.get_opacity < 0.05).flatten()
    if not mask.any():
        return
    if mask.all():
        raise RuntimeError("Stage 3 pruning would remove all Gaussians")
    params, optimizers = gaussian_optimizer_views(gaussians)
    remove(params, optimizers, {}, mask)
    sync_densification_parameters(gaussians, params)


def validate_wavelet_detail_options(opt):
    for name in ("lambda_wavelet_detail", "wavelet_noise_multiplier", "wavelet_noise_floor"):
        value = getattr(opt, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")


def train_stage(scene, gaussians, cameras, dataset, opt, pipe, background, iterations,
                stage, level, depth_optimizer, tb_writer, test_every, step_offset, debug_from,
                first_iter=0, saving_iterations=(), block_index=None,
                light_refinement=None, light_optimizer=None, light_camera_indices=None,
                light_camera_names=None, depth_cameras=None):
    if stage == "stage2" and block_index is None:
        raise ValueError("A block index is required for stage2")
    num_render_views = getattr(opt, "num_render_views", 1) if stage == "stage2" else 1
    if num_render_views <= 0:
        raise ValueError("num_render_views must be positive")
    if stage in ("stage2", "stage3"):
        validate_wavelet_detail_options(opt)

    if stage == "stage2":
        _set_stage2_learning_rates(gaussians, opt)
    use_light_refinement = (
        stage in ("stage1", "stage2", "stage3") and getattr(opt, "use_light_refinement", False)
    )
    if use_light_refinement and (
        light_refinement is None or light_optimizer is None
        or light_camera_indices is None or light_camera_names is None
    ):
        raise ValueError("Light refinement requires its model, optimizer and camera metadata")
    light_lr_schedule = (
        _light_refinement_lr_schedule(stage, iterations, opt) if use_light_refinement else None
    )
    strategy = state = params = optimizers = None
    if stage == "stage2" and opt.densify:
        if opt.densification_interval <= 0 or opt.opacity_reset_interval <= 0:
            raise ValueError("Densification and opacity reset intervals must be positive")
        strategy, state, params, optimizers = setup_densification(gaussians, opt, scene.cameras_extent)
    sampler = ViewpointSampler(cameras)
    progress = tqdm(total=iterations, initial=first_iter, desc=stage)

    if stage == "stage3" and iterations // 2 == 0:
        prune_stage3_gaussians(gaussians)

    for iteration in range(first_iter + 1, iterations + 1):
        step = step_offset + iteration
        gaussians.update_learning_rate(iteration)
        use_gt_depth_loss = depth_optimizer is not None and iteration > opt.depth_normal_from_iter

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        unload_images = not getattr(dataset, "load_all_images", True)
        center_camera, render_cameras = sampler.next_window(
            num_render_views, unload_unused=unload_images,
        )
        if step - 1 == debug_from:
            pipe.debug = True
        # bg = torch.rand((3), device="cuda") if opt.random_background else background
        bg = torch.randint(0, 2, (1,), device="cuda").float().expand(3) if opt.random_background else background
        
        refining = strategy is not None and iteration < opt.densify_until_iter and opt.densify
        if use_light_refinement:
            current_light_lr = light_lr_schedule(iteration)
            for group in light_optimizer.param_groups:
                group["lr"] = float(current_light_lr)
            light_optimizer.zero_grad(set_to_none=True)
        view_count = len(render_cameras)
        total_loss = None
        metrics = {}
        refinement_infos = []
        center_render_pkg = center_gt_depth = None
        for camera in render_cameras:
            render_pkg = render(camera, gaussians, pipe, bg, render_instance=False,
                                render_normals=(use_gt_depth_loss and opt.lambda_gt_depth_normal > 0),
                                absgrad=refining and opt.abs_grad)
            image = render_pkg["render"]
            refined_image = None
            if use_light_refinement:
                camera_index = light_camera_indices.get(camera.image_name)
                if camera_index is None:
                    raise ValueError(f"No light embedding index for camera {camera.image_name}")
                refined_image = light_refinement(image, camera_index)
            image_mask = load_image_mask(camera, dataset).to(image.device) if opt.image_mask else None
            gt_image = camera.original_image.to(image.device)
            view_loss, view_metrics, gt_image = appearance_losses(
                image, gt_image, image_mask, camera, opt,
                refined_image=refined_image,
            )
            render_pkg["gt_image"] = gt_image

            alpha = render_pkg["alpha"]
            alpha_loss = (1.0 - alpha).abs().mean()
            view_loss = view_loss + opt.lambda_alpha * alpha_loss
            view_metrics["alpha_loss"] = alpha_loss

            # if stage in ("stage2", "stage3") and opt.lambda_wavelet_detail > 0:
            #     margin = opt.margin
            #     detail_image = image[:, margin:-margin, margin:-margin] if margin > 0 else image
            #     detail_gt = gt_image[:, margin:-margin, margin:-margin] if margin > 0 else gt_image
            #     detail_mask = (image_mask[margin:-margin, margin:-margin]
            #                    if image_mask is not None and margin > 0 else image_mask)
            #     detail_loss = masked_wavelet_detail_loss(
            #         detail_image, detail_gt, detail_mask,
            #         noise_multiplier=opt.wavelet_noise_multiplier, noise_floor=opt.wavelet_noise_floor,
            #     )
            #     detail_weight = opt.lambda_wavelet_detail * iteration / iterations
            #     view_loss = view_loss + detail_weight * detail_loss
            #     view_metrics["wavelet_detail_loss"] = detail_loss
            #     view_metrics["wavelet_detail_weight"] = detail_weight

            rendered_normal = render_pkg.get("normals")
            if rendered_normal is not None and iteration >= opt.depth_normal_from_iter:
                if not render_pkg["visibility_filter"].any():
                    raise RuntimeError(f"No Gaussians are visible for camera {camera.image_name}")
                normal_total, normal_metrics = depth_normal_losses(render_pkg, camera, opt)
                scaling_total, scaling_metrics = scaling_losses(render_pkg, gaussians, opt)
                view_loss = view_loss + normal_total + scaling_total
                view_metrics.update(normal_metrics)
                view_metrics.update(scaling_metrics)

            gt_depth = None
            if use_gt_depth_loss:
                gt_depth = load_gt_depth(camera, dataset).to(image.device)
                depth_total, depth_metrics = gt_depth_losses(
                    camera, gt_depth, image_mask, render_pkg, opt,
                    loss_weight_scale=0.2 if stage == "stage1" else 1.0,
                )
                view_loss = view_loss + depth_total
                view_metrics.update(depth_metrics)

            if refining:
                strategy.step_pre_backward(params, optimizers, state, iteration, render_pkg["info"])
                refinement_infos.append(render_pkg["info"])
            (view_loss / view_count).backward()
            total_loss = view_loss.detach() if total_loss is None else total_loss + view_loss.detach()
            for name, value in view_metrics.items():
                value = value.detach() if torch.is_tensor(value) else value
                metrics[name] = metrics.get(name, 0) + value / view_count
            if camera is center_camera:
                center_render_pkg, center_gt_depth = render_pkg, gt_depth
        loss = total_loss / view_count

        with torch.no_grad():
            if iteration % 10 == 0 or iteration == iterations:
                progress.set_postfix({"Loss": f"{loss.item():.7f}"})
            progress.update(1)
            if iteration % 100 == 0:
                metrics["loss"] = loss
                training_report(tb_writer, step, metrics)
            # if iteration % test_every == 0 and stage == "stage3":
            #     psnr_report(tb_writer, step, "train", cameras, scene, pipe, background)

            gaussians.optimizer.step()
            if use_light_refinement:
                light_optimizer.step()
            if use_gt_depth_loss:
                depth_optimizer.step()
                for camera in render_cameras:
                    camera.gt_depth_scale.clamp_(min=1e-6)
                depth_optimizer.zero_grad(set_to_none=True)

            gaussians.optimizer.zero_grad(set_to_none=True)
            if use_light_refinement:
                light_optimizer.zero_grad(set_to_none=True)
            if refining:
                # Restore per-view screen-space gradients for gsplat's densification statistics.
                for info in refinement_infos:
                    means2d = info[strategy.key_for_gradient]
                    gradient = means2d.absgrad if strategy.absgrad else means2d.grad
                    gradient.mul_(view_count)
                for info in refinement_infos[:-1]:
                    strategy._update_state(params, state, info, packed=False)
                strategy.step_post_backward(
                    params, optimizers, state, iteration, refinement_infos[-1], packed=False,
                )
                sync_densification_parameters(gaussians, params)
                if gaussians.get_xyz.shape[0] == 0:
                    raise RuntimeError(f"All Gaussians were pruned during {stage} at iteration {iteration}")
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    tb_writer.add_scalar("appearance/gaussian_count", gaussians.get_xyz.shape[0], step)
            if stage == "stage3" and iteration == iterations // 2:
                prune_stage3_gaussians(gaussians)
                tb_writer.add_scalar("appearance/gaussian_count", gaussians.get_xyz.shape[0], step)

            if stage == "stage1" and iteration in saving_iterations:
                path = os.path.join(scene.model_path, f"ckpt{iteration}")
                os.makedirs(path, exist_ok=True)
                torch.save((gaussians.capture_feature(), iteration), os.path.join(path, "gaussians.pth"))
                if use_light_refinement:
                    save_light_refinement_checkpoint(
                        path, light_refinement, light_optimizer, light_camera_names,
                    )
                if depth_optimizer is not None:
                    save_depth_calibration(path, depth_cameras, depth_optimizer)
                scene.save(iteration)

            if iteration % 100 == 0 and opt.verbose:
                camera, render_pkg, gt_depth = center_camera, center_render_pkg, center_gt_depth
                if "depth_normals" not in render_pkg:
                    render_pkg["depth_normals"], _ = depth_to_normal(camera, render_pkg["depth"], world_frame=True)
                if use_gt_depth_loss:
                    render_pkg["gt_depth"] = gt_depth
                    render_pkg["gt_depth_normals"], _ = depth_to_normal(
                        camera, gt_depth, world_frame=True
                    )
                if stage == "stage2":
                    visualizer_rgb(render_pkg, step, scene.model_path, subfolder=f"block_{block_index + 1}")
                else:
                    visualizer_rgb(render_pkg, step, scene.model_path)

        if unload_images:
            for camera in render_cameras:
                camera.unload_image()

    progress.close()


def training(dataset, opt, pipe, saving_iterations,
             level='l', checkpoint=None, debug_from=None, tb_writer=None, test_every=1000):
    validate_wavelet_detail_options(opt)
    if not math.isfinite(opt.merge_voxel_size) or opt.merge_voxel_size <= 0:
        raise ValueError("merge_voxel_size must be finite and positive")
    if getattr(opt, "num_render_views", 1) <= 0:
        raise ValueError("num_render_views must be positive")
    if (opt.iterations <= 0 or opt.num_blocks <= 0 or opt.block_iterations < 0
            or opt.finetune_iterations <= 0 or opt.visibility_batch_size <= 0):
        raise ValueError("Training iterations, num_blocks and visibility_batch_size must be positive; block_iterations may be 0")
    
    block_iterations = opt.block_iterations or opt.iterations
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    resolutions = [getattr(opt, f"stage{index}_resolution", 0) for index in (1, 2, 3)]
    if any(value < -1 for value in resolutions):
        raise ValueError("Stage resolutions must be 0 (inherit), -1 (automatic), or positive")
    if any(resolutions):
        resolutions = [value if value != 0 else dataset.resolution for value in resolutions]
        scene = Scene(dataset, gaussians, camera_resolutions=resolutions)
        stage1_cameras, stage2_cameras, stage3_cameras = [
            scene.getTrainCameras(resolution) for resolution in resolutions
        ]
        if opt.gt_depth:
            share_depth_calibration([stage1_cameras, stage2_cameras, stage3_cameras])
        elif any(
            sorted(camera.image_name for camera in views)
            != sorted(camera.image_name for camera in stage1_cameras)
            for views in (stage2_cameras, stage3_cameras)
        ):
            raise ValueError("Training cameras differ across stage resolutions")
    else:
        scene = Scene(dataset, gaussians)
        stage1_cameras = stage2_cameras = stage3_cameras = scene.getTrainCameras()
    cameras = stage1_cameras
    blocks = partition_viewpoints(stage2_cameras, opt.num_blocks, opt.block_overlap)

    gaussians.training_setup(opt)

    stage1_path = os.path.join(scene.model_path, f"ckpt{opt.iterations}")
    stage1_file = os.path.join(stage1_path, "gaussians.pth")
    block_dir = os.path.join(scene.model_path, "stage2_blocks")
    existing_blocks = (sorted(name for name in os.listdir(block_dir)
                              if re.fullmatch(r"block_\d+\.pth", name))
                       if os.path.isdir(block_dir) else [])
    if os.path.isdir(block_dir):
        if not os.path.isfile(stage1_file):
            raise FileNotFoundError(f"Stage 2 resume requires the stage 1 checkpoint: {stage1_file}")
        if checkpoint is not None:
            requested_file = os.path.join(checkpoint, "gaussians.pth")
            if not os.path.isfile(requested_file) or file_sha256(requested_file) != file_sha256(stage1_file):
                raise ValueError("Stage 2 blocks require the original stage 1 checkpoint")
        checkpoint = stage1_path
        expected_names = {f"block_{index + 1:04d}.pth" for index in range(len(blocks))}
        if not set(existing_blocks).issubset(expected_names):
            raise ValueError("Stage 2 block checkpoints do not match the requested number of blocks")
        if opt.gt_depth and opt.block_overlap:
            present = [f"block_{index + 1:04d}.pth" in existing_blocks for index in range(len(blocks))]
            if any(present[index] and not present[index - 1] for index in range(1, len(present))):
                raise ValueError("Overlapping GT-depth blocks must form a completed prefix to resume")

    first_iter = 0
    if checkpoint is not None:
        checkpoint_file = os.path.join(checkpoint, "gaussians.pth")
        if not os.path.isfile(checkpoint_file):
            print(f"Stage 1 checkpoint not found: {checkpoint_file}, starting from scratch.")
        else:
            model_params, first_iter = torch.load(checkpoint_file, weights_only=False)
            if first_iter < 0 or first_iter > opt.iterations or any(x is not None for x in model_params[7:11]):
                raise ValueError("Checkpoint must contain a stage 1 model without instance features")
            gaussians.restore_feature(model_params, opt)
            del model_params

    # Setup for depth calibration if GT depth is used
    depth_optimizer = None
    depth_cameras = None
    if opt.gt_depth:
        if (not math.isfinite(opt.gt_depth_lr) or opt.gt_depth_lr <= 0
                or not math.isfinite(opt.lambda_gt_depth) or opt.lambda_gt_depth < 0
                or not math.isfinite(opt.lambda_gt_depth_normal) or opt.lambda_gt_depth_normal < 0
                or (opt.lambda_gt_depth == 0 and opt.lambda_gt_depth_normal == 0)):
            raise ValueError("GT depth learning rate must be positive and loss weights must be non-negative with at least one positive")
        depth_cameras, depth_optimizer = depth_calibration_setup(
            cameras, dataset, opt, checkpoint,
        )
        
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    use_light_refinement = getattr(opt, "use_light_refinement", False)
    light_refinement = None
    light_optimizer = None
    light_camera_indices = None
    camera_names = None
    if use_light_refinement:
        camera_names = sorted(camera.image_name for camera in cameras)
        if len(set(camera_names)) != len(camera_names):
            raise ValueError("Light embeddings require unique training camera image names")
        light_camera_indices = {name: index for index, name in enumerate(camera_names)}
        light_refinement = LightRefinement(len(cameras)).to(background.device)
        light_optimizer = torch.optim.Adam(
            light_refinement.parameters(), lr=opt.light_refine_lr_init_1,
        )
        if checkpoint is not None and first_iter > 0:
            light_checkpoint = os.path.join(checkpoint, "light_refinement.pth")
            if not os.path.isfile(light_checkpoint):
                raise FileNotFoundError(
                    f"Resuming light refinement requires its stage 1 checkpoint: {light_checkpoint}"
                )
            load_light_refinement_checkpoint(
                checkpoint, light_refinement, light_optimizer, camera_names,
            )

    # Stage 1 training
    train_stage(scene, gaussians, cameras, dataset, opt, pipe, background, opt.iterations,
                "stage1", level, depth_optimizer, tb_writer, test_every, 0, debug_from, first_iter,
                saving_iterations=set(saving_iterations) | {opt.iterations // 2, opt.iterations},
                light_refinement=light_refinement, light_optimizer=light_optimizer,
                light_camera_indices=light_camera_indices, light_camera_names=camera_names,
                depth_cameras=depth_cameras)
    
    if first_iter == opt.iterations and (checkpoint is None or
                                         os.path.abspath(checkpoint) != os.path.abspath(stage1_path)):
        os.makedirs(stage1_path, exist_ok=True)
        torch.save((gaussians.capture_feature(), opt.iterations), os.path.join(stage1_path, "gaussians.pth"))
        if use_light_refinement:
            save_light_refinement_checkpoint(
                stage1_path, light_refinement, light_optimizer, camera_names,
            )
        if depth_optimizer is not None:
            save_depth_calibration(stage1_path, depth_cameras, depth_optimizer)
        scene.save(opt.iterations)

    # Stage 2 training
    signature = block_run_signature(stage1_file, blocks, dataset, opt, pipe)
    block_paths = [os.path.join(block_dir, f"block_{index + 1:04d}.pth")
                   for index in range(len(blocks))]
    completed_blocks = 0
    if use_light_refinement:
        missing_block_seen = False
        for path in block_paths:
            if os.path.isfile(path):
                if missing_block_seen:
                    raise ValueError("Light-refinement block checkpoints must form a completed prefix")
                completed_blocks += 1
            else:
                missing_block_seen = True

    for path, block_cameras in zip(block_paths, blocks):
        if os.path.isfile(path):
            load_block(path, signature, block_cameras, opt.gt_depth, restore_depth=False)
    if use_light_refinement and completed_blocks:
        latest_block = load_block(
            block_paths[completed_blocks - 1], signature, blocks[completed_blocks - 1],
            opt.gt_depth, restore_depth=False,
        )
        if "light_refinement" not in latest_block or "light_optimizer" not in latest_block:
            raise ValueError("Completed block checkpoint is missing light-refinement state")
        light_state = latest_block["light_refinement"]
        if (light_state.get("architecture") != "residual_cnn_v1"
                or light_state.get("embedding_dim") != LightRefinement.embedding_dim
                or light_state.get("camera_names") != camera_names):
            raise ValueError("Completed block has incompatible light-refinement state")
        light_refinement.load_state_dict(light_state["state_dict"])
        light_optimizer.load_state_dict(latest_block["light_optimizer"])
    os.makedirs(block_dir, exist_ok=True)
    move_gaussians(gaussians, "cpu")
    torch.cuda.empty_cache()
    step = opt.iterations
    for index, block_cameras in enumerate(blocks):
        block_path = block_paths[index]
        if os.path.isfile(block_path):
            saved_block = load_block(block_path, signature, block_cameras, opt.gt_depth)
            if not os.path.isfile(os.path.splitext(block_path)[0] + ".ply"):
                ply_block = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
                for name in GAUSSIAN_ATTRIBUTES:
                    setattr(ply_block, name, saved_block["gaussians"][name])
                save_block_ply(block_path, ply_block)
            print(f"Skipping completed stage 2 block {index + 1}/{len(blocks)}: {block_path}")
            step += block_iterations
            continue
        
        visible = block_visibility(block_cameras, gaussians, pipe, background)
        block = extract_block_gaussians(gaussians, visible, opt, background.device)
        if opt.gt_depth:
            _, depth_optimizer = depth_calibration_setup(
                block_cameras, dataset, opt, None, lr_scale=0.1,
            )
        print(f"Stage 2 block {index + 1}/{len(blocks)}: {len(block_cameras)} images, {block.get_xyz.shape[0]} Gaussians")

        scene.gaussians = block
        train_stage(scene, block, block_cameras, dataset, opt, pipe, background, block_iterations,
                    "stage2", level, depth_optimizer, tb_writer, test_every, step, debug_from,
                    block_index=index, light_refinement=light_refinement,
                    light_optimizer=light_optimizer, light_camera_indices=light_camera_indices,
                    light_camera_names=camera_names)
        
        save_block(
            block_path, block, signature, block_cameras, opt.gt_depth,
            light_refinement=light_refinement, light_optimizer=light_optimizer,
            light_camera_names=camera_names,
        )

        scene.gaussians = gaussians
        step += block_iterations
        del block, visible
        depth_optimizer = None
        torch.cuda.empty_cache()

    # Stage 3 training
    scene.gaussians = None
    del gaussians
    gaussians = merge_block_gaussians(block_paths, signature, blocks, dataset, opt)
    scene.gaussians = gaussians
    move_gaussians(gaussians, background.device)
    gaussians.max_radii2D = torch.zeros(gaussians.get_xyz.shape[0], device=background.device)
    gaussians.training_setup(opt)
    reset_stage3_opacity(gaussians)
    if opt.gt_depth:
        depth_cameras, depth_optimizer = depth_calibration_setup(
            stage3_cameras, dataset, opt, None, lr_scale=0.1,
        )

    train_stage(scene, gaussians, stage3_cameras, dataset, opt, pipe, background, opt.finetune_iterations,
                "stage3", level, depth_optimizer, tb_writer, test_every, step, debug_from,
                light_refinement=light_refinement, light_optimizer=light_optimizer,
                light_camera_indices=light_camera_indices, light_camera_names=camera_names)

    # Save final stage model and features
    final_path = os.path.join(scene.model_path, level, f"ckpt{opt.finetune_iterations}")
    os.makedirs(final_path, exist_ok=True)
    scene.save(step + opt.finetune_iterations)
    torch.save((gaussians.capture_feature(), opt.finetune_iterations), os.path.join(final_path, "gaussians.pth"))
    if light_refinement is not None:
        torch.save(
            _light_refinement_checkpoint_state(light_refinement, camera_names),
            os.path.join(final_path, "light_refinement.pth"),
        )

    if depth_optimizer is not None:
        save_depth_calibration(final_path, depth_cameras, depth_optimizer)

    print("Three-stage Gaussian training completed.")

        
def prepare_output_and_logger(dataset_args):
    if not dataset_args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        dataset_args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(dataset_args.model_path))
    os.makedirs(dataset_args.model_path, exist_ok = True)
    with open(os.path.join(dataset_args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(dataset_args))))

    log_root = os.path.join(dataset_args.model_path, "tensorboard")
    os.makedirs(log_root, exist_ok=True)
    run_time = datetime.now().astimezone()
    log_dir = tempfile.mkdtemp(prefix=run_time.strftime("%Y-%m-%d-%H%M") + "-", dir=log_root)
    print(f"TensorBoard run: {log_dir}")
    return log_dir, run_time


def log_run_parameters(writer, run_time, args, dataset_args, opt_args, pipe_args):
    parameters = {
        "command_line": vars(args),
        "model": vars(dataset_args),
        "optimization": vars(opt_args),
        "pipeline": vars(pipe_args),
    }
    writer.add_text("run/start_time", run_time.isoformat(timespec="minutes"), 0)
    writer.add_text("run/parameters", "```json\n" + json.dumps(parameters, indent=2, sort_keys=True) + "\n```", 0)
    writer.flush()

def training_report(tb_writer, iteration, train_metrics):
    for name, value in train_metrics.items():
        tb_writer.add_scalar(f"appearance/train/{name}", float(value), iteration)


@torch.no_grad()
def psnr_report(tb_writer, iteration, split, cameras, scene, pipe, background):
    total = 0.0
    count = 0
    skipped = 0
    for viewpoint in cameras:
        was_loaded = viewpoint.original_image is not None
        try:
            if not load_camera_image(viewpoint):
                skipped += 1
                # print(f"\n[ITER {iteration}] Missing {split} camera image; skipping: {viewpoint.image_path}")
                continue
            image = render(viewpoint, scene.gaussians, pipe, background, render_instance=False)["render"]
            gt_image = viewpoint.original_image.to(image.device)
            total += float(psnr(image.clamp(0, 1), gt_image.clamp(0, 1)).mean())
            count += 1
        finally:
            if not was_loaded:
                viewpoint.unload_image()
    if not count:
        print(f"\n[ITER {iteration}] No available {split} cameras; skipping {split} PSNR.")
        return
    if skipped:
        print(f"\n[ITER {iteration}] Evaluated {count} {split} cameras; skipped {skipped} missing images.")
    tb_writer.add_scalar(f"appearance/{split}/psnr", total / count, iteration)


def semantic_report(tb_writer, iteration, loss, vl_loss, ent_loss):
    tb_writer.add_scalar("semantic/loss", loss.item(), iteration)
    tb_writer.add_scalar("semantic/vl_loss", vl_loss.item(), iteration)
    tb_writer.add_scalar("semantic/ent_loss", ent_loss.item(), iteration)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_every", type=int, default=1000,
                        help="Evaluate and log train/test PSNR every N iterations")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[15_000, 30_000])
    parser.add_argument("--ckpt_path", type=str, default = None,
                        help="Directory containing a stage 1 gaussians.pth checkpoint to resume")
    parser.add_argument("--encoder", type=str, default = 'clip')
    parser.add_argument("--level", type=str, default = 'l')
    parser.add_argument('--margin', type=int, default=0)
    parser.add_argument('--load_all_images', action='store_true', default=False)
    parser.add_argument('--downsample_factor', type=int, default=None)

    args = parser.parse_args(sys.argv[1:])
    if args.test_every <= 0:
        parser.error("--test_every must be positive")
    args.save_iterations.append(args.iterations)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    dataset_args = lp.extract(args)
    opt_args = op.extract(args)
    pipe_args = pp.extract(args)

    dataset_args.im_path = os.path.join(dataset_args.im_path, args.level, args.encoder)
    dataset_args.lf_path = os.path.join(dataset_args.lf_path, args.level, args.encoder)

    opt_args.vl_feature_dim = 512
    opt_args.margin = args.margin
    dataset_args.load_all_images = args.load_all_images
    dataset_args.downsample_factor = args.downsample_factor

    log_dir, run_time = prepare_output_and_logger(dataset_args)
    with SummaryWriter(log_dir=log_dir) as tb_writer:
        log_run_parameters(tb_writer, run_time, args, dataset_args, opt_args, pipe_args)
        training(dataset_args, opt_args, pipe_args, set(args.save_iterations) | set(args.checkpoint_iterations),
                level=args.level, checkpoint=args.ckpt_path, debug_from=args.debug_from,
                tb_writer=tb_writer, test_every=args.test_every)