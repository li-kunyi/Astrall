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
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import torchvision
from PIL import Image
from utils.loss_utils import l1_loss, l2_loss, ssim, get_cluster_centroids, cosine_similarity, similarity_loss, uniformity_loss, contrastive_clustering_loss_fast
from utils.loss_utils import entropy_loss, consistency_loss
from utils.loss_utils import fft_high_frequency_loss, wavelet_high_frequency_loss
from utils.geometry_utils import depth_to_normal, depths_to_points
from gaussian_renderer import render
import sys
from scene import Scene, GaussianModel
from utils.sky_utils import load_sky_bounds, save_sky_bounds
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from utils.viewpoint_sampler import ViewpointSampler, load_camera_image
from argparse import ArgumentParser, Namespace
from arguments.args_block import ModelParams, PipelineParams, OptimizationParams
from model.model import Attention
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
        if mask is not None:
            raise ValueError("No valid pixels remain for GT depth normal supervision")
        return 0.0

    cosine_loss = (
        1.0 - (rendered_normal * depth_normal).sum(dim=-1)
    )[valid_mask].mean()

    vector_l1_loss = l1_loss(
        rendered_normal[valid_mask],
        depth_normal[valid_mask],
    )
    return 0.8 * cosine_loss + 0.2 * vector_l1_loss


def gt_depth_losses(viewpoint_cam, gt_depth, image_mask, render_pkg, opt):
    rendered_depth = render_pkg["depth"]
    if rendered_depth.shape != gt_depth.shape or gt_depth.ndim != 3 or gt_depth.shape[0] != 1:
        raise ValueError(f"Depth shapes differ for {viewpoint_cam.image_name}: "
                         f"{tuple(gt_depth.shape)} vs {tuple(rendered_depth.shape)}")
    valid = torch.isfinite(gt_depth[0]) & (gt_depth[0] > 0)
    valid = valid & torch.isfinite(rendered_depth[0]) & (rendered_depth[0] > 0)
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
        raise ValueError(f"No valid depth supervision pixels for {viewpoint_cam.image_name}")

    depth_loss = l1_loss(rendered_depth[0][loss_mask], corrected[0][loss_mask])
    total = opt.lambda_gt_depth * depth_loss
    metrics = {"gt_depth_loss": depth_loss}
    if opt.lambda_gt_depth_normal > 0:
        rendered_normal = render_pkg.get("normals")
        if rendered_normal is None:
            raise RuntimeError("GT depth normal supervision requires rendered normals from gsplat")
        depth_normal, _ = depth_to_normal(viewpoint_cam, corrected, world_frame=True)
        normal_mask = torch.zeros_like(valid)
        normal_mask[1:-1, 1:-1] = (
            valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
            & valid[1:-1, :-2] & valid[1:-1, 2:]
        )
        gt_normal_loss = normal_consistency_loss(
            rendered_normal, depth_normal, margin=opt.margin, mask=normal_mask
        )
        total = total + opt.lambda_gt_depth_normal * gt_normal_loss
        metrics["gt_depth_normal_loss"] = gt_normal_loss
    return total, metrics


def depth_calibration_setup(cameras, dataset, opt, checkpoint):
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
    optimizer = torch.optim.Adam(parameters, lr=opt.gt_depth_lr)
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


def appearance_losses(image, gt_image, image_mask, render_pkg, viewpoint_cam, gaussians, opt, iteration,
                      image_only=False):
    if opt.margin > 0:
        image_crop = image[:, opt.margin:-opt.margin, opt.margin:-opt.margin]
        gt_image_crop = gt_image[:, opt.margin:-opt.margin, opt.margin:-opt.margin]
        image_mask_crop = image_mask[opt.margin:-opt.margin, opt.margin:-opt.margin] if image_mask is not None else None
    else:
        image_crop, gt_image_crop, image_mask_crop = image, gt_image, image_mask
    if image_mask_crop is not None:
        if not image_mask_crop.any():
            raise ValueError(f"Mask has no valid pixels after applying the image margin: {viewpoint_cam.image_name}")
        Ll1 = l1_loss(image_crop[:, image_mask_crop], gt_image_crop[:, image_mask_crop])
    else:
        Ll1 = l1_loss(image_crop, gt_image_crop)
    ssim_value = ssim(image_crop, gt_image_crop, mask=image_mask_crop)
    loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
    metrics = {"l1_loss": Ll1}

    rendered_normal = render_pkg.get("normals")
    if not image_only and rendered_normal is None and (opt.lambda_normal > 0 or opt.lambda_scaling > 0):
        raise RuntimeError("Normal and scaling supervision requires gsplat normal rendering support")
    if not image_only and rendered_normal is not None and iteration >= opt.depth_normal_from_iter:
        if not render_pkg["visibility_filter"].any():
            raise RuntimeError(f"No Gaussians are visible for camera {viewpoint_cam.image_name}")
        depth_normal, _ = depth_to_normal(viewpoint_cam, render_pkg["depth"], world_frame=True)
        normal_loss = normal_consistency_loss(rendered_normal, depth_normal, margin=opt.margin)
        loss = loss + opt.lambda_normal * normal_loss
        render_pkg["rendered_normal"] = rendered_normal
        render_pkg["depth_normals"] = depth_normal
        scaling = gaussians.get_scaling[render_pkg["visibility_filter"]]
        scaling_loss = torch.abs(scaling - scaling.mean(dim=1).view(-1, 1)).mean()
        loss = loss + opt.lambda_scaling * scaling_loss
        metrics["normal_loss"] = normal_loss
        metrics["scaling_loss"] = scaling_loss
    return loss, metrics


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
def block_visibility(cameras, gaussians, pipe, background, batch_size):
    if batch_size <= 0:
        raise ValueError("visibility_batch_size must be positive")
    if gaussians.get_xyz.device.type != "cpu":
        raise ValueError("The global Gaussian model must be on CPU during block visibility selection")
    visible = torch.zeros(gaussians.get_xyz.shape[0], dtype=torch.bool)
    for start in range(0, visible.numel(), batch_size):
        end = min(start + batch_size, visible.numel())
        batch = GaussianModel(gaussians.max_sh_degree, gaussians.optimizer_type)
        batch.active_sh_degree = gaussians.active_sh_degree
        for name in GAUSSIAN_ATTRIBUTES:
            setattr(batch, name, getattr(gaussians, name)[start:end].to(background.device))
        batch_visible = torch.zeros(end - start, dtype=torch.bool, device=background.device)
        for camera in cameras:
            batch_visible |= render(camera, batch, pipe, background, render_instance=False,
                                    render_normals=False)["visibility_filter"]
        visible[start:end] = batch_visible.cpu()
        del batch, batch_visible
    if not visible.any():
        raise ValueError("No Gaussians are visible from the cameras in this block")
    return visible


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
    config = {
        "stage1_sha256": file_sha256(stage1_file),
        "blocks": [[camera.image_name for camera in block] for block in blocks],
        "dataset": vars(dataset),
        "optimization": {
            key: value for key, value in vars(opt).items()
            if key not in ("abs_grad", "use_light_refinement", "num_render_views", "merge_voxel_size",
                           "lambda_wavelet_detail", "wavelet_noise_multiplier", "wavelet_noise_floor",
                           "block_strategy", "finetune_densify_from_iter", "finetune_densify_until_iter")
            and not key.startswith("light_refine_lr_")
        },
        "pipeline": {key: value for key, value in vars(pipe).items() if key != "debug"},
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save_block(path, block, signature, cameras, gt_depth):
    state = {
        "signature": signature,
        "active_sh_degree": block.active_sh_degree,
        "spatial_lr_scale": block.spatial_lr_scale,
        "gaussians": {name: getattr(block, name).detach().cpu() for name in GAUSSIAN_ATTRIBUTES},
        "depth_calibration": ([(camera.gt_depth_scale.detach().cpu().clone(),
                                camera.gt_depth_shift.detach().cpu().clone())
                               for camera in cameras] if gt_depth else None),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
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
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise ValueError(f"Stage 2 block checkpoint does not match the current run: {path}")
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
    merged = {name: [] for name in GAUSSIAN_ATTRIBUTES}
    active_sh_degree = None
    spatial_lr_scale = None
    for path, cameras in zip(paths, blocks):
        state = load_block(path, signature, cameras, opt.gt_depth)
        if active_sh_degree is not None and (state["active_sh_degree"] != active_sh_degree
                                             or state["spatial_lr_scale"] != spatial_lr_scale):
            raise ValueError(f"Inconsistent Gaussian metadata in block checkpoint: {path}")
        active_sh_degree = state["active_sh_degree"]
        spatial_lr_scale = state["spatial_lr_scale"]
        for name in GAUSSIAN_ATTRIBUTES:
            merged[name].append(state["gaussians"][name])
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    gaussians.active_sh_degree = active_sh_degree
    gaussians.spatial_lr_scale = spatial_lr_scale
    for name, tensors in merged.items():
        setattr(gaussians, name, torch.nn.Parameter(torch.cat(tensors, dim=0)))
    return gaussians


def train_stage(scene, gaussians, cameras, dataset, opt, pipe, background, iterations,
                stage, level, depth_optimizer, tb_writer, test_every, step_offset, debug_from,
                first_iter=0, saving_iterations=(), block_index=None):
    if stage == "stage2" and block_index is None:
        raise ValueError("A block index is required for stage2")
    sampler = ViewpointSampler(cameras)
    progress = tqdm(total=iterations, initial=first_iter, desc=stage)

    for iteration in range(first_iter + 1, iterations + 1):
        step = step_offset + iteration
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        camera = sampler.next()
        if step - 1 == debug_from:
            pipe.debug = True
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(camera, gaussians, pipe, bg, render_instance=False,
                            render_normals=stage != "stage1")
        image = render_pkg["render"]
        image_mask = load_image_mask(camera, dataset).to(image.device) if opt.image_mask else None
        gt_image = camera.original_image.to(image.device)
        render_pkg["gt_image"] = gt_image

        loss, metrics = appearance_losses(
            image, gt_image, image_mask, render_pkg, camera, gaussians, opt, iteration,
            image_only=stage == "stage1",
        )

        if stage != "stage1" and depth_optimizer is not None:
            gt_depth = load_gt_depth(camera, dataset).to(image.device)
            depth_total, depth_metrics = gt_depth_losses(camera, gt_depth, image_mask, render_pkg, opt)
            loss = loss + depth_total
            metrics.update(depth_metrics)

        if stage == "stage3":
            ins_total, ins_metrics = instance_losses(
                camera, gaussians, pipe, bg, dataset, opt, level, image_mask, render_pkg,
            )
            loss = loss + ins_total
            metrics.update(ins_metrics)

        loss.backward()

        with torch.no_grad():
            if iteration % 10 == 0 or iteration == iterations:
                progress.set_postfix({"Loss": f"{loss.item():.7f}"})
            progress.update(1)
            if iteration % 100 == 0:
                metrics["loss"] = loss
                training_report(tb_writer, step, metrics)
            if iteration % test_every == 0 and stage == "stage3":
                psnr_report(tb_writer, step, "train", cameras, scene, pipe, background)

            gaussians.optimizer.step()
            if stage != "stage1" and depth_optimizer is not None:
                depth_optimizer.step()
                camera.gt_depth_scale.clamp_(min=1e-6)
                depth_optimizer.zero_grad(set_to_none=True)

            if stage == "stage3":
                gaussians.ins_optimizer.step()
                gaussians.ins_optimizer.zero_grad(set_to_none=True)

            if stage == "stage2" and iteration < opt.densify_until_iter and opt.densify:
                visibility = render_pkg["visibility_filter"]
                radii = render_pkg["radii"]
                gaussians.max_radii2D[visibility] = torch.max(gaussians.max_radii2D[visibility], radii[visibility])
                gaussians.add_densification_stats(
                    render_pkg["viewspace_points"], visibility, image.shape[2], image.shape[1]
                )

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.05, scene.cameras_extent, size_threshold, radii)
                    if gaussians.get_xyz.shape[0] == 0:
                        raise RuntimeError(f"All Gaussians were pruned during {stage} at iteration {iteration}")
                    tb_writer.add_scalar("appearance/gaussian_count", gaussians.get_xyz.shape[0], step)

                if iteration % opt.opacity_reset_interval == 0:
                    gaussians.reset_opacity()
            gaussians.optimizer.zero_grad(set_to_none=True)

            if stage == "stage1" and iteration in saving_iterations:
                path = os.path.join(scene.model_path, f"ckpt{iteration}")
                os.makedirs(path, exist_ok=True)
                save_sky_bounds(path, getattr(scene, "sky_bounds", None))
                torch.save((gaussians.capture_feature(), iteration), os.path.join(path, "gaussians.pth"))
                scene.save(iteration)

            if iteration % 100 == 0 and opt.verbose:
                if "depth_normals" not in render_pkg:
                    render_pkg["depth_normals"], _ = depth_to_normal(camera, render_pkg["depth"], world_frame=True)
                if stage == "stage2":
                    visualizer_rgb(render_pkg, step, scene.model_path, subfolder=f"block_{block_index + 1}")
                else:
                    visualizer_rgb(render_pkg, step, scene.model_path)

        if not getattr(dataset, "load_all_images", True):
            camera.unload_image()

    progress.close()


def training(dataset, opt, pipe, saving_iterations,
             level='l', checkpoint=None, debug_from=None, tb_writer=None, test_every=1000):
    for name in ("stage1_resolution", "stage2_resolution", "stage3_resolution"):
        if getattr(opt, name, 0) != 0:
            raise ValueError(f"--{name} is supported by train_abs.py, not train_block.py")
    if not getattr(opt, "denoise_gt_image", True):
        raise ValueError("--denoise_gt_image is supported by train_abs.py, not train_block.py")
    for name, default in (("lambda_wavelet_detail", 0.05), ("wavelet_noise_multiplier", 3.0),
                          ("wavelet_noise_floor", 0.01)):
        if getattr(opt, name, default) != default:
            raise ValueError(f"--{name} is supported by train_abs.py, not train_block.py")
    if getattr(opt, "merge_voxel_size", 0.1) != 0.1:
        raise ValueError("--merge_voxel_size is supported by train_abs.py, not train_block.py")
    if getattr(opt, "num_render_views", 1) != 1:
        raise ValueError("--num_render_views is supported by train_abs.py, not train_block.py")
    if getattr(opt, "use_light_refinement", False):
        raise ValueError("--use_light_refinement is supported by train_abs.py, not train_block.py")
    if (opt.iterations <= 0 or opt.num_blocks <= 0 or opt.block_iterations < 0
            or opt.finetune_iterations <= 0 or opt.visibility_batch_size <= 0):
        raise ValueError("Training iterations, num_blocks and visibility_batch_size must be positive; block_iterations may be 0")
    
    block_iterations = opt.block_iterations or opt.iterations
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    scene = Scene(dataset, gaussians)

    cameras = scene.getTrainCameras()
    blocks = partition_viewpoints(cameras, opt.num_blocks, opt.block_overlap)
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
            scene.sky_bounds = load_sky_bounds(
                checkpoint, getattr(dataset, "sky_mask", False), getattr(scene, "sky_bounds", None),
            )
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
        
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Stage 1 training
    train_stage(scene, gaussians, cameras, dataset, opt, pipe, background, opt.iterations,
                "stage1", level, depth_optimizer, tb_writer, test_every, 0, debug_from, first_iter,
                saving_iterations=set(saving_iterations) | {opt.iterations // 2, opt.iterations})
    
    if first_iter == opt.iterations and (checkpoint is None or
                                         os.path.abspath(checkpoint) != os.path.abspath(stage1_path)):
        os.makedirs(stage1_path, exist_ok=True)
        save_sky_bounds(stage1_path, getattr(scene, "sky_bounds", None))
        torch.save((gaussians.capture_feature(), opt.iterations), os.path.join(stage1_path, "gaussians.pth"))
        scene.save(opt.iterations)

    if os.path.isfile(stage1_file) and not os.path.isfile(os.path.join(stage1_path, "sky_bounds.json")):
        save_sky_bounds(stage1_path, getattr(scene, "sky_bounds", None))

    # Stage 2 training
    signature = block_run_signature(stage1_file, blocks, dataset, opt, pipe)
    block_paths = [os.path.join(block_dir, f"block_{index + 1:04d}.pth")
                   for index in range(len(blocks))]
    for path, block_cameras in zip(block_paths, blocks):
        if os.path.isfile(path):
            load_block(path, signature, block_cameras, opt.gt_depth, restore_depth=False)
    os.makedirs(block_dir, exist_ok=True)
    move_gaussians(gaussians, "cpu")
    torch.cuda.empty_cache()
    step = opt.iterations
    for index, block_cameras in enumerate(blocks):
        block_path = block_paths[index]
        if os.path.isfile(block_path):
            load_block(block_path, signature, block_cameras, opt.gt_depth)
            print(f"Skipping completed stage 2 block {index + 1}/{len(blocks)}: {block_path}")
            step += block_iterations
            continue
        visible = block_visibility(block_cameras, gaussians, pipe, background, opt.visibility_batch_size)
        block = extract_block_gaussians(gaussians, visible, opt, background.device)
        if opt.gt_depth:
            _, depth_optimizer = depth_calibration_setup(block_cameras, dataset, opt, None)
        print(f"Stage 2 block {index + 1}/{len(blocks)}: {len(block_cameras)} images, {block.get_xyz.shape[0]} Gaussians")

        scene.gaussians = block
        train_stage(scene, block, block_cameras, dataset, opt, pipe, background, block_iterations,
                    "stage2", level, depth_optimizer, tb_writer, test_every, step, debug_from,
                    block_index=index)
        
        save_block(block_path, block, signature, block_cameras, opt.gt_depth)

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
    if opt.gt_depth:
        depth_cameras, depth_optimizer = depth_calibration_setup(cameras, dataset, opt, None)
    if opt.use_mlp:
        gaussians.set_mlp(opt.ins_feature_dim, opt.pe_type)
    gaussians.training_setup_ins(opt)

    train_stage(scene, gaussians, cameras, dataset, opt, pipe, background, opt.finetune_iterations,
                "stage3", level, depth_optimizer, tb_writer, test_every, step, debug_from)

    # Save final stage model and features
    bounds = getattr(scene, "sky_bounds", None)
    final_path = os.path.join(scene.model_path, level, f"ckpt{opt.finetune_iterations}")
    os.makedirs(final_path, exist_ok=True)
    save_sky_bounds(final_path, bounds)
    scene.save(step + opt.finetune_iterations)
    torch.save((gaussians.capture_feature(), opt.finetune_iterations), os.path.join(final_path, "gaussians.pth"))

    if depth_optimizer is not None:
        save_depth_calibration(final_path, depth_cameras, depth_optimizer)

    if gaussians.mlp is not None:
        gaussians.save_mlp(final_path)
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
    parser.add_argument('--gt_depth', action='store_true', default=False,
                        help="Enable depth supervision from the dataset's depths directory")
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
    opt_args.gt_depth = args.gt_depth
    dataset_args.load_all_images = args.load_all_images
    dataset_args.downsample_factor = args.downsample_factor

    log_dir, run_time = prepare_output_and_logger(dataset_args)
    with SummaryWriter(log_dir=log_dir) as tb_writer:
        log_run_parameters(tb_writer, run_time, args, dataset_args, opt_args, pipe_args)
        training(dataset_args, opt_args, pipe_args, set(args.save_iterations) | set(args.checkpoint_iterations),
                level=args.level, checkpoint=args.ckpt_path, debug_from=args.debug_from,
                tb_writer=tb_writer, test_every=args.test_every)