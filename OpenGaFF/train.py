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
import tempfile
import warnings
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
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
import numpy as np
from tqdm import tqdm
from utils.image_utils import psnr
from utils.viewpoint_sampler import ViewpointSampler, load_camera_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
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


def appearance_losses(image, gt_image, image_mask, render_pkg, viewpoint_cam, gaussians, opt, iteration):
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
    if rendered_normal is not None and iteration >= opt.depth_normal_from_iter:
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


def training(dataset, opt, pipe, saving_iterations, 
             level='l', checkpoint=None, debug_from=None, tb_writer=None, test_every=1000):
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    if checkpoint is not None and os.path.exists(f"{checkpoint}/gaussians.pth"):
        print("Loading existing Gaussian Model.")
        (model_params, first_iter) = torch.load(f"{checkpoint}/gaussians.pth")
        gaussians.restore_feature(model_params, opt)

    depth_optimizer = None
    if opt.gt_depth:
        if (not math.isfinite(opt.gt_depth_lr) or opt.gt_depth_lr <= 0
                or not math.isfinite(opt.lambda_gt_depth) or opt.lambda_gt_depth < 0
                or not math.isfinite(opt.lambda_gt_depth_normal) or opt.lambda_gt_depth_normal < 0
                or (opt.lambda_gt_depth == 0 and opt.lambda_gt_depth_normal == 0)):
            raise ValueError("GT depth learning rate must be positive and loss weights must be non-negative with at least one positive")
        depth_cameras, depth_optimizer = depth_calibration_setup(
            scene.getTrainCameras(), dataset, opt, checkpoint
        )

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_sampler = ViewpointSampler(scene.getTrainCameras())
    ema_loss_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), initial=first_iter, total=opt.iterations, desc="Appearance Training")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        viewpoint_cam = viewpoint_sampler.next()

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, render_instance=False)

        image, viewspace_point_tensor, visibility_filter, radii = \
            render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        image_mask = load_image_mask(viewpoint_cam, dataset).to(device=image.device) if opt.image_mask else None

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        render_pkg["gt_image"] = gt_image

        loss, metrics = appearance_losses(
            image, gt_image, image_mask, render_pkg, viewpoint_cam, gaussians, opt, iteration,
        )

        if depth_optimizer is not None:
            gt_depth = load_gt_depth(viewpoint_cam, dataset).to(device=image.device)
            depth_total, depth_metrics = gt_depth_losses(
                viewpoint_cam, gt_depth, image_mask, render_pkg, opt
            )
            if iteration > opt.densify_from_iter:
                loss = loss + depth_total
            metrics.update(depth_metrics)

        # instance feature training
        if iteration > opt.densify_until_iter:
            if gaussians.ins_optimizer is None:
                if opt.use_mlp:
                    print("Use MLP Mode.")
                    gaussians.set_mlp(opt.ins_feature_dim, opt.pe_type)
                else:
                    print("Use Per Gaussian Feature Mode.")
                gaussians.training_setup_ins(opt)

            ins_total, ins_metrics = instance_losses(
                viewpoint_cam, gaussians, pipe, bg, dataset, opt, level, image_mask, render_pkg,
            )
            loss = loss + ins_total
            metrics.update(ins_metrics)

        loss.backward()

        iter_end.record()

        # Gaussian Update
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = loss.item()

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log
            if iteration % 100 == 0:
                metrics["loss"] = loss
                training_report(tb_writer, iteration, metrics)
            if iteration % test_every == 0:
                psnr_report(tb_writer, iteration, "train", scene.getTrainCameras(), scene, pipe, background)
                psnr_report(tb_writer, iteration, "test", scene.getTestCameras(), scene, pipe, background)

            # Gaussian densification
            if iteration < opt.densify_until_iter and opt.densify:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, image.shape[2], image.shape[1])

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 and opt.densify:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.01, scene.cameras_extent, size_threshold, radii)
                    tb_writer.add_scalar("appearance/gaussian_count", gaussians.get_xyz.shape[0], iteration)
                
                if iteration % opt.opacity_reset_interval == 0:
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

                if depth_optimizer is not None:
                    depth_optimizer.step()
                    viewpoint_cam.gt_depth_scale.clamp_(min=1e-6)
                    depth_optimizer.zero_grad(set_to_none=True)

                if gaussians.ins_optimizer is not None:
                    gaussians.ins_optimizer.step()
                    gaussians.ins_optimizer.zero_grad(set_to_none = True)
                
            if iteration == (opt.iterations // 2):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                os.makedirs(scene.model_path + "/ckpt" + str(iteration), exist_ok=True)

                torch.save((gaussians.capture_feature(), iteration), scene.model_path + "/ckpt" + str(iteration) + "/gaussians.pth")
                if depth_optimizer is not None:
                    save_depth_calibration(scene.model_path + "/ckpt" + str(iteration), depth_cameras, depth_optimizer)
                if gaussians.mlp is not None:
                    gaussians.save_mlp(scene.model_path + "/ckpt" + str(iteration))

            # Visualization
            if iteration % 100 == 0 and opt.verbose:
                if "depth_normals" not in render_pkg:
                    depth_normal, _ = depth_to_normal(
                        viewpoint_cam, render_pkg["depth"], world_frame=True
                    )
                    render_pkg["depth_normals"] = depth_normal
                if iteration <= (opt.iterations // 2):
                    visualizer_rgb(render_pkg, iteration, scene.model_path)
                else:
                    visualizer_rgb(render_pkg, iteration, f"{scene.model_path}/{level}")

        if not getattr(dataset, "load_all_images", True):
            render_pkg.pop("gt_image", None)
            del gt_image
            viewpoint_cam.unload_image()

    print("\n[ITER {}] Saving Checkpoint".format(iteration))
    os.makedirs(f"{scene.model_path}/{level}/ckpt{iteration}", exist_ok=True)
    scene.save(iteration)
    torch.save((gaussians.capture_feature(), iteration), f"{scene.model_path}/{level}/ckpt{iteration}/gaussians.pth")
    if depth_optimizer is not None:
        save_depth_calibration(f"{scene.model_path}/{level}/ckpt{iteration}", depth_cameras, depth_optimizer)
    if gaussians.mlp is not None:
        gaussians.save_mlp(f"{scene.model_path}/{level}/ckpt{iteration}")

    print("Gaussian Appearance Training Completed!")


def training_semantic(dataset, opt, pipe, checkpoint_iterations, 
                      level='l', checkpoint=None, encoder='clip', tb_writer=None):
    first_iter = 0
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    scene = Scene(dataset, gaussians)

    if checkpoint is not None and os.path.exists(f"{checkpoint}/gaussians.pth"):
        print("Loading existing Gaussian Model.")
        (model_params, _) = torch.load(f"{checkpoint}/gaussians.pth")
        gaussians.restore_feature(model_params, opt)
        if opt.use_mlp:
            gaussians.set_mlp(opt.ins_feature_dim, opt.pe_type)
            gaussians.load_mlp(checkpoint)
    else:
        raise("Start Appearance Training First!")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_sampler = ViewpointSampler(scene.getTrainCameras())

    # Set up Attention model
    use_ins = True
    use_rgb = opt.use_rgb
    use_geo = opt.use_geometry

    # instance feature to semantics
    Attn = Attention(feat_dim=opt.ins_feature_dim,
                     vl_feat_dim=opt.vl_feature_dim, 
                     num_slots=opt.slot_num, 
                     hidden_dim=opt.hidden_dim, 
                     vl_slot_dim=opt.vl_slot_dim,
                     use_geo=use_geo,
                     use_rgb=use_rgb,
                     random_init=opt.random_init,
                     slot_path=os.path.join(dataset.lf_path, "cluster.npy")
                     ).cuda()
    
    if checkpoint is not None and os.path.exists(f"{checkpoint}/attn_module.pth"):
        print("Loading existing Attention Model.")
        Attn.load(checkpoint)

    optimizer = torch.optim.Adam(Attn.parameters(), lr=opt.attn_lr)
    slot_optimizer = Attn.set_slots_optimizer(lr=opt.attn_lr)

    total_iterations = opt.semantic_iterations
    batchsize = 8192 * 4

    progress_bar = tqdm(range(first_iter, total_iterations), initial=first_iter, total=total_iterations, desc="Semantic Training")
    first_iter += 1
    for iteration in range(first_iter, total_iterations + 1):
        iter_start.record()

        # Pick a random Camera
        viewpoint_cam = viewpoint_sampler.next()
        image_mask = load_image_mask(viewpoint_cam, dataset).cuda() if dataset.image_mask else None

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        with torch.no_grad():
            render_pkg = render(viewpoint_cam, gaussians, pipe, bg, render_instance=False)
            render_pkg["gt_image"] = viewpoint_cam.original_image.cuda()
            visibility_filter = render_pkg["visibility_filter"].detach()

            # instance feature training
            ins_pkg = render(viewpoint_cam, gaussians, pipe, bg, render_instance=True, render_rgb=False, mask=visibility_filter)
            instance_feature = ins_pkg["render_ins_feature"]  # [D, H, W]
            render_pkg["render_ins_feature"] = instance_feature

            image = render_pkg["render"].permute(1, 2, 0).cuda()

            instance_feature = render_pkg["render_ins_feature"].permute(1, 2, 0).cuda()
            
            gt_image = render_pkg["gt_image"].permute(1, 2, 0).cuda()
            H, W, C = gt_image.shape

            depth = render_pkg["depth"]
            pts_world = depths_to_points(viewpoint_cam, depth, world_frame=True)
            render_pkg["render_pts_world"] = pts_world.reshape(H, W, 3).permute(2, 0, 1)
            pts_map = pts_world.reshape(H, W, 3).cuda()
            
            # Load target Vision-Language feature map
            name = viewpoint_cam.image_name.split('.')[0]
            vl_feature, valid_mask, gt_instance_masks = Attn.load_target_feature(dataset.lf_path, name, H, W, encoder=encoder, level=level)
            render_pkg["vl_feature"] = vl_feature
            vl_feature = vl_feature.permute(1, 2, 0).cuda()

            # Sample pixels
            random_idx = torch.randint(0, H * W, [batchsize])
            if image_mask is not None:
                valid_mask = valid_mask & image_mask
            valid_sample = valid_mask.reshape(-1)[random_idx]
            rgb_sample = image.reshape(-1, 3)[random_idx][valid_sample]
            pts_sample = pts_map.reshape(-1, 3)[random_idx][valid_sample]
            ins_feature_sample = instance_feature.reshape(-1, instance_feature.shape[-1])[random_idx][valid_sample]  # [H*W, D]
            vl_feature_sample = vl_feature.reshape(-1, vl_feature.shape[-1])[random_idx][valid_sample]
            mask_sample = gt_instance_masks.reshape(-1)[random_idx][valid_sample]

        # Attention forward
        if use_rgb:
            app_feature_sample = Attn.rgb_embed(rgb_sample)
            app_feature_sample = torch.cat([app_feature_sample, ins_feature_sample], dim=-1)
        else:
            app_feature_sample = ins_feature_sample
        
        if use_geo:
            geo_feature_sample = Attn.PEn(pts_sample)
            app_feature_sample = torch.cat([app_feature_sample, geo_feature_sample], dim=-1)

        out_feature, attn_weights = Attn(app_feature_sample.float())

        # Vision-Language loss
        recon_vl_feature = out_feature['vl']        
        vl_loss = cosine_similarity(recon_vl_feature, vl_feature_sample) + l1_loss(recon_vl_feature, vl_feature_sample)

        # Slot Regularization
        # Entropy loss: each pixel only focus one slot
        ent_loss = entropy_loss(attn_weights, eps=1e-8, reduction='mean')
        loss = vl_loss + opt.lambda_ent * ent_loss

        loss.backward()

        optimizer.step()
        slot_optimizer.step()
        optimizer.zero_grad(set_to_none = True)
        slot_optimizer.zero_grad(set_to_none = True)

        with torch.no_grad():
            # Log and Save
            ema_loss_for_log = loss.item()

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if iteration % 100 == 0:
                semantic_report(tb_writer, iteration, loss, vl_loss, ent_loss)

            # Visualization
            if iteration % 500 == 0 and opt.verbose:
                visualizer_semantic(render_pkg, iteration, f"{scene.model_path}/{level}", Attn, use_rgb=use_rgb, use_geo=use_geo, use_ins=use_ins)

            if iteration % 1000 == 0 and opt.verbose:
                visualizer_slot(render_pkg, iteration, f"{scene.model_path}/{level}", Attn, use_rgb=use_rgb, use_geo=use_geo, use_ins=use_ins)
            
        if not getattr(dataset, "load_all_images", True):
            render_pkg.pop("gt_image", None)
            del gt_image
            viewpoint_cam.unload_image()

    print("\n[ITER {}] Saving Checkpoint".format(iteration))
    os.makedirs(f"{scene.model_path}/{level}/ckpt_attn{iteration}", exist_ok=True)
    Attn.save(f"{scene.model_path}/{level}/ckpt_attn{iteration}")

    print("Gaussian Vision-Language Training Completed!")

        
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
    parser.add_argument("--test_every", type=int, default=5000,
                        help="Evaluate and log train/test PSNR every N iterations")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[15_000, 30_000])
    parser.add_argument("--ckpt_path", type=str, default = None)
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

    # # preprocessing: disable once the cluster features are already computed and saved
    # if not os.path.exists(f"{dataset_args.lf_path}/cluster.npy"):
    #     clustering(dataset_args.lf_path, dim=opt_args.ins_feature_dim, cluster_feat=not opt_args.random_init)

    log_dir, run_time = prepare_output_and_logger(dataset_args)
    with SummaryWriter(log_dir=log_dir) as tb_writer:
        log_run_parameters(tb_writer, run_time, args, dataset_args, opt_args, pipe_args)
        if not os.path.exists(f"{args.ckpt_path}/{args.level}/ckpt100000/gaussians.pth"):
            training(dataset_args, opt_args, pipe_args, args.save_iterations,
                    level=args.level, checkpoint=f"{args.ckpt_path}/ckpt50000", debug_from=args.debug_from,
                    tb_writer=tb_writer, test_every=args.test_every)

        if os.path.exists(f"{args.ckpt_path}/{args.level}/ckpt100000/gaussians.pth"):
            training_semantic(dataset_args, opt_args, pipe_args, [], checkpoint=f"{args.ckpt_path}/{args.level}/ckpt100000",
                            level=args.level, encoder=args.encoder, tb_writer=tb_writer)
