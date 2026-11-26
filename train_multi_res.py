import os
import sys
import math
from argparse import ArgumentParser

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from arguments.args_multi_res import ModelParams, OptimizationParams, PipelineParams
from gaussian_renderer import render
from model.light_refinement import LightRefinement
from scene import Scene, GaussianModel
from train_abs import (
    _light_refinement_lr_schedule, appearance_losses, depth_calibration_setup,
    depth_normal_losses, gt_depth_losses, load_gt_depth, load_image_mask,
    load_light_refinement_checkpoint, log_run_parameters, prepare_output_and_logger,
    save_depth_calibration, save_light_refinement_checkpoint, scaling_losses,
    setup_densification, sync_densification_parameters, training_report,
)
from utils.general_utils import safe_state
from utils.geometry_utils import depth_to_normal
from utils.viewpoint_sampler import ViewpointSampler
from utils.vis_utils import visualizer_rgb


RESOLUTIONS = (8, 4, 2, 1)


def _state_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _state_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_state_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_state_to_device(item, device) for item in value)
    return value


def save_checkpoint(path, scene, gaussians, resolution, iteration, iterations,
                    strategy_state, depth_cameras, depth_optimizer,
                    light_refinement, light_optimizer, camera_names):
    os.makedirs(path, exist_ok=True)
    torch.save((gaussians.capture_feature(), iteration), os.path.join(path, "gaussians.pth"))
    torch.save({
        "resolution": resolution,
        "iteration": iteration,
        "iterations": iterations,
        "strategy_state": strategy_state,
    }, os.path.join(path, "multi_res.pth"))
    if depth_optimizer is not None:
        save_depth_calibration(path, depth_cameras, depth_optimizer)
    if light_refinement is not None:
        save_light_refinement_checkpoint(path, light_refinement, light_optimizer, camera_names)
    scene.save(iteration)


def train_resolution(scene, gaussians, cameras, dataset, opt, pipe, background,
                     resolution, first_iter, strategy_state, depth_cameras, depth_optimizer,
                     light_refinement, light_optimizer, camera_names, camera_indices,
                     saving_iterations, tb_writer, debug_from):
    strategy = params = optimizers = None
    if opt.densify and resolution != 8:
        strategy, initial_state, params, optimizers = setup_densification(
            gaussians, opt, scene.cameras_extent
        )
        if strategy_state is None:
            strategy_state = initial_state
    elif strategy_state is not None:
        raise ValueError(f"Checkpoint contains densification state but densification is disabled at resolution 1/{resolution}")
    sampler = ViewpointSampler(cameras)
    light_schedule = (
        _light_refinement_lr_schedule("stage1", opt.iterations, opt)
        if light_refinement is not None else None
    )
    progress = tqdm(total=opt.iterations, initial=first_iter, desc=f"resolution 1/{resolution}")
    step_offset = RESOLUTIONS.index(resolution) * opt.iterations

    for iteration in range(first_iter + 1, opt.iterations + 1):
        step = step_offset + iteration
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()
        camera = sampler.next()
        if step - 1 == debug_from:
            pipe.debug = True
        bg = (torch.randint(0, 2, (1,), device=background.device).float().expand(3)
              if opt.random_background else background)
        refining = strategy is not None and iteration < opt.densify_until_iter
        use_gt_depth = depth_optimizer is not None and iteration > opt.depth_normal_from_iter
        if light_optimizer is not None:
            for group in light_optimizer.param_groups:
                group["lr"] = float(light_schedule(iteration))
            light_optimizer.zero_grad(set_to_none=True)

        render_pkg = render(
            camera, gaussians, pipe, bg, render_instance=False,
            render_normals=use_gt_depth and opt.lambda_gt_depth_normal > 0,
            absgrad=refining and opt.abs_grad,
        )
        image = render_pkg["render"]
        refined = None
        if light_refinement is not None:
            refined = light_refinement(image, camera_indices[camera.image_name])
        image_mask = load_image_mask(camera, dataset).to(image.device) if opt.image_mask else None
        gt_image = camera.original_image.to(image.device)
        loss, metrics, gt_image = appearance_losses(image, gt_image, image_mask, camera, opt, refined_image=refined)
        render_pkg["gt_image"] = gt_image
        alpha_loss = (1.0 - render_pkg["alpha"]).abs().mean()
        loss = loss + opt.lambda_alpha * alpha_loss
        metrics["alpha_loss"] = alpha_loss

        if render_pkg.get("normals") is not None and iteration >= opt.depth_normal_from_iter:
            if not render_pkg["visibility_filter"].any():
                raise RuntimeError(f"No Gaussians are visible for camera {camera.image_name}")
            normal_loss, normal_metrics = depth_normal_losses(render_pkg, camera, opt)
            scaling_loss, scaling_metrics = scaling_losses(render_pkg, gaussians, opt)
            loss = loss + normal_loss + scaling_loss
            metrics.update(normal_metrics)
            metrics.update(scaling_metrics)
        gt_depth = None
        if use_gt_depth:
            gt_depth = load_gt_depth(camera, dataset).to(image.device)
            depth_loss, depth_metrics = gt_depth_losses(
                camera, gt_depth, image_mask, render_pkg, opt, loss_weight_scale=0.2
            )
            loss = loss + depth_loss
            metrics.update(depth_metrics)

        if refining:
            strategy.step_pre_backward(params, optimizers, strategy_state, iteration, render_pkg["info"])
        loss.backward()
        with torch.no_grad():
            if iteration % 10 == 0 or iteration == opt.iterations:
                progress.set_postfix({"Loss": f"{loss.item():.7f}"})
            progress.update(1)
            if iteration % 100 == 0:
                metrics["loss"] = loss
                training_report(tb_writer, step, metrics)
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
            if light_optimizer is not None:
                light_optimizer.step()
                light_optimizer.zero_grad(set_to_none=True)
            if use_gt_depth:
                depth_optimizer.step()
                camera.gt_depth_scale.clamp_(min=1e-6)
                depth_optimizer.zero_grad(set_to_none=True)
            if refining:
                strategy.step_post_backward(params, optimizers, strategy_state, iteration,
                                            render_pkg["info"], packed=False)
                sync_densification_parameters(gaussians, params)
                if gaussians.get_xyz.shape[0] == 0:
                    raise RuntimeError(f"All Gaussians were pruned at resolution 1/{resolution}, iteration {iteration}")
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    tb_writer.add_scalar("appearance/gaussian_count", gaussians.get_xyz.shape[0], step)
            if iteration in saving_iterations:
                save_checkpoint(
                    os.path.join(scene.model_path, f"ckpt{iteration}"),
                    scene, gaussians, resolution, iteration, opt.iterations, strategy_state,
                    depth_cameras, depth_optimizer, light_refinement, light_optimizer, camera_names,
                )
            if iteration % 100 == 0 and opt.verbose:
                if "depth_normals" not in render_pkg:
                    render_pkg["depth_normals"], _ = depth_to_normal(camera, render_pkg["depth"], world_frame=True)
                if use_gt_depth:
                    render_pkg["gt_depth"] = gt_depth
                    render_pkg["gt_depth_normals"], _ = depth_to_normal(camera, gt_depth, world_frame=True)
                visualizer_rgb(render_pkg, step, scene.model_path)
        if not getattr(dataset, "load_all_images", True):
            camera.unload_image()
    progress.close()


def training(dataset, opt, pipe, saving_iterations, checkpoint=None, debug_from=-1, tb_writer=None):
    if opt.iterations <= 0:
        raise ValueError("iterations must be positive")
    if opt.densify and (opt.densification_interval <= 0 or opt.opacity_reset_interval <= 0
                        or opt.densify_from_iter < 0 or opt.densify_until_iter <= opt.densify_from_iter):
        raise ValueError("Invalid densification interval or iteration range")
    if opt.gt_depth and (not math.isfinite(opt.gt_depth_lr) or opt.gt_depth_lr <= 0
                         or not math.isfinite(opt.lambda_gt_depth) or opt.lambda_gt_depth < 0
                         or not math.isfinite(opt.lambda_gt_depth_normal) or opt.lambda_gt_depth_normal < 0
                         or (opt.lambda_gt_depth == 0 and opt.lambda_gt_depth_normal == 0)):
        raise ValueError("GT depth learning rate must be positive and loss weights must be non-negative with at least one positive")
    root = dataset.model_path
    dataset.resolution = 1
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    scene = Scene(dataset, gaussians, resolution_scales=list(RESOLUTIONS))
    gaussians.training_setup(opt)
    resume_resolution, first_iter, resume_state = RESOLUTIONS[0], 0, None
    if checkpoint is not None:
        meta = torch.load(os.path.join(checkpoint, "multi_res.pth"), map_location="cpu", weights_only=True)
        resume_resolution = meta["resolution"]
        first_iter = meta["iteration"]
        if (resume_resolution not in RESOLUTIONS or meta["iterations"] != opt.iterations
                or not 0 <= first_iter <= opt.iterations):
            raise ValueError("Multi-resolution checkpoint does not match the requested training")
        model_params, saved_iter = torch.load(os.path.join(checkpoint, "gaussians.pth"), weights_only=False)
        if saved_iter != first_iter or any(value is not None for value in model_params[7:11]):
            raise ValueError("Invalid Gaussian checkpoint for multi-resolution training")
        gaussians.restore_feature(model_params, opt)
        resume_state = _state_to_device(meta["strategy_state"], gaussians.get_xyz.device)

    camera_names = sorted(camera.image_name for camera in scene.getTrainCameras(RESOLUTIONS[0]))
    if not camera_names or len(set(camera_names)) != len(camera_names):
        raise ValueError("Training cameras must have unique image names")
    camera_indices = {name: index for index, name in enumerate(camera_names)}
    light_refinement = light_optimizer = None
    if opt.use_light_refinement:
        light_refinement = LightRefinement(len(camera_names)).cuda()
        light_optimizer = torch.optim.Adam(light_refinement.parameters(), lr=opt.light_refine_lr_init_1)
        if checkpoint is not None:
            load_light_refinement_checkpoint(checkpoint, light_refinement, light_optimizer, camera_names)
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                              dtype=torch.float32, device="cuda")
    previous_checkpoint = checkpoint
    for resolution in RESOLUTIONS[RESOLUTIONS.index(resume_resolution):]:
        cameras = scene.getTrainCameras(resolution)
        if sorted(camera.image_name for camera in cameras) != camera_names:
            raise ValueError("Training camera names differ between resolutions")
        scene.model_path = os.path.join(root, f"resolution_{resolution}")
        os.makedirs(scene.model_path, exist_ok=True)
        depth_cameras = depth_optimizer = None
        if opt.gt_depth:
            depth_cameras, depth_optimizer = depth_calibration_setup(cameras, dataset, opt, previous_checkpoint)
        current_first = first_iter if resolution == resume_resolution else 0
        current_state = resume_state if resolution == resume_resolution else None
        train_resolution(
            scene, gaussians, cameras, dataset, opt, pipe, background, resolution,
            current_first, current_state, depth_cameras, depth_optimizer,
            light_refinement, light_optimizer, camera_names, camera_indices,
            set(saving_iterations) | {opt.iterations}, tb_writer, debug_from,
        )
        previous_checkpoint = os.path.join(scene.model_path, f"ckpt{opt.iterations}")
        if (current_first == opt.iterations
                and os.path.abspath(checkpoint) != os.path.abspath(previous_checkpoint)):
            save_checkpoint(
                previous_checkpoint, scene, gaussians, resolution, opt.iterations, opt.iterations,
                current_state, depth_cameras, depth_optimizer, light_refinement, light_optimizer, camera_names,
            )
        if not os.path.isfile(os.path.join(previous_checkpoint, "gaussians.pth")):
            raise FileNotFoundError(f"Completed resolution checkpoint missing: {previous_checkpoint}")
        first_iter, resume_state = 0, None
    print("Multi-resolution training completed.")


if __name__ == "__main__":
    parser = ArgumentParser(description="Multi-resolution training")
    lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_every", type=int, default=1000)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[15_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--encoder", type=str, default="clip")
    parser.add_argument("--level", type=str, default="l")
    parser.add_argument("--margin", type=int, default=0)
    parser.add_argument("--load_all_images", action="store_true", default=False)
    parser.add_argument("--downsample_factor", type=int, default=None)
    args = parser.parse_args(sys.argv[1:])
    if args.test_every <= 0:
        parser.error("--test_every must be positive")
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    dataset, opt, pipe = lp.extract(args), op.extract(args), pp.extract(args)
    dataset.im_path = os.path.join(dataset.im_path, args.level, args.encoder)
    dataset.lf_path = os.path.join(dataset.lf_path, args.level, args.encoder)
    dataset.load_all_images = args.load_all_images
    dataset.downsample_factor = args.downsample_factor
    opt.vl_feature_dim = 512
    opt.margin = args.margin
    log_dir, run_time = prepare_output_and_logger(dataset)
    with SummaryWriter(log_dir=log_dir) as writer:
        log_run_parameters(writer, run_time, args, dataset, opt, pipe)
        training(dataset, opt, pipe, set(args.save_iterations) | set(args.checkpoint_iterations),
                 checkpoint=args.ckpt_path, debug_from=args.debug_from, tb_writer=writer)
