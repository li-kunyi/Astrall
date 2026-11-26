import os
import re
import sys
sys.path.append("..")

from argparse import ArgumentParser

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from scene import Scene
from gaussian_renderer import GaussianModel, render
from arguments import ModelParams, OptimizationParams, PipelineParams
from model.model import Attention
from utils.geometry_utils import depths_to_points
from utils.camera_pose import load_saved_poses


def visualize_depth(depth, dmin=0.01, dmax=20.0):
    depth = depth.squeeze().cpu().numpy()
    depth = np.clip((depth - dmin) / (dmax - dmin + 1e-8), 0, 1)
    return (plt.cm.viridis(depth)[:, :, :3] * 255).astype(np.uint8)


def build_random_proj(in_dim, out_dim=3, seed=0):
    rng = np.random.RandomState(seed)
    projection = rng.randn(in_dim, out_dim).astype(np.float32)
    projection /= np.linalg.norm(projection, axis=0, keepdims=True) + 1e-8
    return torch.from_numpy(projection).cuda()


def apply_random_proj(projection, features, temp=0.5, low_percentile=0.02,
                      high_percentile=0.98, saturation_scale=1.35):
    height, width, _ = features.shape
    projected = torch.sigmoid(features.reshape(-1, features.shape[-1]) @ projection / temp)
    projected = projected.reshape(height, width, 3)

    low, high = torch.quantile(
        projected, torch.tensor(
            [low_percentile, high_percentile],
            device=projected.device,
            dtype=projected.dtype,
        ),
    )
    if high <= low:
        normalized = torch.full_like(projected, 0.5)
    else:
        normalized = ((projected - low) / (high - low)).clamp(0, 1)

    rgb = (normalized * 255).byte().cpu().numpy()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1].astype(np.float32) * saturation_scale,
        0,
        255,
    ).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def sequence_id_from_view(view):
    stem = os.path.splitext(view.image_name)[0]
    match = re.search(r"_?cam_?(\d+)$", stem, re.IGNORECASE)
    if match is None:
        raise ValueError(
            f"Camera name '{view.image_name}' must end with cam0, cam_0, _cam0, or _cam_0"
        )
    return int(match.group(1)), stem[:match.start()]


def natural_sort_key(value):
    return tuple(
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    )


def group_views_by_sequence(views):
    grouped = {}
    for view in views:
        sequence_id, frame_name = sequence_id_from_view(view)
        grouped.setdefault(sequence_id, []).append((frame_name, view))

    return {
        sequence_id: [view for _, view in sorted(frames, key=lambda item: natural_sort_key(item[0]))]
        for sequence_id, frames in sorted(grouped.items())
    }


def create_video_writers(save_dir, sequence_name, level, view, fps=30):
    size = (view.image_width, view.image_height)
    writers = {}
    for kind in ("rgb", "depth", "instance", "language"):
        path = os.path.join(save_dir, f"{sequence_name}_{level}_{kind}.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            writer.release()
            for existing_writer in writers.values():
                existing_writer.release()
            raise RuntimeError(f"Could not open video writer for {path}")
        writers[kind] = writer
    return writers


def evaluate(dataset, opt, pipeline, ckpt_path, attn_ckpt_path,
             levels=("l",), device="cuda", output_mode="both"):
    output_root = os.path.join(dataset.model_path, "eval_vis_sequences")
    os.makedirs(output_root, exist_ok=True)

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type, opt)
    scene = Scene(dataset, gaussians, shuffle=False)
    sequences = group_views_by_sequence(scene.getTrainCameras())
    print(f"[INFO] Found camera sequences: {', '.join(f'cam{sid}' for sid in sequences)}")

    background = torch.tensor([1, 1, 1], dtype=torch.float32, device=device)
    attn = Attention(
        feat_dim=opt.ins_feature_dim,
        vl_feat_dim=opt.vl_feature_dim,
        num_slots=opt.slot_num,
        hidden_dim=opt.hidden_dim,
        vl_slot_dim=opt.vl_slot_dim,
        use_geo=opt.use_geometry,
        use_rgb=opt.use_rgb,
        random_init=opt.random_init,
    ).to(device)

    with torch.no_grad():
        for level in levels:
            print(f"\n[INFO] Processing level: {level}")
            gaussian_ckpt = os.path.join(ckpt_path, level, "ckpt30000")
            attn_ckpt = os.path.join(attn_ckpt_path, level, "ckpt_attn10000")

            model_params, _ = torch.load(os.path.join(gaussian_ckpt, "gaussians.pth"))
            gaussians.restore_feature(model_params, opt)
            load_saved_poses(gaussian_ckpt, scene.getTrainCameras())
            if opt.use_mlp:
                gaussians.set_mlp(opt.ins_feature_dim, opt.pe_type)
                gaussians.load_mlp(gaussian_ckpt)
            attn.load(attn_ckpt)

            W_ins = build_random_proj(opt.ins_feature_dim, 3, seed=10)
            W_lang = build_random_proj(opt.vl_feature_dim, 3, seed=10)

            for sequence_id, views in sequences.items():
                sequence_name = f"cam{sequence_id}"
                save_dir = os.path.join(output_root, level, sequence_name)
                os.makedirs(save_dir, exist_ok=True)
                writers = (
                    create_video_writers(save_dir, sequence_name, level, views[0])
                    if output_mode in ("mp4", "both") else {}
                )
                try:
                    for idx, view in enumerate(tqdm(views, desc=f"{level}/{sequence_name}")):
                        render_pkg = render(view, gaussians, pipeline, background)
                        image = render_pkg["render"]
                        depth = render_pkg["depth"]
                        rgb_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        depth_np = visualize_depth(depth)

                        ins_pkg = render(
                            view, gaussians, pipeline, background,
                            render_instance=True, render_rgb=False,
                        )
                        instance_feature = ins_pkg["render_ins_feature"].permute(1, 2, 0)
                        ins_vis = apply_random_proj(W_ins, instance_feature)

                        rgb = image.permute(1, 2, 0)
                        height, width, _ = rgb.shape
                        feature = instance_feature
                        if opt.use_rgb:
                            rgb_embed = attn.rgb_embed(rgb.reshape(-1, 3)).reshape(height, width, -1)
                            feature = torch.cat([rgb_embed, feature], dim=-1)

                        if opt.use_geometry:
                            points = depths_to_points(view, depth, world_frame=True)
                            geo = attn.PEn(points.reshape(-1, 3)).reshape(height, width, -1)
                            feature = torch.cat([feature, geo], dim=-1)

                        feature_dim = feature.shape[-1]
                        out, _ = attn.inference(feature.reshape(-1, feature_dim).float())
                        lang = out["vl"].reshape(height, width, -1)
                        lang_vis = apply_random_proj(W_lang, lang)

                        if output_mode in ("jpg", "both"):
                            cv2.imwrite(os.path.join(save_dir, f"{idx:05d}_rgb.jpg"), rgb_np[:, :, ::-1])
                            cv2.imwrite(os.path.join(save_dir, f"{idx:05d}_depth.jpg"), depth_np[:, :, ::-1])
                            cv2.imwrite(os.path.join(save_dir, f"{idx:05d}_ins.jpg"), ins_vis[:, :, ::-1])
                            cv2.imwrite(os.path.join(save_dir, f"{idx:05d}_lang.jpg"), lang_vis[:, :, ::-1])

                        if writers:
                            frames = {
                                "rgb": rgb_np,
                                "depth": depth_np,
                                "instance": ins_vis,
                                "language": lang_vis,
                            }
                            for kind, writer in writers.items():
                                writer.write(cv2.cvtColor(frames[kind], cv2.COLOR_RGB2BGR))
                finally:
                    for writer in writers.values():
                        writer.release()

                print(f"[DONE] Saved {sequence_name} for level {level} to {save_dir}")


if __name__ == "__main__":
    parser = ArgumentParser()
    model = ModelParams(parser)
    op = OptimizationParams(parser)
    pipeline = PipelineParams(parser)

    parser.add_argument("--scene_name", type=str, required=True)
    parser.add_argument("--gaussian_ckpt", type=str, required=True)
    parser.add_argument("--attn_ckpt", type=str, required=True)
    parser.add_argument("--level", type=str, default="l")
    parser.add_argument("--output_mode", type=str, default="both", choices=["mp4", "jpg", "both"])
    args = parser.parse_args()

    dataset_args = model.extract(args)
    opt_args = op.extract(args)
    pipe_args = pipeline.extract(args)
    levels = ["l", "m", "s"] if args.level == "all" else [args.level]

    evaluate(
        dataset_args,
        opt_args,
        pipe_args,
        args.gaussian_ckpt,
        args.attn_ckpt,
        levels=levels,
        output_mode=args.output_mode,
    )
