from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk
from sklearn.decomposition import PCA
from tkinter import messagebox, ttk
import tkinter as tk

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from arguments import OptimizationParams, PipelineParams
from gaussian_renderer import render
from model.model import Attention
from preprocessor.CLIP import OpenCLIPNetworkConfig
from preprocessor.SigLIP import SIGLIP_MODEL, SigLIPNetwork
from scene.gaussian_model import GaussianModel
from scripts.feed_forward import read_checkpoint, validate_gaussians
from utils.geometry_utils import depth_to_normal
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from utils.semantic_features import instance_feature_batches
from utils.sh_utils import SH2RGB


NEGATIVE_PROMPTS = ("object", "things", "stuff", "texture")
VIEW_MODES = ("RGB", "Language features", "Depth", "Normal", "Query")


class OrbitCamera:
    def __init__(self, center: np.ndarray, radius: float, width: int, height: int, device: str):
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = max(float(radius), 0.5)
        self.width = width
        self.height = height
        self.device = device
        self.yaw = -math.pi / 2
        self.pitch = math.radians(-20)
        self.distance = self.radius * 2.2
        self.fov_y = math.radians(50)
        self.near = 0.01
        self.far = max(100.0, self.radius * 20)

    def position(self) -> np.ndarray:
        cos_pitch = math.cos(self.pitch)
        direction = np.array(
            [cos_pitch * math.cos(self.yaw), cos_pitch * math.sin(self.yaw), math.sin(self.pitch)]
        )
        return self.center - direction * self.distance

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.008
        self.pitch = float(np.clip(self.pitch - dy * 0.008, -1.45, 1.45))

    def zoom(self, steps: float) -> None:
        self.distance = float(np.clip(self.distance * (0.9**-steps), self.radius * 0.1, self.radius * 30))

    def pan(self, dx: float, dy: float) -> None:
        direction = self.center - self.position()
        direction /= np.linalg.norm(direction) + 1e-12
        world_up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(direction, world_up)) > 0.98:
            world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(direction, world_up)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, direction)
        world_per_pixel = 2 * self.distance * math.tan(self.fov_y / 2) / self.height
        self.center += world_per_pixel * (-dx * right + dy * up)

    def matrices(self) -> SimpleNamespace:
        position = self.position()
        forward = self.center - position
        forward /= np.linalg.norm(forward) + 1e-12
        world_up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(forward, world_up)) > 0.98:
            world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, forward)
        camera_to_world_rotation = np.stack([right, -up, forward], axis=1)
        world_to_camera_rotation = camera_to_world_rotation.T
        translation = -world_to_camera_rotation @ position

        camera = SimpleNamespace()
        camera.image_width = self.width
        camera.image_height = self.height
        camera.FoVy = self.fov_y
        camera.FoVx = 2 * math.atan(math.tan(self.fov_y / 2) * self.width / self.height)
        camera.znear = self.near
        camera.zfar = self.far
        camera.world_view_transform = torch.as_tensor(
            getWorld2View2(camera_to_world_rotation, translation),
            dtype=torch.float32,
            device=self.device,
        ).transpose(0, 1)
        projection = getProjectionMatrix(
            znear=self.near,
            zfar=self.far,
            fovX=camera.FoVx,
            fovY=camera.FoVy,
        ).to(self.device)
        camera.projection_matrix = projection.transpose(0, 1)
        camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
        camera.camera_center = torch.as_tensor(position, dtype=torch.float32, device=self.device)
        return camera


def build_feature_colors(
    features: torch.Tensor, valid: torch.Tensor, basis: torch.Tensor | None = None,
) -> torch.Tensor:
    valid_indices = torch.nonzero(valid, as_tuple=True)[0].to(features.device)
    if valid_indices.numel() < 3:
        raise ValueError("At least three valid Gaussians are required for feature visualization.")
    sample_count = min(100_000, valid_indices.numel())
    sample_indices = valid_indices[
        torch.linspace(0, valid_indices.numel() - 1, sample_count, device=features.device).long()
    ]
    pca = PCA(n_components=3, random_state=0)
    sample = features[sample_indices].float()
    if basis is not None:
        sample = sample @ basis.T
    pca.fit(sample.cpu().numpy())

    colors = np.zeros((features.shape[0], 3), dtype=np.float32)
    valid_indices_np = valid_indices.cpu().numpy()
    transformed = []
    for start in range(0, valid_indices.numel(), 32_768):
        indices = valid_indices[start : start + 32_768]
        batch = features[indices].float()
        if basis is not None:
            batch = batch @ basis.T
        transformed.append(pca.transform(batch.cpu().numpy()))
    valid_colors = np.concatenate(transformed)
    low = np.percentile(valid_colors, 1, axis=0)
    high = np.percentile(valid_colors, 99, axis=0)
    colors[valid_indices_np] = np.clip((valid_colors - low) / np.maximum(high - low, 1e-6), 0, 1)
    colors[~valid.cpu().numpy()] = 0.5
    return torch.as_tensor(colors, dtype=torch.float32, device=valid.device)


def score_query(
    language_features: torch.Tensor,
    positive_embedding: torch.Tensor,
    negative_embeddings: torch.Tensor,
) -> torch.Tensor:
    positive = F.normalize(positive_embedding.float(), dim=-1).reshape(1, -1)
    negatives = F.normalize(negative_embeddings.float(), dim=-1)
    scores = []
    for batch in language_features.split(32768):
        features = torch.nan_to_num(F.normalize(batch.to(positive.device).float(), dim=-1))
        positive_similarity = features @ positive.T
        negative_similarity = features @ negatives.T
        positive_similarity = positive_similarity.expand_as(negative_similarity)
        pair_logits = torch.stack((positive_similarity, negative_similarity), dim=-1) * 10
        positive_probabilities = torch.softmax(pair_logits, dim=-1)[..., 0]
        scores.append(positive_probabilities.min(dim=-1).values)
    return torch.cat(scores)


def score_slot_query(
    weights: torch.Tensor,
    slots: torch.Tensor,
    basis: torch.Tensor,
    positive_embedding: torch.Tensor,
    negative_embeddings: torch.Tensor,
) -> torch.Tensor:
    embeddings = F.normalize(
        torch.cat((positive_embedding.reshape(1, -1), negative_embeddings), dim=0).float(), dim=-1
    )
    slots = slots.to(embeddings.device)
    basis = basis.to(embeddings.device)
    slot_similarities = slots @ embeddings.T
    scores = []
    for batch in weights.split(32768):
        batch = batch.to(embeddings.device).float()
        norms = torch.linalg.vector_norm(batch @ basis.T, dim=-1, keepdim=True)
        similarities = torch.nan_to_num((batch @ slot_similarities) / norms.clamp_min(1e-12))
        # Near cancellation, use the original calculation to avoid QR roundoff dominating the norm.
        near_zero = norms.squeeze(-1) < 1e-5
        if near_zero.any():
            features = torch.nan_to_num(F.normalize(batch[near_zero] @ slots, dim=-1))
            similarities[near_zero] = features @ embeddings.T
        positive = similarities[:, :1].expand_as(similarities[:, 1:])
        pair_logits = torch.stack((positive, similarities[:, 1:]), dim=-1) * 10
        scores.append(torch.softmax(pair_logits, dim=-1)[..., 0].min(dim=-1).values)
    return torch.cat(scores)


def robust_bounding_box(
    points: torch.Tensor,
    coverage: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    points = points[torch.isfinite(points).all(dim=1)].float()
    if points.numel() == 0:
        raise ValueError("Cannot calculate a bounding box without finite points.")
    if not 0 < coverage <= 1:
        raise ValueError("Bounding-box coverage must be in the range (0, 1].")

    center = points.median(dim=0).values
    distances = torch.linalg.vector_norm(points - center, dim=1)
    keep_count = max(1, math.ceil(points.shape[0] * coverage))
    maximum_distance = torch.kthvalue(distances, keep_count).values
    inliers = distances <= maximum_distance

    inlier_points = points[inliers]
    return inlier_points.amin(dim=0), inlier_points.amax(dim=0), int((~inliers).sum().item())


def draw_bounding_boxes(
    image: np.ndarray,
    camera: SimpleNamespace,
    bounding_box: tuple[torch.Tensor, torch.Tensor],
) -> np.ndarray:
    height, width = image.shape[:2]
    focal_x = width / (2 * math.tan(camera.FoVx / 2))
    focal_y = height / (2 * math.tan(camera.FoVy / 2))
    view_transform = camera.world_view_transform
    edge_pairs = [
        (corner, corner ^ (1 << axis))
        for corner in range(8)
        for axis in range(3)
        if corner < (corner ^ (1 << axis))
    ]
    minimum, maximum = bounding_box
    bounds = torch.stack((minimum, maximum)).detach().to(
        device=view_transform.device, dtype=view_transform.dtype
    )
    corners = torch.stack(
        [
            torch.stack(
                [bounds[(corner >> axis) & 1, axis] for axis in range(3)]
            )
            for corner in range(8)
        ]
    )
    homogeneous = torch.cat(
        (corners, torch.ones((8, 1), device=corners.device, dtype=corners.dtype)),
        dim=1,
    )
    camera_points = (homogeneous @ view_transform).detach().cpu().numpy()
    color = (142, 178, 146)

    for start, end in edge_pairs:
        first = camera_points[start, :3].copy()
        second = camera_points[end, :3].copy()
        near = float(camera.znear)
        if first[2] <= near and second[2] <= near:
            continue
        if first[2] <= near:
            first = first + (second - first) * ((near - first[2]) / (second[2] - first[2]))
        elif second[2] <= near:
            second = second + (first - second) * ((near - second[2]) / (first[2] - second[2]))

        first_pixel = (
            int(round(focal_x * first[0] / first[2] + width / 2)),
            int(round(focal_y * first[1] / first[2] + height / 2)),
        )
        second_pixel = (
            int(round(focal_x * second[0] / second[2] + width / 2)),
            int(round(focal_y * second[1] / second[2] + height / 2)),
        )
        cv2.line(image, first_pixel, second_pixel, color, 2, cv2.LINE_AA)

    center = (bounds[0] + bounds[1]) * 0.5
    center_homogeneous = torch.cat((center, torch.ones_like(center[:1]))).unsqueeze(0)
    center_camera = (center_homogeneous @ view_transform)[0].detach().cpu().numpy()
    if center_camera[2] > float(camera.znear):
        center_pixel = (
            int(round(focal_x * center_camera[0] / center_camera[2] + width / 2)),
            int(round(focal_y * center_camera[1] / center_camera[2] + height / 2)),
        )
        cv2.circle(image, center_pixel, 7, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(image, center_pixel, 7, color, 2, cv2.LINE_AA)

    return image


def pick_projected_point(
    points: torch.Tensor,
    valid: torch.Tensor,
    camera: SimpleNamespace,
    pixel: tuple[float, float],
    max_distance: float = 20.0,
) -> int | None:
    candidate_mask = valid & torch.isfinite(points).all(dim=1)
    candidate_indices = torch.nonzero(candidate_mask, as_tuple=True)[0]
    if candidate_indices.numel() == 0:
        return None

    candidate_points = points[candidate_indices]
    homogeneous = torch.cat(
        (
            candidate_points,
            torch.ones(
                (candidate_points.shape[0], 1),
                dtype=candidate_points.dtype,
                device=candidate_points.device,
            ),
        ),
        dim=1,
    )
    camera_points = homogeneous @ camera.world_view_transform.to(points.device)
    depth = camera_points[:, 2]
    visible = (
        (depth > camera.znear)
        & (depth < camera.zfar)
    )
    if not visible.any():
        return None

    visible_indices = candidate_indices[visible]
    camera_points = camera_points[visible]
    focal_x = camera.image_width / (2 * math.tan(camera.FoVx / 2))
    focal_y = camera.image_height / (2 * math.tan(camera.FoVy / 2))
    screen_x = focal_x * camera_points[:, 0] / camera_points[:, 2] + camera.image_width / 2
    screen_y = focal_y * camera_points[:, 1] / camera_points[:, 2] + camera.image_height / 2
    screen_points = torch.stack((screen_x, screen_y), dim=1)
    click = torch.tensor(pixel, dtype=screen_points.dtype, device=screen_points.device)
    distances = torch.linalg.vector_norm(screen_points - click, dim=1)
    distance, nearest = distances.min(dim=0)
    if distance.item() > max_distance:
        return None
    return int(visible_indices[nearest].item())


def load_slot_count(attention_path: Path) -> int:
    checkpoint = torch.load(
        attention_path / "attn_module.pth", map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid Attention checkpoint: {attention_path / 'attn_module.pth'}")
    slots = checkpoint.get("vl_slots")
    if not isinstance(slots, torch.Tensor) or slots.ndim != 2 or slots.shape[0] == 0:
        raise ValueError(
            f"Attention checkpoint must contain a non-empty 2D vl_slots tensor: "
            f"{attention_path / 'attn_module.pth'}"
        )
    return slots.shape[0]


def load_text_encoder(args, device: str):
    encoder_name = getattr(args, "encoder", None) or (
        "siglip" if args.mode == "feed-forward" else "clip"
    )
    encoder_checkpoint = getattr(args, "encoder_checkpoint", "")
    if encoder_name == "siglip":
        model_path = encoder_checkpoint or getattr(args, "siglip_model", SIGLIP_MODEL)
        encoder = SigLIPNetwork(model_path, device=device)
        return encoder, encoder.tokenize

    clip_config = OpenCLIPNetworkConfig()
    encoder_configs = {
        "clip": (clip_config.clip_model_type, clip_config.clip_model_pretrained),
        "fastclip": ("MobileCLIP2-B", None),
    }
    if encoder_name not in encoder_configs:
        raise ValueError(f"Unsupported text encoder: {encoder_name}")
    model_name, default_weights = encoder_configs[encoder_name]
    if encoder_name == "fastclip" and not encoder_checkpoint:
        raise ValueError("--encoder-checkpoint is required when --encoder fastclip is selected.")
    if encoder_checkpoint:
        weights_path = Path(encoder_checkpoint).expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Encoder checkpoint not found: {weights_path}")
        pretrained = str(weights_path)
    else:
        pretrained = default_weights
    model_kwargs = (
        {"image_mean": (0, 0, 0), "image_std": (1, 1, 1)}
        if encoder_name == "fastclip" else {}
    )
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, precision="fp16", **model_kwargs,
    )
    if encoder_name == "fastclip":
        mobileclip_package = REPOSITORY_ROOT / "thirdparty" / "ml-mobileclip"
        if str(mobileclip_package) not in sys.path:
            sys.path.insert(0, str(mobileclip_package))
        from mobileclip.modules.common.mobileone import reparameterize_model
        model = reparameterize_model(model)
    return model.eval().to(device), open_clip.get_tokenizer(model_name)


def load_models(args, device: str):
    if args.mode == "feed-forward":
        gaussian_path = Path(args.gaussian_checkpoint).expanduser().resolve()
        feature_path = getattr(args, "language_feature_checkpoint", None)
        if feature_path:
            params, _ = read_checkpoint(gaussian_path)
            feature_path = Path(feature_path).expanduser().resolve()
            if not feature_path.is_file():
                raise FileNotFoundError(f"Language feature checkpoint not found: {feature_path}")
            language_features = torch.load(feature_path, map_location="cpu", weights_only=True)
        else:
            checkpoint, _ = read_checkpoint(gaussian_path, feature=True)
            params, language_features = checkpoint[:-1], checkpoint[-1]
        count = validate_gaussians(params)
        if (not isinstance(language_features, torch.Tensor) or language_features.ndim != 2
                or language_features.shape[0] != count or language_features.shape[1] == 0
                or not language_features.is_floating_point()):
            raise ValueError(f"Expected a floating-point language feature tensor of shape ({count}, D)")
        for batch in language_features.split(16384):
            if not torch.isfinite(batch).all():
                raise ValueError("Language features contain non-finite values")
        degree = math.isqrt(params[3].shape[1] + 1) - 1
        opt = SimpleNamespace(optimizer_type="default", ins_feature_dim=0)
        gaussians = GaussianModel(degree, opt.optimizer_type, opt)
        params = [value.to(device) if isinstance(value, torch.Tensor) else value for value in params]
        gaussians.restore_feature(params, opt, set_optimizer=False)
        encoder, tokenizer = load_text_encoder(args, device)
        return finish_models(gaussians, language_features, encoder, tokenizer, args, device)
    gaussian_path = Path(args.gaussian_checkpoint).expanduser().resolve()
    attention_path = Path(args.attention_checkpoint).expanduser().resolve()
    for path in (gaussian_path, attention_path / "attn_module.pth"):
        if not path.is_file():
            raise FileNotFoundError(f"Required checkpoint not found: {path}")

    defaults_parser = argparse.ArgumentParser(add_help=False)
    optimization_defaults = OptimizationParams(defaults_parser)
    slot_num = load_slot_count(attention_path)
    config_path = attention_path / "viewer_config.json"
    if config_path.is_file():
        with config_path.open() as config_file:
            config = json.load(config_file)
    else:
        config = {}
    opt = SimpleNamespace(
        optimizer_type="default",
        ins_feature_dim=config.get("ins_feature_dim", optimization_defaults.ins_feature_dim),
        use_mlp=config.get("use_mlp", optimization_defaults.use_mlp),
        pe_type=config.get("pe_type", optimization_defaults.pe_type),
        use_rgb=config.get("use_rgb", optimization_defaults.use_rgb),
        use_geometry=config.get("use_geometry", optimization_defaults.use_geometry),
        random_init=True,
        slot_num=slot_num,
        hidden_dim=config.get("hidden_dim", optimization_defaults.hidden_dim),
        vl_slot_dim=config.get("vl_slot_dim", optimization_defaults.vl_slot_dim),
        vl_feature_dim=config.get("vl_feature_dim", 512),
        use_instance_feature=True,
        use_ins=True,
    )
    checkpoint, _ = torch.load(gaussian_path, map_location="cpu", weights_only=False)
    coefficient_count = checkpoint[2].shape[1] + checkpoint[3].shape[1]
    sh_degree = math.isqrt(coefficient_count) - 1
    if (sh_degree + 1) ** 2 != coefficient_count:
        raise ValueError(f"Invalid spherical harmonic coefficient count: {coefficient_count}")
    gaussians = GaussianModel(sh_degree, opt.optimizer_type, opt)
    checkpoint = [
        value.to(device) if isinstance(value, torch.Tensor) else value
        for value in checkpoint
    ]
    gaussians.restore_feature(checkpoint, opt, set_optimizer=False)

    if opt.use_mlp:
        mlp_dir = Path(args.mlp_checkpoint).expanduser().resolve() if args.mlp_checkpoint else gaussian_path.parent
        if not (mlp_dir / "mlp.pth").is_file():
            raise FileNotFoundError(f"Instance MLP checkpoint not found: {mlp_dir / 'mlp.pth'}")
        gaussians.set_mlp(opt.ins_feature_dim, opt.pe_type)
        gaussians.load_mlp(str(mlp_dir), map_location="cpu", device=device)
    elif args.mlp_checkpoint:
        raise ValueError("An MLP checkpoint was supplied, but the per-scene model does not use an MLP")

    attention = Attention(
        feat_dim=opt.ins_feature_dim,
        vl_feat_dim=opt.vl_feature_dim,
        num_slots=slot_num,
        hidden_dim=opt.hidden_dim,
        vl_slot_dim=opt.vl_slot_dim,
        use_rgb=opt.use_rgb,
        use_geo=opt.use_geometry,
        random_init=opt.random_init,
    ).to(device)
    attention.load(str(attention_path), map_location="cpu", device=device)
    attention.eval()

    with torch.inference_mode():
        slots = F.normalize(attention.vl_slots.float(), dim=-1)
        if not torch.isfinite(slots).all():
            raise ValueError("Attention slots contain non-finite values")
        basis = torch.linalg.qr(slots.T, mode="r").R.cpu()
        if basis.shape[0] < 3 and slots.shape[1] >= 3:
            basis = F.pad(basis, (0, 0, 0, 3 - basis.shape[0]))
        weights = torch.empty((len(gaussians.get_xyz), slots.shape[0]), dtype=torch.float32)
        for selection, features in instance_feature_batches(gaussians, attention, opt, 8192):
            weights[selection] = attention.attention_weights(features).cpu()
        slots = slots.detach()
    encoder, tokenizer = load_text_encoder(args, device)
    return finish_models(gaussians, weights, encoder, tokenizer, args, device, slots, basis)


def finish_models(gaussians, language_features, clip_model, tokenizer, args, device, slots=None, basis=None):
    points = gaussians.get_xyz
    opacity = gaussians.get_opacity.reshape(-1)
    feature_finite = torch.cat([
        torch.isfinite(batch).all(dim=1) for batch in language_features.split(32768)
    ]).to(points.device)
    valid = (torch.isfinite(points).all(dim=1) & feature_finite
             & torch.isfinite(opacity) & (opacity >= args.opacity_threshold))
    if not valid.any():
        raise RuntimeError("No valid Gaussians remain after applying the opacity threshold.")
    with torch.inference_mode():
        tokens = tokenizer(list(NEGATIVE_PROMPTS)).to(device)
        negative_embeddings = F.normalize(clip_model.encode_text(tokens).float(), dim=-1)
    if negative_embeddings.ndim != 2:
        raise ValueError(f"Text encoder must return a 2D embedding tensor, got {tuple(negative_embeddings.shape)}")
    feature_dim = slots.shape[1] if slots is not None else language_features.shape[1]
    if negative_embeddings.shape[1] != feature_dim:
        raise ValueError(
            f"Text embedding dimension {negative_embeddings.shape[-1]} does not match "
            f"Gaussian feature dimension {feature_dim}; use the encoder "
            "that produced the language features"
        )
    feature_colors = build_feature_colors(language_features, valid, basis)
    base_colors = SH2RGB(gaussians.get_features[:, 0]).clamp(0, 1).detach()

    pipeline = PipelineParams.__new__(PipelineParams)
    pipeline.convert_SHs_python = False
    pipeline.compute_cov3D_python = False
    pipeline.debug = False
    pipeline.antialiasing = False
    return {
        "gaussians": gaussians,
        "language_features": language_features if slots is None else None,
        "attention_weights": language_features if slots is not None else None,
        "slots": slots,
        "slot_basis": basis,
        "feature_colors": feature_colors,
        "base_colors": base_colors,
        "valid_mask": valid,
        "clip_model": clip_model,
        "tokenizer": tokenizer,
        "negative_embeddings": negative_embeddings,
        "pipeline": pipeline,
    }


class InteractiveFeatureViewer:
    def __init__(self, args, models, device: str):
        self.args = args
        self.device = device
        self.gaussians = models["gaussians"]
        self.language_features = models["language_features"]
        self.attention_weights = models["attention_weights"]
        self.slots = models["slots"]
        self.slot_basis = models["slot_basis"]
        self.feature_colors = models["feature_colors"]
        self.base_colors = models["base_colors"]
        self.valid_mask = models["valid_mask"]
        self.clip_model = models["clip_model"]
        self.tokenizer = models["tokenizer"]
        self.negative_embeddings = models["negative_embeddings"]
        self.pipeline = models["pipeline"]
        self.background = torch.tensor(args.background_color, dtype=torch.float32, device=device)
        points = self.gaussians.get_xyz.detach()
        finite_points = points[torch.isfinite(points).all(dim=1)]
        center = finite_points.median(dim=0).values.cpu().numpy()
        radius = torch.linalg.vector_norm(finite_points - torch.as_tensor(center, device=device), dim=1)
        radius = float(torch.quantile(radius, 0.95).item())
        self.camera = OrbitCamera(center, radius, args.width, args.height, device)
        self.query_scores = None
        self.selected = None
        self.bounding_box: tuple[torch.Tensor, torch.Tensor] | None = None
        self.current_mode = "RGB"
        self.render_job = None
        self.drag_origin = None
        self.drag_button = 1

        self.root = tk.Tk()
        self.root.title("OpenGaFF Interactive Feature Viewer")
        self.root.geometry(f"{args.width + 440}x{args.height + 210}")
        self.root.minsize(1000, 680)
        self._configure_style()
        self._build_ui()
        self._set_status("Model loaded. Left-drag to orbit, right/middle-drag to pan, and scroll to zoom.")
        self.render_current_view()

    def _configure_style(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        available_fonts = {
            family.lower() for family in self.root.tk.call("font", "families")
        }
        self.font_family = next(
            (
                family
                for family in ("Helvetica", "Arial")
                if family.lower() in available_fonts
            ),
            "Arial",
        )
        self.root.configure(background="#edf1f5")
        style.configure("TFrame", background="#edf1f5")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Search.TFrame", background="#ffffff")
        style.configure(
            "TLabel",
            background="#ffffff",
            foreground="#263445",
            font=(self.font_family, 12),
        )
        style.configure(
            "Muted.TLabel",
            background="#ffffff",
            foreground="#718096",
            font=(self.font_family, 11),
        )
        style.configure(
            "Title.TLabel",
            background="#ffffff",
            foreground="#172b4d",
            font=(self.font_family, 15, "bold"),
        )
        style.configure(
            "Section.TLabel",
            background="#ffffff",
            foreground="#34465a",
            font=(self.font_family, 12, "bold"),
        )
        style.configure(
            "TButton",
            background="#e8eef3",
            foreground="#263445",
            padding=(10, 7),
            borderwidth=0,
            font=(self.font_family, 11, "bold"),
        )
        style.map(
            "TButton",
            background=[("active", "#dce5ed"), ("pressed", "#cedae5")],
        )
        style.configure(
            "Accent.TButton",
            background="#287d72",
            foreground="#ffffff",
            padding=(10, 8),
            borderwidth=0,
            font=(self.font_family, 11, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#216b62"), ("pressed", "#19594f")],
        )
        style.configure(
            "TCombobox",
            fieldbackground="#f7f9fb",
            background="#e8eef3",
            foreground="#263445",
            padding=6,
            arrowcolor="#52677a",
            font=(self.font_family, 12),
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#f7f9fb")],
            selectbackground=[("readonly", "#f7f9fb")],
            selectforeground=[("readonly", "#263445")],
        )
        style.configure(
            "TCheckbutton",
            background="#ffffff",
            foreground="#34465a",
            font=(self.font_family, 11),
            padding=(2, 4),
        )
        style.map("TCheckbutton", background=[("active", "#ffffff")])
        style.configure("TSeparator", background="#e6ebf0")
        style.configure(
            "Search.TEntry",
            fieldbackground="#f7f9fb",
            foreground="#263445",
            padding=(10, 9),
            font=(self.font_family, 13),
        )

    def _build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        body = ttk.Frame(self.root, padding=12)
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            body,
            width=self.args.width,
            height=self.args.height,
            background="#dce3e9",
            highlightthickness=0,
            bd=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._position_search_bar)
        self.canvas.bind("<Double-Button-1>", self._recenter_on_double_click)
        self.canvas.bind("<ButtonPress-1>", lambda event: self._mouse_down(event, 1))
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)
        self.canvas.bind("<ButtonPress-2>", lambda event: self._mouse_down(event, 2))
        self.canvas.bind("<B2-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-2>", self._mouse_up)
        self.canvas.bind("<ButtonPress-3>", lambda event: self._mouse_down(event, 3))
        self.canvas.bind("<B3-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-3>", self._mouse_up)
        self.canvas.bind("<MouseWheel>", self._mouse_wheel)
        self.canvas.bind("<Button-4>", lambda _event: self._zoom(1))
        self.canvas.bind("<Button-5>", lambda _event: self._zoom(-1))

        self.search_bar = ttk.Frame(
            self.canvas, style="Search.TFrame", padding=(10, 8)
        )
        self.search_bar.columnconfigure(0, weight=1)
        self.query_entry = ttk.Entry(self.search_bar, style="Search.TEntry")
        self.query_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.query_entry.bind("<Return>", lambda _event: self.run_query())
        ttk.Button(
            self.search_bar,
            text="Search with Text",
            command=self.run_query,
            style="Accent.TButton",
        ).grid(row=0, column=1, sticky="ew")
        self.search_bar_window = self.canvas.create_window(
            self.args.width // 2,
            self.args.height - 24,
            window=self.search_bar,
            anchor="s",
            width=min(620, self.args.width - 48),
            tags=("search-bar",),
        )

        side = ttk.Frame(body, style="Panel.TFrame", padding=18, width=380)
        self.side_panel = side
        side.grid(row=0, column=1, sticky="ns", padx=(12, 0))
        side.columnconfigure(0, weight=1)
        ttk.Label(side, text="Open Vocabulary 3D Gaussian VIewer", style="Title.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(
            side,
            text="Explore, inspect, and query your scene",
            style="Muted.TLabel",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 16))

        ttk.Label(side, text="VIEW", style="Section.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )
        ttk.Label(side, text="View mode", style="Muted.TLabel").grid(
            row=3, column=0, columnspan=2, sticky="w"
        )
        self.mode_var = tk.StringVar(value=self.current_mode)
        mode_selector = ttk.Combobox(
            side,
            textvariable=self.mode_var,
            values=VIEW_MODES,
            state="readonly",
        )
        mode_selector.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 7))
        mode_selector.bind("<<ComboboxSelected>>", self._change_mode)
        ttk.Button(side, text="Reset view", command=self.reset_camera).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(0, 16)
        )
        self.orbit_center_label = ttk.Label(
            side,
            text="Orbit center (world X, Y, Z):",
            wraplength=350,
            style="Muted.TLabel",
        )
        self.orbit_center_label.grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(0, 10)
        )
        ttk.Separator(side).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=(0, 14)
        )
        ttk.Label(side, text="Match threshold", style="Muted.TLabel").grid(
            row=11, column=0, columnspan=2, sticky="w"
        )
        self.threshold_var = tk.DoubleVar(value=self.args.query_threshold)
        self.threshold_scale = tk.Scale(
            side,
            variable=self.threshold_var,
            from_=0.05,
            to=0.95,
            resolution=0.01,
            orient="horizontal",
            command=self._threshold_changed,
            background="#ffffff",
            foreground="#52677a",
            troughcolor="#dce8e5",
            activebackground="#287d72",
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
            font=(self.font_family, 10),
        )
        self.threshold_scale.grid(
            row=12, column=0, columnspan=2, sticky="ew", pady=(0, 8)
        )
        ttk.Label(side, text="Bounding-box point range", style="Muted.TLabel").grid(
            row=13, column=0, sticky="w"
        )
        self.bbox_coverage_var = tk.DoubleVar(value=90)
        self.bbox_coverage_label = ttk.Label(side, text="90%", style="Muted.TLabel")
        self.bbox_coverage_label.grid(row=13, column=1, sticky="e")
        self.bbox_coverage_scale = tk.Scale(
            side,
            variable=self.bbox_coverage_var,
            from_=50,
            to=100,
            resolution=1,
            orient="horizontal",
            command=self._bbox_coverage_changed,
            background="#ffffff",
            foreground="#52677a",
            troughcolor="#dce8e5",
            activebackground="#287d72",
            highlightthickness=0,
            bd=0,
            sliderrelief="flat",
            font=(self.font_family, 10),
        )
        self.bbox_coverage_scale.grid(
            row=14, column=0, columnspan=2, sticky="ew", pady=(0, 6)
        )
        self.selected_only_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            side,
            text="Show selected Gaussians only",
            variable=self.selected_only_var,
            command=self._selected_only_changed,
        ).grid(row=15, column=0, columnspan=2, sticky="w", pady=(0, 2))
        ttk.Label(side, text="Selected-only coordinate origin", style="Muted.TLabel").grid(
            row=16, column=0, columnspan=2, sticky="w", pady=(0, 4)
        )
        self.selected_origin_var = tk.StringVar(value="Local (box center)")
        self.selected_origin_selector = ttk.Combobox(
            side,
            textvariable=self.selected_origin_var,
            values=("Local (box center)", "Global (0, 0, 0)"),
            state="disabled",
            width=22,
        )
        self.selected_origin_selector.grid(
            row=17, column=0, columnspan=2, sticky="ew", pady=(0, 6)
        )
        self.selected_origin_selector.bind(
            "<<ComboboxSelected>>", self._selected_origin_changed
        )
        self.show_boxes_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            side,
            text="Show bounding boxes",
            variable=self.show_boxes_var,
            command=self._schedule_render,
        ).grid(row=18, column=0, columnspan=2, sticky="w", pady=(0, 7))
        ttk.Button(side, text="Clear query / restore RGB", command=self.clear_query).grid(
            row=19, column=0, columnspan=2, sticky="ew", pady=(0, 10)
        )
        ttk.Separator(side).grid(
            row=20, column=0, columnspan=2, sticky="ew", pady=(0, 10)
        )
        self.result_label = ttk.Label(side, text="No query run", wraplength=350)
        self.result_label.grid(row=21, column=0, columnspan=2, sticky="nw")
        self.bbox_label = ttk.Label(side, text="", wraplength=350, justify="left")
        self.bbox_label.grid(row=22, column=0, columnspan=2, sticky="nw", pady=(8, 0))
        self.status = ttk.Label(
            side, text="", wraplength=350, justify="left", style="Muted.TLabel"
        )
        self.status.grid(row=23, column=0, columnspan=2, sticky="sw", pady=(10, 0))
        self._build_extension_controls(side)

    def _build_extension_controls(self, side):
        pass

    def _draw_extension_overlay(self, image: np.ndarray, camera: SimpleNamespace):
        return image

    def _position_search_bar(self, event):
        if not hasattr(self, "search_bar_window"):
            return
        width = min(620, max(320, event.width - 40))
        self.canvas.coords(
            self.search_bar_window,
            event.width // 2,
            event.height - 24,
        )
        self.canvas.itemconfigure(self.search_bar_window, width=width)

    def _set_status(self, text: str):
        self.status.configure(text=text)

    def _update_orbit_center_display(self):
        center = self.camera.center
        self.orbit_center_label.configure(
            text=(
                "Orbit center (world X, Y, Z): "
                f"({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})"
            )
        )

    def _mouse_down(self, event, button: int):
        self.drag_origin = (event.x, event.y)
        self.drag_button = button

    def _mouse_move(self, event):
        if self.drag_origin is None:
            return
        dx = event.x - self.drag_origin[0]
        dy = event.y - self.drag_origin[1]
        self.drag_origin = (event.x, event.y)
        if self.drag_button == 1:
            self.camera.orbit(dx, dy)
        else:
            self.camera.pan(dx, dy)
        self._schedule_render()

    def _mouse_up(self, _event):
        self.drag_origin = None

    def _recenter_on_double_click(self, event):
        camera = self.camera.matrices()
        candidates = self.valid_mask
        if self.selected_only_var.get() and self.selected is not None:
            candidates = candidates & self.selected
        point_index = pick_projected_point(
            self.gaussians.get_xyz.detach(),
            candidates,
            camera,
            (event.x, event.y),
        )
        if point_index is None:
            self._set_status("No Gaussian center found near the double-click.")
            return
        point = self.gaussians.get_xyz[point_index].detach().cpu().numpy()
        self.camera.center = point.astype(np.float64, copy=True)
        self._set_status(f"Orbit center set to Gaussian {point_index}.")
        self._schedule_render()

    def _selected_only_changed(self):
        selected_only = self.selected_only_var.get()
        self.selected_origin_selector.configure(
            state="readonly" if selected_only else "disabled"
        )
        if selected_only:
            self._apply_selected_only_origin()
        self._schedule_render()

    def _selected_origin_changed(self, _event=None):
        if self.selected_only_var.get():
            self._apply_selected_only_origin()
            self._schedule_render()

    def _apply_selected_only_origin(self):
        if self.selected_origin_var.get() == "Global (0, 0, 0)":
            self.camera.center = np.zeros(3, dtype=np.float64)
            self._set_status("Showing selected Gaussians; orbit center set to the global origin.")
            return
        if self.bounding_box is not None:
            minimum, maximum = self.bounding_box
            center = ((minimum + maximum) * 0.5).detach().cpu().numpy()
            self.camera.center = center.astype(np.float64, copy=True)
            self._set_status("Showing selected Gaussians; orbit center set to the bounding-box center.")

    def _mouse_wheel(self, event):
        self._zoom(1 if event.delta > 0 else -1)

    def _zoom(self, steps: float):
        self.camera.zoom(steps)
        self._schedule_render()

    def _schedule_render(self, *_args):
        if self.render_job is not None:
            self.root.after_cancel(self.render_job)
        self.render_job = self.root.after(35, self.render_current_view)

    def _change_mode(self, _event=None):
        self.current_mode = self.mode_var.get()
        if self.current_mode == "Query" and self.query_scores is None:
            self._set_status("Enter a query in the search bar and click Search with Text.")
        else:
            self._set_status(f"View mode: {self.current_mode}")
        self.render_current_view()

    def _threshold_changed(self, _value):
        if self.query_scores is not None:
            self._update_selection()
            self._schedule_render()

    def _bbox_coverage_changed(self, value):
        coverage_percent = int(round(float(value)))
        self.bbox_coverage_label.configure(text=f"{coverage_percent}%")
        if self.selected is not None:
            self._update_bounding_box()
            self._schedule_render()

    def _update_selection(self):
        threshold = float(self.threshold_var.get())
        self.selected = (self.query_scores >= threshold) & self.valid_mask
        selected_count = int(self.selected.sum().item())
        total_count = int(self.valid_mask.sum().item())
        self.result_label.configure(
            text=f"Query: {self.last_query}\nThreshold: {threshold:.2f}\n"
            f"Selected: {selected_count:,} / {total_count:,} Gaussians"
        )
        self._update_bounding_box()

    def _update_bounding_box(self):
        self.bounding_box = None
        selected_count = int(self.selected.sum().item())
        if selected_count == 0:
            self.bbox_label.configure(text="Bounding box: no Gaussians selected.")
            return

        points = self.gaussians.get_xyz.detach()[self.selected]
        coverage = float(self.bbox_coverage_var.get()) / 100
        minimum, maximum, excluded_count = robust_bounding_box(points, coverage)
        self.bounding_box = (minimum, maximum)
        bounds = "\n".join(
            f"{axis}: {low:.3f} to {high:.3f}"
            for axis, low, high in zip(
                ("X", "Y", "Z"),
                minimum.cpu().tolist(),
                maximum.cpu().tolist(),
            )
        )
        box_center = (minimum + maximum) * 0.5
        self.bbox_label.configure(
            text=(
                f"Bounding box (world coordinates; nearest {coverage:.0%} by distance from median)\n"
                f"{bounds}\n"
                f"Center: ({box_center[0]:.3f}, {box_center[1]:.3f}, {box_center[2]:.3f})\n"
                f"Points used: {selected_count - excluded_count:,}; "
                f"outliers excluded: {excluded_count:,}"
            )
        )

    def run_query(self):
        query = self.query_entry.get().strip()
        if not query:
            messagebox.showwarning("Missing query", "Enter a text description to search for.")
            return
        self._set_status(f"Computing semantic similarity with {self.args.encoder}...")
        self.root.update_idletasks()
        try:
            with torch.inference_mode():
                tokens = self.tokenizer([query]).to(self.device)
                positive_embedding = self.clip_model.encode_text(tokens).float()
                if self.slots is None:
                    self.query_scores = score_query(
                        self.language_features, positive_embedding, self.negative_embeddings,
                    )
                else:
                    self.query_scores = score_slot_query(
                        self.attention_weights, self.slots, self.slot_basis,
                        positive_embedding, self.negative_embeddings,
                    )
            self.last_query = query
            self.current_mode = "Query"
            self.mode_var.set("Query")
            self._update_selection()
            self._set_status("Selected Gaussians blend their RGB colors with red; unselected colors are at 70% brightness.")
            self.render_current_view()
        except Exception as exc:
            self._set_status(f"Query failed: {exc}")
            messagebox.showerror("Query failed", str(exc))

    def clear_query(self):
        self.query_scores = None
        self.selected = None
        self.bounding_box = None
        self.current_mode = "RGB"
        self.mode_var.set("RGB")
        self.selected_only_var.set(False)
        self.show_boxes_var.set(True)
        self.result_label.configure(text="No query run")
        self.bbox_label.configure(text="")
        self._set_status("Query cleared. Restored RGB rendering.")
        self.render_current_view()

    def reset_camera(self):
        points = self.gaussians.get_xyz.detach()
        finite = points[torch.isfinite(points).all(dim=1)]
        center = finite.median(dim=0).values.cpu().numpy()
        radius = float(torch.quantile(torch.linalg.vector_norm(finite - torch.as_tensor(center, device=self.device), dim=1), 0.95).item())
        self.camera = OrbitCamera(center, radius, self.args.width, self.args.height, self.device)
        self._schedule_render()

    def _get_override_colors(self):
        if self.current_mode == "Language features":
            return self.feature_colors
        if self.current_mode != "Query" or self.query_scores is None or self.selected is None:
            return None
        if self.selected_only_var.get():
            return None

        with torch.inference_mode():
            highlight = self.base_colors * 0.5 + self.base_colors.new_tensor(
                (1.0, 0.0, 0.0)
            ) * 0.5
            dimmed = self.base_colors * 0.7
            return torch.where(self.selected[:, None], highlight, dimmed)

    def _depth_image(self, depth: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
        depth = depth.squeeze().float()
        alpha = alpha.squeeze() > 0.01
        valid = alpha & torch.isfinite(depth) & (depth > 0)
        if not valid.any():
            return np.zeros((self.args.height, self.args.width, 3), dtype=np.uint8)
        low = torch.quantile(depth[valid], 0.02)
        high = torch.quantile(depth[valid], 0.98)
        normalized = ((depth - low) / (high - low).clamp_min(1e-6)).clamp(0, 1)
        normalized = torch.where(valid, normalized, torch.zeros_like(normalized))
        depth_rgb = (plt_colormap(normalized.cpu().numpy()) * 255).astype(np.uint8)
        depth_rgb[~valid.cpu().numpy()] = 0
        return depth_rgb

    def _normal_image(
        self, normal: torch.Tensor, alpha: torch.Tensor
    ) -> np.ndarray:
        if normal.ndim == 4 and normal.shape[0] == 1:
            normal = normal.squeeze(0)
        if normal.ndim != 3:
            raise ValueError(f"Expected a 3D normal map, got {tuple(normal.shape)}")
        if normal.shape[-1] != 3 and normal.shape[0] == 3:
            normal = normal.permute(1, 2, 0)
        if normal.shape[-1] != 3:
            raise ValueError(f"Expected three normal channels, got {tuple(normal.shape)}")

        normal = normal.float()
        magnitude = torch.linalg.vector_norm(normal, dim=-1)
        valid = (
            (alpha.squeeze() > 0.01)
            & torch.isfinite(normal).all(dim=-1)
            & (magnitude > 1e-6)
        )
        normal = F.normalize(torch.nan_to_num(normal), dim=-1, eps=1e-6)
        normal_rgb = ((normal * 0.5 + 0.5).clamp(0, 1).cpu().numpy() * 255).astype(
            np.uint8
        )
        normal_rgb[~valid.cpu().numpy()] = 0
        return normal_rgb

    def render_current_view(self):
        self.render_job = None
        self._update_orbit_center_display()
        camera = self.camera.matrices()
        override_color = self._get_override_colors()
        original_opacity = self.gaussians._opacity
        only_selected = (
            self.current_mode == "Query"
            and self.selected_only_var.get()
            and self.selected is not None
        )
        try:
            if only_selected:
                self.gaussians._opacity = torch.where(
                    self.selected[:, None],
                    original_opacity,
                    torch.full_like(original_opacity, -20.0),
                )
            with torch.inference_mode():
                output = render(
                    camera,
                    self.gaussians,
                    self.pipeline,
                    self.background,
                    override_color=override_color,
                    render_mode="RGB+ED",
                )
        except Exception as exc:
            self._set_status(f"Render failed: {exc}")
            return
        finally:
            self.gaussians._opacity = original_opacity

        if self.current_mode == "Depth":
            rgb = self._depth_image(output["depth"], output["alpha"])
        elif self.current_mode == "Normal":
            normal = output.get("normals")
            if normal is None:
                normal, _ = depth_to_normal(
                    camera, output["depth"], world_frame=True
                )
            rgb = self._normal_image(normal, output["alpha"])
        else:
            rgb = (
                output["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
            ).astype(np.uint8)
        if (
            self.current_mode == "Query"
            and self.show_boxes_var.get()
            and self.bounding_box is not None
        ):
            rgb = draw_bounding_boxes(rgb, camera, self.bounding_box)
        rgb = self._draw_extension_overlay(rgb, camera)
        self.rendered = rgb
        self.depth = output["depth"].detach()
        self.alpha = output["alpha"].detach()
        self.view_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("rendered-image")
        self.canvas.create_image(
            0, 0, anchor="nw", image=self.view_photo, tags=("rendered-image",)
        )
        self.canvas.tag_raise("search-bar")

    def run(self):
        self.root.mainloop()


def plt_colormap(values: np.ndarray) -> np.ndarray:
    import matplotlib

    return matplotlib.colormaps["viridis"](values)[..., :3]


def parse_args(description="Interactive OpenGaFF viewer with text-query highlighting."):
    parser = argparse.ArgumentParser(
        description=description
    )
    parser.add_argument("--mode", choices=("per-scene", "feed-forward"), default="per-scene")
    parser.add_argument("--gaussian-checkpoint", help="Per-scene or feed-forward Gaussian checkpoint")
    parser.add_argument("--attention-checkpoint", help="Directory containing per-scene attn_module.pth")
    parser.add_argument("--language-feature-checkpoint", help="Separate feed-forward per-Gaussian feature tensor")
    parser.add_argument("--siglip-model", default=SIGLIP_MODEL, help="SigLIP2 model ID or local model directory")
    parser.add_argument(
        "--encoder",
        type=str.lower,
        choices=("clip", "siglip", "fastclip"),
        help="Text encoder (default: clip for per-scene, siglip for feed-forward).",
    )
    parser.add_argument(
        "--encoder-checkpoint",
        default="",
        help="CLIP weights file or SigLIP model ID/local directory; required for fastclip.",
    )
    parser.add_argument("--mlp-checkpoint", default="", help="Optional directory containing mlp.pth")
    parser.add_argument("--opacity-threshold", type=float, default=0.05)
    parser.add_argument("--query-threshold", type=float, default=0.5)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--background", choices=("white", "black"), default="white")
    args = parser.parse_args()
    if args.mode == "per-scene" and not (args.gaussian_checkpoint and args.attention_checkpoint):
        parser.error("per-scene mode requires --gaussian-checkpoint and --attention-checkpoint")
    if args.mode == "feed-forward":
        if not args.gaussian_checkpoint:
            parser.error("feed-forward mode requires --gaussian-checkpoint")
    elif args.language_feature_checkpoint:
        parser.error("--language-feature-checkpoint is only used in feed-forward mode")
    if args.encoder is None:
        args.encoder = "siglip" if args.mode == "feed-forward" else "clip"
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The OpenGaFF gsplat renderer currently requires CUDA. "
            "Run this application on a machine with a supported NVIDIA GPU."
        )
    device = "cuda:0"
    args.background_color = (1, 1, 1) if args.background == "white" else (0, 0, 0)
    models = load_models(args, device)
    viewer = InteractiveFeatureViewer(args, models, device)
    viewer.run()


if __name__ == "__main__":
    main()
