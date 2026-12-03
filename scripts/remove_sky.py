#!/usr/bin/env python3
"""Export a Gaussian checkpoint without points outside its saved sky boundary."""

import argparse
import numbers
import shutil
import sys
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.feed_forward import validate_gaussians, write_ply
from utils.sky_utils import load_sky_bounds, save_sky_bounds


GAUSSIAN_GROUPS = {
    "xyz": 1, "f_dc": 2, "f_rest": 3, "scaling": 4, "rotation": 5, "opacity": 6,
}
SIDECARS = ("mlp.pth", "attn_module.pth", "viewer_config.json",
            "light_refinement.pth", "camera_poses.pth", "gt_depth_calibration.pth")


def filter_optimizer(optimizer, params, keep):
    if optimizer is None or optimizer == {}:
        return optimizer
    if not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict) \
            or not isinstance(optimizer.get("param_groups"), list):
        raise ValueError("Invalid Gaussian optimizer state")
    states = optimizer["state"].copy()
    seen = set()
    seen_names = set()
    for group in optimizer["param_groups"]:
        if not isinstance(group, dict):
            raise ValueError("Invalid Gaussian optimizer group")
        name = group.get("name")
        ids = group.get("params")
        if name not in GAUSSIAN_GROUPS or not isinstance(ids, list) or len(ids) != 1:
            raise ValueError(f"Unsupported Gaussian optimizer group: {name}")
        param_id = ids[0]
        if param_id in seen or name in seen_names:
            raise ValueError("Duplicate Gaussian optimizer parameter")
        seen.add(param_id)
        seen_names.add(name)
        if param_id not in states:
            continue
        state = states[param_id]
        if not isinstance(state, dict):
            raise ValueError(f"Invalid optimizer state for {name}")
        filtered = state.copy()
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                if value is not None and not isinstance(value, (numbers.Number, str)):
                    raise ValueError(f"Unsupported optimizer state value for {name}.{key}")
                continue
            if value.ndim == 0:
                continue
            if key == "step" and value.numel() == 1:
                continue
            if value.shape != params[GAUSSIAN_GROUPS[name]].shape:
                raise ValueError(f"Unsupported optimizer state shape for {name}.{key}: {tuple(value.shape)}")
            filtered[key] = value[keep]
        states[param_id] = filtered
    if set(states) - seen:
        raise ValueError("Optimizer contains state for unknown parameters")
    result = optimizer.copy()
    result["state"] = states
    return result


def filter_checkpoint(params, bounds):
    if not isinstance(params, (tuple, list)) or len(params) not in (16, 17):
        raise ValueError("Expected a 16-field Gaussian checkpoint or a 17-field feature checkpoint")
    count = validate_gaussians(params)
    points = params[1].detach()
    if not torch.isfinite(points).all():
        raise ValueError("Cannot remove sky Gaussians with non-finite positions")
    center = torch.as_tensor(bounds["center"], dtype=points.dtype, device=points.device)
    keep = torch.linalg.vector_norm(points - center, dim=1) <= bounds["radius"]
    retained = int(keep.sum().item())
    if retained == 0:
        raise ValueError("Sky boundary would remove all Gaussians")

    result = list(params)
    for index in (*range(1, 14), *([16] if len(params) == 17 else [])):
        value = params[index]
        if value is None and 7 <= index <= 13:
            continue
        if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] != count:
            raise ValueError(f"Invalid per-Gaussian checkpoint field at index {index}")
        filtered = value.detach()[keep]
        if isinstance(value, torch.nn.Parameter):
            filtered = torch.nn.Parameter(filtered, requires_grad=value.requires_grad)
        elif value.requires_grad:
            filtered.requires_grad_(True)
        result[index] = filtered
    result[14] = filter_optimizer(params[14], params, keep)
    return tuple(result), count - retained


def remove_sky(input_path, output_dir, bounds_path=None):
    source = Path(input_path).expanduser().resolve()
    if source.is_dir():
        source = source / "gaussians.pth"
    if not source.is_file():
        raise FileNotFoundError(f"Gaussian checkpoint not found: {source}")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")

    bounds_location = Path(bounds_path).expanduser().resolve() if bounds_path else source.parent
    if bounds_location.is_file():
        if bounds_location.name != "sky_bounds.json":
            raise ValueError("Boundary file must be named sky_bounds.json")
        bounds_location = bounds_location.parent
    bounds = load_sky_bounds(bounds_location, True)
    if bounds is None:
        raise ValueError("Checkpoint does not contain a sky boundary")
    value = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"Invalid Gaussian checkpoint: {source}")
    params, iteration = value
    filtered, removed = filter_checkpoint(params, bounds)

    for name in ("lang_feat.pth", "lang_feat.pt", "gaussians_lang_feat.pth", "gaussians_lang_feat.pt"):
        if (source.parent / name).is_file():
            warnings.warn("Separate language features are not filtered or copied; they must be realigned")
            break
    output.mkdir(parents=True, exist_ok=False)
    torch.save((filtered, iteration), output / "gaussians.pth")
    write_ply(output / "point_cloud.ply", filtered)
    save_sky_bounds(output, bounds)
    for name in SIDECARS:
        path = source.parent / name
        if path.is_file():
            shutil.copy2(path, output / name)
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Gaussian checkpoint file or directory containing gaussians.pth")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--bounds", type=Path,
                        help="sky_bounds.json or its directory (default: input checkpoint directory)")
    args = parser.parse_args()
    removed = remove_sky(args.input, args.output, args.bounds)
    print(f"Removed {removed} Gaussians; saved checkpoint and PLY to {args.output}")


if __name__ == "__main__":
    main()
