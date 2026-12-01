#!/usr/bin/env python3
"""Run Chorus and save a train_abs-style checkpoint with one feature tensor."""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


ROOT = Path(__file__).resolve().parents[1]
CHORUS_ROOT = ROOT / "thirdparty" / "Chorus"
FEATURE_DIM = 1152


def resolve_input(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        ply = path / "point_cloud.ply"
        path = ply if ply.is_file() else path / "gaussians.pth"
    if not path.is_file() or path.suffix.lower() not in (".ply", ".pth"):
        raise FileNotFoundError(f"Expected a 3DGS PLY or checkpoint: {path}")
    return path


def read_ply(path):
    vertex = PlyData.read(str(path))["vertex"].data
    names = vertex.dtype.names or ()

    def columns(prefix, count=None):
        fields = sorted((name for name in names if name.startswith(prefix)),
                        key=lambda name: int(name[len(prefix):]))
        if fields != [f"{prefix}{i}" for i in range(len(fields))]:
            raise ValueError(f"Non-consecutive {prefix} properties in {path}")
        if count is not None and len(fields) != count:
            raise ValueError(f"Expected {count} {prefix} properties in {path}")
        if not fields:
            return torch.empty((len(vertex), 0), dtype=torch.float32)
        return torch.from_numpy(np.stack([vertex[name] for name in fields], axis=1).copy()).float()

    if not all(name in names for name in ("x", "y", "z", "opacity")):
        raise ValueError(f"Missing Gaussian position or opacity in {path}")
    xyz = torch.from_numpy(np.stack([vertex[name] for name in ("x", "y", "z")], axis=1).copy()).float()
    dc = columns("f_dc_", 3).reshape(-1, 3, 1).transpose(1, 2).contiguous()
    rest = columns("f_rest_")
    if rest.shape[1] % 3:
        raise ValueError(f"Invalid spherical harmonics in {path}")
    coefficients = rest.shape[1] // 3 + 1
    degree = math.isqrt(coefficients) - 1
    if (degree + 1) ** 2 != coefficients:
        raise ValueError(f"Invalid spherical harmonics in {path}")
    rest = rest.reshape(len(vertex), 3, coefficients - 1).transpose(1, 2).contiguous()
    opacity = torch.from_numpy(np.asarray(vertex["opacity"]).copy()).float().reshape(-1, 1)
    params = (degree, xyz, dc, rest, columns("scale_", 3), columns("rot_", 4), opacity,
              None, None, None, None, None, None, None, None, None)
    return params, None


def read_checkpoint(path, feature=False):
    value = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"Invalid Gaussian checkpoint: {path}")
    params, iteration = value
    expected = 17 if feature else 16
    if not isinstance(params, (tuple, list)) or len(params) != expected:
        raise ValueError(f"Expected {expected} Gaussian checkpoint fields: {path}")
    return tuple(params), iteration


def validate_gaussians(params):
    if not isinstance(params[1], torch.Tensor) or params[1].ndim != 2 or params[1].shape[1] != 3:
        raise ValueError("Gaussian positions must have shape (N, 3)")
    count = params[1].shape[0]
    if count == 0:
        raise ValueError("Gaussian input is empty")
    for index, shape in ((2, (count, 1, 3)), (4, (count, 3)), (5, (count, 4)), (6, (count, 1))):
        if not isinstance(params[index], torch.Tensor) or tuple(params[index].shape) != shape:
            raise ValueError(f"Invalid Gaussian parameter at checkpoint index {index}")
    rest = params[3]
    if not isinstance(rest, torch.Tensor) or rest.ndim != 3 or rest.shape[0] != count or rest.shape[2] != 3:
        raise ValueError("Invalid Gaussian spherical harmonics")
    coefficients = rest.shape[1] + 1
    if math.isqrt(coefficients) ** 2 != coefficients:
        raise ValueError("Invalid spherical harmonic coefficient count")
    return count


def write_ply(path, params):
    count = validate_gaussians(params)
    xyz = params[1].detach().cpu().numpy()
    dc = params[2].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    rest = params[3].detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    arrays = [xyz, np.zeros_like(xyz), dc, rest]
    arrays.extend(params[i].detach().cpu().numpy() for i in (6, 4, 5))
    names = (["x", "y", "z", "nx", "ny", "nz"]
             + [f"f_dc_{i}" for i in range(dc.shape[1])]
             + [f"f_rest_{i}" for i in range(rest.shape[1])]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    vertices = np.empty(count, dtype=[(name, "f4") for name in names])
    for name, column in zip(names, np.concatenate(arrays, axis=1).T):
        vertices[name] = column
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))


def validate_features(features, count):
    if not isinstance(features, torch.Tensor) or tuple(features.shape) != (count, FEATURE_DIM):
        raise ValueError(f"Expected feature tensor of shape ({count}, {FEATURE_DIM})")
    if not features.is_floating_point():
        raise ValueError("SigLIP features must be floating point")
    for batch in features.split(16384):
        if not torch.isfinite(batch).all():
            raise ValueError("SigLIP features contain non-finite values")


def run_inference(input_path, output_path, chorus_python, checkpoint=None, block_size=8):
    source = resolve_input(input_path)
    output = Path(output_path).expanduser().resolve()
    if output == source:
        raise ValueError("Output must not overwrite the input checkpoint")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if block_size < 1:
        raise ValueError("Block count must be positive")
    params, iteration = read_ply(source) if source.suffix.lower() == ".ply" else read_checkpoint(source)
    count = validate_gaussians(params)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chorus-", dir=output.parent) as temp:
        temp = Path(temp)
        ply = source
        if source.suffix.lower() == ".pth":
            ply = temp / "input.ply"
            write_ply(ply, params)
        command = [str(chorus_python), str(CHORUS_ROOT / "run_block.py"),
                   "--input-root", str(ply), "--output-dir", str(temp),
                   "--scene-name", "gaussians", "--block-size", str(block_size),
                   "--disable-outlier-filter"]
        if checkpoint:
            command.extend(("--checkpoint", str(checkpoint)))
        subprocess.run(command, cwd=CHORUS_ROOT, check=True)
        feature_path = temp / "gaussians_lang_feat.pt"
        if (temp / "gaussians_lang_feat_index.npy").exists():
            raise ValueError("Chorus filtered input points; features cannot be aligned to all Gaussians")
        features = torch.load(feature_path, map_location="cpu", weights_only=True, mmap=True)
        validate_features(features, count)
        temporary_output = temp / "result.pth"
        torch.save((params + (features,), iteration), temporary_output)
        os.link(temporary_output, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="3DGS PLY, PTH, or checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="Output augmented PTH file")
    parser.add_argument("--chorus-python", default=sys.executable, help="Python in the Chorus environment")
    parser.add_argument("--checkpoint", help="Chorus checkpoint path or model identifier")
    parser.add_argument("--block-size", type=int, default=8, help="Number of Chorus spatial blocks")
    args = parser.parse_args()
    output = run_inference(args.input, args.output, args.chorus_python, args.checkpoint, args.block_size)
    print(f"Saved feed-forward checkpoint: {output}")


if __name__ == "__main__":
    main()
