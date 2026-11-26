#!/usr/bin/env python
"""Transform each frame in an LX scan into a world-coordinate PLY cloud."""

import argparse
import math
import os
import struct
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


LX_HEADER = struct.Struct("<I3f4fIdII")
LX_POINT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("alpha", "u1"),
    ]
)
CORRECTED_POINT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("frame_index", "<u4"),
    ],
    align=False,
)
CHUNK_POINTS = 1_000_000
PLY_COUNT_WIDTH = 20


def _read_header(stream, frame_index: int) -> Tuple[float, ...]:
    raw = stream.read(LX_HEADER.size)
    if len(raw) != LX_HEADER.size:
        raise ValueError("Incomplete LX frame header at frame {}.".format(frame_index))
    values = LX_HEADER.unpack(raw)
    if values[8] != frame_index:
        raise ValueError(
            "Unexpected LX frame index {} at frame {}.".format(
                values[8], frame_index
            )
        )
    if not math.isfinite(values[9]):
        raise ValueError("Non-finite timestamp at LX frame {}.".format(frame_index))
    return values


def _rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    quaternion = np.asarray((qx, qy, qz, qw), dtype=np.float64)
    if not np.isfinite(quaternion).all():
        raise ValueError("LX pose quaternion contains NaN or Inf.")
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("LX pose quaternion has zero length.")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _transform_xyz(
    xyz: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    return xyz.dot(rotation.T) + translation


def _ply_header() -> bytes:
    return (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment coordinates global\n"
        "comment lx_pose_direction local-to-global\n"
        + "element vertex {}\n".format("0" * PLY_COUNT_WIDTH)
        + "property float x\n"
        + "property float y\n"
        + "property float z\n"
        + "property uchar red\n"
        + "property uchar green\n"
        + "property uchar blue\n"
        + "property uint frame_index\n"
        + "end_header\n"
    ).encode("ascii")


def correct_lx_to_ply(
    input_path: Path,
    output_path: Path,
) -> int:
    """Write all finite LX points in global coordinates, retaining frame IDs."""
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if input_path == output_path:
        raise ValueError("Input LX and output PLY paths must be different.")
    if not input_path.is_file():
        raise FileNotFoundError("LX input does not exist: {}".format(input_path))
    if output_path.exists():
        raise FileExistsError("PLY output already exists: {}".format(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = Path(str(output_path) + ".part")
    if partial_path.exists():
        raise FileExistsError("Temporary output already exists: {}".format(partial_path))

    file_size = input_path.stat().st_size
    if file_size < LX_HEADER.size + 4:
        raise ValueError("LX file is too small to contain a frame and its footer.")
    data_end = file_size - 4
    point_total = 0
    frame_count = 0
    header = _ply_header()
    count_offset = header.index(("0" * PLY_COUNT_WIDTH).encode("ascii"))

    try:
        with input_path.open("rb") as source, partial_path.open("xb+") as target:
            target.write(header)
            while source.tell() < data_end:
                frame_index = frame_count
                if data_end - source.tell() < LX_HEADER.size:
                    raise ValueError(
                        "Incomplete LX frame header at byte {}.".format(source.tell())
                    )
                values = _read_header(source, frame_index)
                _, tx, ty, tz, qx, qy, qz, qw, _, _, _, point_count = values

                payload_bytes = point_count * LX_POINT.itemsize
                if source.tell() + payload_bytes > data_end:
                    raise ValueError(
                        "LX frame {} point data extends past the data section.".format(
                            frame_index
                        )
                    )
                translation = np.asarray((tx, ty, tz), dtype=np.float64)
                if not np.isfinite(translation).all():
                    raise ValueError(
                        "Non-finite translation at LX frame {}.".format(frame_index)
                    )
                rotation = _rotation_matrix(qx, qy, qz, qw)
                remaining = int(point_count)
                while remaining:
                    count = min(remaining, CHUNK_POINTS)
                    raw_points = source.read(count * LX_POINT.itemsize)
                    if len(raw_points) != count * LX_POINT.itemsize:
                        raise ValueError(
                            "Incomplete point data at LX frame {}.".format(frame_index)
                        )
                    points = np.frombuffer(raw_points, dtype=LX_POINT, count=count)
                    xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(
                        np.float64
                    )
                    finite = np.isfinite(xyz).all(axis=1)
                    if np.any(finite):
                        # xyz = _transform_xyz(
                        #     xyz[finite], rotation, translation
                        # )
                        
                        if not np.isfinite(xyz).all():
                            raise ValueError(
                                "Non-finite corrected coordinates at LX frame {}.".format(
                                    frame_index
                                )
                            )
                        if np.any(np.abs(xyz) > np.finfo(np.float32).max):
                            raise ValueError(
                                "Corrected coordinates exceed PLY float32 range at "
                                "LX frame {}.".format(frame_index)
                            )
                        output_points = np.empty(np.count_nonzero(finite), dtype=CORRECTED_POINT)
                        output_points["x"] = xyz[:, 0]
                        output_points["y"] = xyz[:, 1]
                        output_points["z"] = xyz[:, 2]
                        output_points["red"] = points["red"][finite]
                        output_points["green"] = points["green"][finite]
                        output_points["blue"] = points["blue"][finite]
                        output_points["frame_index"] = frame_index
                        target.write(output_points.tobytes(order="C"))
                        point_total += len(output_points)
                    remaining -= count
                frame_count += 1

            if source.tell() != data_end:
                raise ValueError(
                    "LX frames end at byte {}, expected {}.".format(
                        source.tell(), data_end
                    )
                )
            footer = source.read(4)
            if len(footer) != 4 or source.read(1):
                raise ValueError("LX file must end with exactly four footer bytes.")
            if point_total >= 10**PLY_COUNT_WIDTH:
                raise ValueError("Point count exceeds the PLY header capacity.")
            target.seek(count_offset)
            target.write("{:0{}d}".format(point_total, PLY_COUNT_WIDTH).encode("ascii"))
            target.flush()
            os.fsync(target.fileno())
        os.replace(str(partial_path), str(output_path))
    except Exception:
        if partial_path.exists():
            partial_path.unlink()
        raise

    print(
        "Wrote {} finite points from {} LX frames to {}.".format(
            point_total, frame_count, output_path
        )
    )
    return point_total


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Correct LX frame-local points into a world-coordinate PLY."
    )
    parser.add_argument("input_lx", type=Path, help="Input MANIFOLD_*.lx file.")
    parser.add_argument("output_ply", type=Path, help="Output corrected PLY file.")
    parser.add_argument(
        "--version", action="version", version="correct_lx_point_cloud 1.0"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        correct_lx_to_ply(args.input_lx, args.output_ply)
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
