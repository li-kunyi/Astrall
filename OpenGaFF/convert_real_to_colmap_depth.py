#!/usr/bin/env python
"""Convert Pocket2 camera videos/images and MANIFOLD LX scans to COLMAP text files."""

import argparse
import math
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


LX_HEADER = struct.Struct("<I7fIdII")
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
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".mov"}


@dataclass
class CameraCalibration:
    width: int
    height: int
    camera_to_lidar: np.ndarray
    camera_matrix: np.ndarray
    distortion: np.ndarray
    imu_from_lidar: Optional[np.ndarray] = None
    camera_to_lidar_source: Optional[Path] = None


@dataclass
class LidarFrame:
    offset: int
    point_count: int
    timestamp: float


@dataclass
class SelectedMedia:
    kind: str
    paths: List[Path]


@dataclass
class SelectedLidarFrame:
    xyz: np.ndarray
    rgb: np.ndarray


@dataclass
class ImagePose:
    timestamp: float
    world_from_imu: np.ndarray


def _float_fields(block: str) -> dict:
    fields = {}
    for name, value in re.findall(
        r"(?m)^\s*([A-Za-z]\w*)\s*:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        block,
    ):
        fields[name] = float(value)
    return fields


def load_calibration(dataset_dir: Path, sequence: int) -> Tuple[CameraCalibration, Path]:
    image_dir = dataset_dir / "image"
    calibration_path = image_dir / "cam_in_ex.txt"
    if not calibration_path.is_file():
        raise FileNotFoundError(
            "Camera calibration not found: {}.".format(calibration_path)
        )

    text = calibration_path.read_text(encoding="utf-8", errors="replace")
    camera_to_lidar_source = dataset_dir / "calib_online_final.yaml"
    if not camera_to_lidar_source.is_file():
        raise FileNotFoundError(
            "Camera-to-lidar calibration not found: {}.".format(
                camera_to_lidar_source
            )
        )
    extrinsics_text = camera_to_lidar_source.read_text(
        encoding="utf-8", errors="replace"
    )
    def read_transform(name: str) -> np.ndarray:
        transform_match = re.search(
            r"(?ms)^\s*{}\s*:\s*\[([^\]]+)\]".format(re.escape(name)),
            extrinsics_text,
        )
        if transform_match is None:
            raise ValueError(
                "Calibration {} has no {} transform.".format(
                    camera_to_lidar_source, name
                )
            )
        values = [
            float(value)
            for value in re.findall(
                r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
                transform_match.group(1),
            )
        ]
        if len(values) != 16:
            raise ValueError(
                "{} in {} must contain 16 values.".format(
                    name, camera_to_lidar_source
                )
            )
        transform = np.asarray(values, dtype=np.float64).reshape(4, 4)
        if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            raise ValueError(
                "{} in {} is not a homogeneous 4x4 transform.".format(
                    name, camera_to_lidar_source
                )
            )
        if not np.allclose(
            transform[:3, :3].T.dot(transform[:3, :3]),
            np.eye(3),
            atol=5e-2,
        ):
            raise ValueError(
                "{} rotation is not approximately orthonormal.".format(name)
            )
        return transform

    camera_to_lidar = read_transform("Tcl_{}".format(sequence))
    imu_from_lidar = read_transform("Til")

    camera_match = re.search(
        r"(?ms)^\s*cam_{}:\s*(.*?)(?=^\s*(?:cam_\d+|Tcl_\d+|Til)\s*:|\Z)".format(
            sequence
        ),
        text,
    )
    if camera_match is None:
        raise ValueError(
            "Calibration {} has no cam_{} intrinsics.".format(
                calibration_path, sequence
            )
        )
    fields = _float_fields(camera_match.group(1))
    required = {
        "image_width",
        "image_height",
        "A11",
        "A22",
        "u0",
        "v0",
        "k2",
        "k3",
        "k4",
        "k5",
        "k6",
        "k7",
        "p1",
        "p2",
    }
    missing = sorted(required.difference(fields))
    if missing:
        raise ValueError(
            "Missing camera calibration fields for cam_{}: {}.".format(
                sequence, ", ".join(missing)
            )
        )

    camera_matrix = np.array(
        [
            [fields["A11"], fields.get("A12", 0.0), fields["u0"]],
            [0.0, fields["A22"], fields["v0"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    distortion = np.array(
        [
            fields["k2"],
            fields["k3"],
            fields["k4"],
            fields["k5"],
            fields["k6"],
            fields["k7"],
        ],
        dtype=np.float64,
    )
    return (
        CameraCalibration(
            width=int(fields["image_width"]),
            height=int(fields["image_height"]),
            camera_to_lidar=camera_to_lidar,
            imu_from_lidar=imu_from_lidar,
            camera_matrix=camera_matrix,
            distortion=distortion,
            camera_to_lidar_source=camera_to_lidar_source,
        ),
        calibration_path,
    )


def world_from_camera_pose(
    world_from_imu: np.ndarray,
    calibration: CameraCalibration,
    apply_tcl: bool = True,
) -> np.ndarray:
    if calibration.imu_from_lidar is None:
        raise ValueError("Calibration is missing the Til lidar-to-IMU transform.")
    world_from_lidar = world_from_imu.dot(calibration.imu_from_lidar)
    if apply_tcl:
        return world_from_lidar.dot(calibration.camera_to_lidar)
    return world_from_lidar


def quaternion_xyzw_to_rotation(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid zero-length pose quaternion.")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_lx_index(lx_path: Path) -> List[LidarFrame]:
    file_size = lx_path.stat().st_size
    frames = []
    offset = 0
    with lx_path.open("rb") as stream:
        while offset + LX_HEADER.size <= file_size:
            stream.seek(offset)
            header = stream.read(LX_HEADER.size)
            if len(header) != LX_HEADER.size:
                raise ValueError("Incomplete LX frame header at byte {}.".format(offset))
            values = LX_HEADER.unpack(header)
            frame_index = values[8]
            timestamp = values[9]
            point_count = values[11]
            if frame_index != len(frames):
                raise ValueError(
                    "Unexpected frame index {} at LX frame {}.".format(
                        frame_index, len(frames)
                    )
                )
            if not math.isfinite(timestamp):
                raise ValueError("Non-finite timestamp at LX frame {}.".format(frame_index))
            if frames and timestamp <= frames[-1].timestamp:
                raise ValueError("LX timestamps are not strictly increasing.")
            data_offset = offset + LX_HEADER.size
            next_offset = data_offset + point_count * LX_POINT.itemsize
            if next_offset > file_size:
                raise ValueError(
                    "LX frame {} declares {} points beyond end of file.".format(
                        frame_index, point_count
                    )
                )
            frames.append(
                LidarFrame(
                    offset=data_offset,
                    point_count=point_count,
                    timestamp=timestamp,
                )
            )
            offset = next_offset

        trailing_bytes = file_size - offset
        if trailing_bytes not in (0, 4):
            raise ValueError(
                "Unexpected {} trailing bytes in LX file {}.".format(
                    trailing_bytes, lx_path
                )
            )
    if not frames:
        raise ValueError("No point-cloud frames found in {}.".format(lx_path))
    return frames


def read_image_poses(pose_path: Path) -> List[ImagePose]:
    if not pose_path.is_file():
        raise FileNotFoundError("Image pose file not found: {}".format(pose_path))

    poses = []
    with pose_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) < 9:
                raise ValueError(
                    "Image pose line {} in {} has fewer than 9 fields.".format(
                        line_number, pose_path
                    )
                )
            try:
                frame_index = int(fields[0])
                timestamp = float(fields[1])
                tx, ty, tz = (float(value) for value in fields[2:5])
                qw, qx, qy, qz = (float(value) for value in fields[5:9])
            except ValueError as error:
                raise ValueError(
                    "Invalid image pose values on line {} in {}.".format(
                        line_number, pose_path
                    )
                ) from error
            if frame_index != len(poses):
                raise ValueError(
                    "Unexpected image pose index {} at record {} in {}.".format(
                        frame_index, len(poses), pose_path
                    )
                )
            if not math.isfinite(timestamp) or (
                poses and timestamp <= poses[-1].timestamp
            ):
                raise ValueError(
                    "Image pose timestamps must be finite and strictly increasing "
                    "in {}.".format(pose_path)
                )
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = quaternion_xyzw_to_rotation((qx, qy, qz, qw))
            transform[:3, 3] = (tx, ty, tz)
            poses.append(ImagePose(timestamp=timestamp, world_from_imu=transform))
    if not poses:
        raise ValueError("No image poses found in {}.".format(pose_path))
    return poses


def _sequence_ids(image_dir: Path) -> List[int]:
    found = set()
    if not image_dir.is_dir():
        return []
    for path in image_dir.iterdir():
        if path.is_file():
            video_match = re.match(r"video_cam(\d+)", path.stem, re.IGNORECASE)
            image_match = re.match(r"img(\d+)_", path.stem, re.IGNORECASE)
            if path.suffix.lower() in VIDEO_EXTENSIONS and video_match:
                found.add(int(video_match.group(1)))
            if path.suffix.lower() in IMAGE_EXTENSIONS and image_match:
                found.add(int(image_match.group(1)))
        elif path.is_dir():
            folder_match = re.fullmatch(
                r"(?:sequence|seq|cam)?[_-]?(\d+)", path.name, re.IGNORECASE
            )
            if folder_match and any(
                item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
                for item in path.iterdir()
            ):
                found.add(int(folder_match.group(1)))
    return sorted(found)


def find_media(dataset_dir: Path, sequence: int, source: str) -> SelectedMedia:
    image_dir = dataset_dir / "image"
    if not image_dir.is_dir():
        raise FileNotFoundError("Image directory not found: {}".format(image_dir))

    videos = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and re.fullmatch(r"video_cam{}".format(sequence), path.stem, re.IGNORECASE)
    )
    if not videos and sequence == 0:
        videos = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
            and path.stem.lower() == "video"
        )

    sequence_images = sorted(
        (
            path
            for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
            and re.match(r"img{}_".format(sequence), path.stem, re.IGNORECASE)
        ),
        key=_natural_key,
    )
    if not sequence_images:
        directory_names = {
            str(sequence),
            "sequence{}".format(sequence),
            "sequence_{}".format(sequence),
            "seq{}".format(sequence),
            "seq_{}".format(sequence),
            "cam{}".format(sequence),
            "cam_{}".format(sequence),
        }
        folders = [path for path in image_dir.iterdir() if path.is_dir() and path.name.lower() in directory_names]
        if folders:
            sequence_images = sorted(
                (
                    item
                    for folder in folders
                    for item in folder.iterdir()
                    if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=_natural_key,
            )
    if not sequence_images and sequence == 0:
        has_numbered_sequences = any(
            re.match(r"img\d+_", path.stem, re.IGNORECASE)
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not has_numbered_sequences:
            sequence_images = sorted(
                (
                    path
                    for path in image_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=_natural_key,
            )

    if source == "video" and videos:
        return SelectedMedia("video", videos)
    if source == "images" and sequence_images:
        return SelectedMedia("images", sequence_images)
    if source == "auto":
        if videos:
            return SelectedMedia("video", videos)
        if sequence_images:
            return SelectedMedia("images", sequence_images)

    found = _sequence_ids(image_dir)
    raise FileNotFoundError(
        "No {} media for sequence {} in {}. Available sequence IDs: {}.".format(
            source, sequence, image_dir, found or "none"
        )
    )


def _natural_key(path: Path):
    match = re.search(r"(\d+)(?!.*\d)", path.stem)
    return (int(match.group(1)) if match else -1, path.name.lower())


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / s,
                (rotation[0, 2] - rotation[2, 0]) / s,
                (rotation[1, 0] - rotation[0, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    diagonal = np.diag(rotation)
    index = int(np.argmax(diagonal))
    if index == 0:
        s = math.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) * 2.0
        return np.array(
            [0.25 * s, (rotation[0, 1] + rotation[1, 0]) / s,
             (rotation[0, 2] + rotation[2, 0]) / s,
             (rotation[2, 1] - rotation[1, 2]) / s],
            dtype=np.float64,
        )
    if index == 1:
        s = math.sqrt(max(0.0, 1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])) * 2.0
        return np.array(
            [(rotation[0, 1] + rotation[1, 0]) / s, 0.25 * s,
             (rotation[1, 2] + rotation[2, 1]) / s,
             (rotation[0, 2] - rotation[2, 0]) / s],
            dtype=np.float64,
        )
    s = math.sqrt(max(0.0, 1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])) * 2.0
    return np.array(
        [(rotation[0, 2] + rotation[2, 0]) / s,
         (rotation[1, 2] + rotation[2, 1]) / s,
         0.25 * s, (rotation[1, 0] - rotation[0, 1]) / s],
        dtype=np.float64,
    )


def _image_time(start_time: float, frame_number: int, fps: float, offset: float) -> float:
    return start_time + frame_number / fps + offset


def build_undistort_maps(
    calibration: CameraCalibration,
) -> Tuple[np.ndarray, np.ndarray]:
    output_x, output_y = np.meshgrid(
        np.arange(calibration.width, dtype=np.float32),
        np.arange(calibration.height, dtype=np.float32),
    )
    fx = calibration.camera_matrix[0, 0]
    skew = calibration.camera_matrix[0, 1]
    fy = calibration.camera_matrix[1, 1]
    cx = calibration.camera_matrix[0, 2]
    cy = calibration.camera_matrix[1, 2]

    # COLMAP's PINHOLE output has no skew, so construct its ideal camera rays
    # with zero skew, then project those rays into the distorted source image.
    ideal_y = (output_y - cy) / fy
    ideal_x = (output_x - cx) / fx
    radius = np.hypot(ideal_x, ideal_y)
    theta = np.arctan(radius)
    theta_distorted = theta.copy()
    theta_power = theta * theta
    for coefficient in calibration.distortion:
        theta_distorted += coefficient * theta_power
        theta_power *= theta

    scale = np.ones_like(radius)
    np.divide(theta_distorted, radius, out=scale, where=radius > 1e-8)
    distorted_x = ideal_x * scale
    distorted_y = ideal_y * scale
    map_x = fx * distorted_x + skew * distorted_y + cx
    map_y = fy * distorted_y + cy
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _write_corrected_image(
    frame: np.ndarray,
    output_path: Path,
    calibration: CameraCalibration,
    undistort_maps: Tuple[np.ndarray, np.ndarray],
) -> None:
    height, width = frame.shape[:2]
    if width != calibration.width or height != calibration.height:
        raise ValueError(
            "Media frame is {}x{}, but calibration is {}x{}.".format(
                width, height, calibration.width, calibration.height
            )
        )
    corrected = cv2.remap(
        frame,
        undistort_maps[0],
        undistort_maps[1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    if not cv2.imwrite(str(output_path), corrected):
        raise OSError("Could not write corrected image: {}".format(output_path))


def _qvec_wxyz(rotation: np.ndarray) -> np.ndarray:
    xyzw = rotation_to_quaternion(rotation)
    xyzw /= np.linalg.norm(xyzw)
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _write_camera_file(path: Path, calibration: CameraCalibration) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Camera list with one line of data per camera:\n")
        stream.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        stream.write("1 PINHOLE {} {} {:.12g} {:.12g} {:.12g} {:.12g}\n".format(
            calibration.width,
            calibration.height,
            calibration.camera_matrix[0, 0],
            calibration.camera_matrix[1, 1],
            calibration.camera_matrix[0, 2],
            calibration.camera_matrix[1, 2],
        ))


def _write_images_file(path: Path, image_records: Sequence[Tuple[str, np.ndarray]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# Image list with two lines of data per image:\n")
        stream.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        stream.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for image_id, (name, world_reference_from_camera) in enumerate(image_records, 1):
            camera_from_world_reference = np.linalg.inv(world_reference_from_camera)
            qvec = _qvec_wxyz(camera_from_world_reference[:3, :3])
            tvec = camera_from_world_reference[:3, 3]
            stream.write(
                "{} {:.12g} {:.12g} {:.12g} {:.12g} {:.12g} {:.12g} {:.12g} 1 {}\n".format(
                    image_id,
                    qvec[0],
                    qvec[1],
                    qvec[2],
                    qvec[3],
                    tvec[0],
                    tvec[1],
                    tvec[2],
                    name,
                )
            )
            stream.write("\n")


def _read_lx_points(stream, frame: LidarFrame) -> np.ndarray:
    stream.seek(frame.offset)
    raw = stream.read(frame.point_count * LX_POINT.itemsize)
    if len(raw) != frame.point_count * LX_POINT.itemsize:
        raise ValueError("Incomplete LX point data at byte {}.".format(frame.offset))
    return np.frombuffer(raw, dtype=LX_POINT, count=frame.point_count)


def write_points3d(
    all_world_xyz: np.ndarray,
    all_world_rgb: np.ndarray,
    output_path: Path,
    ply_output_path: Path,
    point_stride: int,
) -> int:
    all_world_xyz = np.asarray(all_world_xyz, dtype=np.float64).reshape(-1, 3)
    all_world_rgb = np.asarray(all_world_rgb, dtype=np.uint8).reshape(-1, 3)
    if len(all_world_xyz) != len(all_world_rgb):
        raise ValueError("Point coordinates and RGB colors must have the same length.")
    if point_stride < 1:
        raise ValueError("Point stride must be at least 1.")

    selected_indices = range(0, len(all_world_xyz), point_stride)
    point_count = len(selected_indices)
    with output_path.open("w", encoding="utf-8", newline="\n") as target, \
            ply_output_path.open("w+", encoding="ascii", newline="\n") as ply_target:
        target.write("# 3D point list with one line of data per point:\n")
        target.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        vertex_count_offset = _write_ascii_ply_header(ply_target)

        for point_id, point_index in enumerate(selected_indices, 1):
            point = all_world_xyz[point_index]
            red, green, blue = (int(value) for value in all_world_rgb[point_index])
            target.write(
                "{} {:.8g} {:.8g} {:.8g} {} {} {} 0\n".format(
                    point_id, point[0], point[1], point[2], red, green, blue
                )
            )
            ply_target.write(
                "{:.8g} {:.8g} {:.8g} {} {} {}\n".format(
                    point[0], point[1], point[2], red, green, blue
                )
            )

        if point_count >= 10**20:
            raise ValueError("PLY point count exceeds the supported header range.")
        ply_target.seek(vertex_count_offset)
        ply_target.write("{:020d}".format(point_count))
    return point_count


def _write_ascii_ply_header(stream) -> int:
    stream.write(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex "
    )
    vertex_count_offset = stream.tell()
    stream.write(
        "00000000000000000000\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    return vertex_count_offset


def project_lidar_points_to_depth(
    world_xyz: np.ndarray,
    world_from_camera: np.ndarray,
    calibration: CameraCalibration,
    output_path: Path,
    depth_scale: float = 1000.0,
    visualization_path: Optional[Path] = None,
    visualization_max_depth_meters: float = 20.0,
    rgb_visualization_path: Optional[Path] = None,
    world_rgb: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    """Project points in the output coordinate frame into a camera depth image."""
    if depth_scale <= 0.0 or not math.isfinite(depth_scale):
        raise ValueError("Depth scale must be a positive finite number.")
    if visualization_path is not None and (
        visualization_max_depth_meters <= 0.0
        or not math.isfinite(visualization_max_depth_meters)
    ):
        raise ValueError("Visualization max depth must be a positive finite number.")
    if (rgb_visualization_path is None) != (world_rgb is None):
        raise ValueError(
            "RGB visualization output and point colors must be provided together."
        )

    depth = np.full(
        (calibration.height, calibration.width),
        np.iinfo(np.uint16).max,
        dtype=np.uint16,
    )
    world_xyz = np.asarray(world_xyz, dtype=np.float64).reshape(-1, 3)
    colors = None
    if world_rgb is not None:
        color_values = np.asarray(world_rgb)
        if color_values.shape != (len(world_xyz), 3):
            raise ValueError("RGB point colors must match the number of points.")
        colors = color_values.astype(np.uint8, copy=False)
    if not len(world_xyz):
        depth.fill(0)
        if not cv2.imwrite(str(output_path), depth):
            raise OSError("Could not write depth image: {}".format(output_path))
        if visualization_path is not None:
            write_depth_visualization(
                depth,
                visualization_path,
                depth_scale,
                visualization_max_depth_meters,
            )
        if rgb_visualization_path is not None:
            empty_rgb = np.zeros(
                (calibration.height, calibration.width, 3), dtype=np.uint8
            )
            if not cv2.imwrite(str(rgb_visualization_path), empty_rgb):
                raise OSError(
                    "Could not write RGB visualization: {}".format(
                        rgb_visualization_path
                    )
                )
        return 0, 0

    camera_from_world = np.linalg.inv(world_from_camera)
    camera_xyz = world_xyz.dot(camera_from_world[:3, :3].T)
    camera_xyz += camera_from_world[:3, 3]
    finite = np.isfinite(camera_xyz).all(axis=1)
    camera_xyz = camera_xyz[finite]
    if colors is not None:
        colors = colors[finite]

    z = camera_xyz[:, 2]
    in_front = np.isfinite(camera_xyz).all(axis=1) & (z > 0.0)
    camera_xyz = camera_xyz[in_front]
    z = z[in_front]
    if colors is not None:
        colors = colors[in_front]
    fx = calibration.camera_matrix[0, 0]
    fy = calibration.camera_matrix[1, 1]
    cx = calibration.camera_matrix[0, 2]
    cy = calibration.camera_matrix[1, 2]
    u = np.rint(fx * camera_xyz[:, 0] / z + cx).astype(np.int64)
    v = np.rint(fy * camera_xyz[:, 1] / z + cy).astype(np.int64)
    depth_units = np.rint(z * depth_scale)
    representable = (depth_units >= 1.0) & (depth_units < np.iinfo(np.uint16).max)
    visible = representable & (u >= 0) & (u < calibration.width) & (v >= 0) & (
        v < calibration.height
    )
    flat_indices = v[visible] * calibration.width + u[visible]
    flat_depth = depth.reshape(-1)
    np.minimum.at(flat_depth, flat_indices, depth_units[visible].astype(np.uint16))
    depth[depth == np.iinfo(np.uint16).max] = 0

    if not cv2.imwrite(str(output_path), depth):
        raise OSError("Could not write depth image: {}".format(output_path))
    if visualization_path is not None:
        write_depth_visualization(
            depth,
            visualization_path,
            depth_scale,
            visualization_max_depth_meters,
        )
    if rgb_visualization_path is not None and colors is not None:
        rgb_image = np.zeros(
            (calibration.height, calibration.width, 3), dtype=np.uint8
        )
        visible_pixels = flat_indices
        if len(visible_pixels):
            nearest_order = np.lexsort((z[visible], visible_pixels))
            ordered_pixels = visible_pixels[nearest_order]
            nearest = np.concatenate(
                (
                    np.array([True]),
                    ordered_pixels[1:] != ordered_pixels[:-1],
                )
            )
            selected = nearest_order[nearest]
            rgb_image.reshape(-1, 3)[visible_pixels[selected]] = colors[visible][
                selected
            ][:, ::-1]
        if not cv2.imwrite(str(rgb_visualization_path), rgb_image):
            raise OSError(
                "Could not write RGB visualization: {}".format(rgb_visualization_path)
            )
    return int(np.count_nonzero(visible)), int(np.count_nonzero(depth))


def write_depth_visualization(
    depth: np.ndarray,
    output_path: Path,
    depth_scale: float,
    max_depth_meters: float,
) -> None:
    """Write a color PNG with a fixed depth range and black invalid pixels."""
    if depth_scale <= 0.0 or not math.isfinite(depth_scale):
        raise ValueError("Depth scale must be a positive finite number.")
    if max_depth_meters <= 0.0 or not math.isfinite(max_depth_meters):
        raise ValueError("Visualization max depth must be a positive finite number.")
    max_depth_units = depth_scale * max_depth_meters
    if not math.isfinite(max_depth_units) or max_depth_units <= 0.0:
        raise ValueError("Visualization depth range is outside the supported range.")

    valid = depth > 0
    normalized = np.clip(
        depth.astype(np.float64) * (255.0 / max_depth_units), 0.0, 255.0
    ).astype(np.uint8)
    colorized = cv2.applyColorMap(255 - normalized, cv2.COLORMAP_JET)
    colorized[~valid] = 0
    if not cv2.imwrite(str(output_path), colorized):
        raise OSError("Could not write depth visualization: {}".format(output_path))


def _nearest_lidar_frame_index(
    poses: Sequence[LidarFrame],
    media_frame_number: int,
    fps: float,
    start_time: float,
    time_offset: float,
    index_aligned: bool,
    pose_index_offset: int,
) -> int:
    if index_aligned:
        index = media_frame_number + pose_index_offset
        if index < 0 or index >= len(poses):
            raise ValueError(
                "Media frame {} maps outside the LX pose range; adjust "
                "--pose-index-offset.".format(media_frame_number)
            )
        return index
    if pose_index_offset:
        raise ValueError(
            "--pose-index-offset requires matching media and LX frame counts."
        )
    timestamp = _image_time(start_time, media_frame_number, fps, time_offset)
    insertion = int(np.searchsorted([pose.timestamp for pose in poses], timestamp))
    if insertion == 0:
        return 0
    if insertion == len(poses):
        return len(poses) - 1
    before = insertion - 1
    if timestamp - poses[before].timestamp <= poses[insertion].timestamp - timestamp:
        return before
    return insertion


def _read_lidar_frame(source, frame: LidarFrame) -> SelectedLidarFrame:
    points = _read_lx_points(source, frame)
    xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(
        np.float64
    )
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    rgb = np.column_stack(
        (points["red"][finite], points["green"][finite], points["blue"][finite])
    )
    return SelectedLidarFrame(xyz=xyz, rgb=rgb)


def _image_pose_for_media_frame(
    poses: Sequence[ImagePose],
    frame_number: int,
    fps: float,
    start_time: float,
    time_offset: float,
    index_aligned: bool,
) -> np.ndarray:
    if index_aligned:
        if frame_number >= len(poses):
            raise ValueError(
                "Media frame {} maps outside the image pose range.".format(
                    frame_number
                )
            )
        return poses[frame_number].world_from_imu.copy()

    timestamp = _image_time(start_time, frame_number, fps, time_offset)
    insertion = int(np.searchsorted([pose.timestamp for pose in poses], timestamp))
    if insertion == 0:
        return poses[0].world_from_imu.copy()
    if insertion == len(poses):
        return poses[-1].world_from_imu.copy()
    before = insertion - 1
    nearest = (
        before
        if timestamp - poses[before].timestamp
        <= poses[insertion].timestamp - timestamp
        else insertion
    )
    return poses[nearest].world_from_imu.copy()


def _extract_video(
    video_path: Path,
    lx_path: Path,
    output_images: Path,
    calibration: CameraCalibration,
    lidar_poses: Sequence[LidarFrame],
    image_poses: Sequence[ImagePose],
    apply_tcl: bool,
    undistort_maps: Tuple[np.ndarray, np.ndarray],
    fps_override: Optional[float],
    frame_step: int,
    time_offset: float,
    pose_index_offset: int,
) -> Tuple[List[Tuple[str, np.ndarray]], List[SelectedLidarFrame]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open video: {}".format(video_path))
    fps = fps_override or float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0.0:
        capture.release()
        raise ValueError("Could not determine video FPS; pass --fps explicitly.")

    frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    lidar_index_aligned = (
        math.isfinite(frame_count)
        and int(round(frame_count)) == len(lidar_poses)
    )
    image_pose_index_aligned = (
        math.isfinite(frame_count)
        and int(round(frame_count)) == len(image_poses)
    )
    if pose_index_offset and not lidar_index_aligned:
        capture.release()
        raise ValueError(
            "--pose-index-offset requires the video frame count to match the LX frame count."
        )
    if lidar_index_aligned and time_offset:
        print(
            "Video and LX frame counts match; using frame-index alignment "
            "(--time-offset is not applied)."
        )
    start_time = lidar_poses[0].timestamp
    image_pose_start_time = image_poses[0].timestamp
    image_records = []
    selected_lidar_frames = {}
    frame_number = 0
    try:
        with lx_path.open("rb") as lidar_source:
            while True:
                success, image = capture.read()
                if not success:
                    break
                if frame_number % frame_step == 0:
                    lidar_frame_index = _nearest_lidar_frame_index(
                        lidar_poses,
                        frame_number,
                        fps,
                        start_time,
                        time_offset,
                        lidar_index_aligned,
                        pose_index_offset,
                    )
                    world_from_imu = _image_pose_for_media_frame(
                        image_poses,
                        frame_number,
                        fps,
                        image_pose_start_time,
                        time_offset,
                        image_pose_index_aligned,
                    )
                    world_camera = world_from_camera_pose(
                        world_from_imu, calibration, apply_tcl
                    )
                    name = "{:08d}.jpg".format(len(image_records))
                    _write_corrected_image(
                        image, output_images / name, calibration, undistort_maps
                    )
                    image_records.append((name, world_camera))
                    if lidar_frame_index not in selected_lidar_frames:
                        selected_lidar_frames[lidar_frame_index] = (
                            _read_lidar_frame(
                                lidar_source,
                                lidar_poses[lidar_frame_index],
                            )
                        )
                frame_number += 1
    finally:
        capture.release()
    if not image_records:
        raise ValueError("No frames were decoded from {}.".format(video_path))
    return image_records, list(selected_lidar_frames.values())


def _extract_images(
    image_paths: Sequence[Path],
    lx_path: Path,
    output_images: Path,
    calibration: CameraCalibration,
    lidar_poses: Sequence[LidarFrame],
    image_poses: Sequence[ImagePose],
    apply_tcl: bool,
    undistort_maps: Tuple[np.ndarray, np.ndarray],
    fps: float,
    frame_step: int,
    time_offset: float,
    pose_index_offset: int,
) -> Tuple[List[Tuple[str, np.ndarray]], List[SelectedLidarFrame]]:
    lidar_index_aligned = len(image_paths) == len(lidar_poses)
    image_pose_index_aligned = len(image_paths) == len(image_poses)
    if pose_index_offset and not lidar_index_aligned:
        raise ValueError(
            "--pose-index-offset requires the image count to match the LX frame count."
        )
    if lidar_index_aligned and time_offset:
        print(
            "Image and LX frame counts match; using frame-index alignment "
            "(--time-offset is not applied)."
        )
    start_time = lidar_poses[0].timestamp
    image_pose_start_time = image_poses[0].timestamp
    image_records = []
    selected_lidar_frames = {}
    with lx_path.open("rb") as lidar_source:
        for frame_number, image_path in enumerate(image_paths):
            if frame_number % frame_step:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not read image: {}".format(image_path))
            lidar_frame_index = _nearest_lidar_frame_index(
                lidar_poses,
                frame_number,
                fps,
                start_time,
                time_offset,
                lidar_index_aligned,
                pose_index_offset,
            )
            world_from_imu = _image_pose_for_media_frame(
                image_poses,
                frame_number,
                fps,
                image_pose_start_time,
                time_offset,
                image_pose_index_aligned,
            )
            world_camera = world_from_camera_pose(
                world_from_imu, calibration, apply_tcl
            )
            name = "{:08d}.jpg".format(len(image_records))
            _write_corrected_image(
                image, output_images / name, calibration, undistort_maps
            )
            image_records.append((name, world_camera))
            if lidar_frame_index not in selected_lidar_frames:
                selected_lidar_frames[lidar_frame_index] = _read_lidar_frame(
                    lidar_source,
                    lidar_poses[lidar_frame_index],
                )
    if not image_records:
        raise ValueError("No images selected from the input sequence.")
    return image_records, list(selected_lidar_frames.values())


def _resolve_dataset(path: Path, dataset_name: Optional[str]) -> Path:
    if dataset_name:
        path = path / dataset_name
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError("Dataset directory does not exist: {}".format(path))
    if not (path / "image").is_dir():
        raise FileNotFoundError(
            "{} is not a capture directory (it must contain an image folder).".format(path)
        )
    return path


def convert_dataset(args: argparse.Namespace) -> None:
    dataset_dir = _resolve_dataset(Path(args.input), args.dataset)
    lx_candidates = sorted(dataset_dir.glob("MANIFOLD_*.lx"))
    if len(lx_candidates) != 1:
        raise ValueError(
            "Expected exactly one MANIFOLD_*.lx file in {}; found {}.".format(
                dataset_dir, len(lx_candidates)
            )
        )
    lx_path = lx_candidates[0]
    calibration, _ = load_calibration(dataset_dir, args.sequence)
    undistort_maps = build_undistort_maps(calibration)
    lidar_poses = read_lx_index(lx_path)
    image_pose_path = dataset_dir / "image" / "img_pos.txt"
    if not image_pose_path.is_file():
        image_pose_path = dataset_dir / "image" / "img_pos"
    image_poses = read_image_poses(image_pose_path)
    media = find_media(dataset_dir, args.sequence, args.source)

    if args.frame_step < 1:
        raise ValueError("--frame-step must be at least 1.")
    if args.point_stride < 1:
        raise ValueError("--point-stride must be at least 1.")
    if args.depth_scale <= 0.0 or not math.isfinite(args.depth_scale):
        raise ValueError("--depth-scale must be a positive finite number.")
    if args.vis and (
        args.depth_vis_max <= 0.0 or not math.isfinite(args.depth_vis_max)
    ):
        raise ValueError("--depth-vis-max must be a positive finite number.")
    if args.sequence_fps <= 0.0:
        raise ValueError("--sequence-fps must be positive.")
    if args.fps is not None and args.fps <= 0.0:
        raise ValueError("--fps must be positive.")

    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else dataset_dir.parent / "{}_colmap".format(dataset_dir.name)
    )
    if output_dir == dataset_dir or dataset_dir in output_dir.parents:
        raise ValueError("Output directory must be separate from the source dataset.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty: {}. Choose another --output path.".format(
                output_dir
            )
        )
    image_dir = output_dir / "images"
    depth_dir = output_dir / "depth"
    depth_vis_dir = output_dir / "depth_vis"
    rgb_vis_dir = output_dir / "rgb_vis"
    model_dir = output_dir / "sparse" / "0"
    image_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    if args.vis:
        depth_vis_dir.mkdir(parents=True, exist_ok=True)
        rgb_vis_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if media.kind == "video":
        video_path = media.paths[0]
        image_records, selected_lidar_frames = _extract_video(
            video_path,
            lx_path,
            image_dir,
            calibration,
            lidar_poses,
            image_poses,
            args.apply_tcl,
            undistort_maps,
            args.fps,
            args.frame_step,
            args.time_offset,
            args.pose_index_offset,
        )
    else:
        fps = args.sequence_fps
        image_records, selected_lidar_frames = _extract_images(
            media.paths,
            lx_path,
            image_dir,
            calibration,
            lidar_poses,
            image_poses,
            args.apply_tcl,
            undistort_maps,
            fps,
            args.frame_step,
            args.time_offset,
            args.pose_index_offset,
        )

    all_world_xyz = np.concatenate(
        [lidar_frame.xyz for lidar_frame in selected_lidar_frames], axis=0
    )
    all_world_rgb = np.concatenate(
        [lidar_frame.rgb for lidar_frame in selected_lidar_frames], axis=0
    )
    for image_name, world_from_camera in image_records:
        image_stem = Path(image_name).stem
        project_lidar_points_to_depth(
            all_world_xyz,
            world_from_camera,
            calibration,
            depth_dir / (image_stem + ".png"),
            args.depth_scale,
            depth_vis_dir / (image_stem + ".png") if args.vis else None,
            args.depth_vis_max,
            rgb_vis_dir / (image_stem + ".png") if args.vis else None,
            all_world_rgb if args.vis else None,
        )

    camera_path = model_dir / "cameras.txt"
    images_path = model_dir / "images.txt"
    points_path = model_dir / "points3D.txt"
    _write_camera_file(camera_path, calibration)
    _write_images_file(images_path, image_records)

    effective_point_stride = args.point_stride if args.sample_lidar else 1
    point_count = write_points3d(
        all_world_xyz,
        all_world_rgb,
        points_path,
        output_dir / "point_cloud.ply",
        effective_point_stride,
    )
    print("COLMAP text model written to {}".format(output_dir))
    print(
        "{} corrected images, {} depth maps, {} RGB/depth visualization pairs, "
        "{} sampled point-cloud points from {} selected LX frames (stride {}).".format(
            len(image_records),
            len(image_records),
            len(image_records) if args.vis else 0,
            point_count,
            len(selected_lidar_frames),
            effective_point_stride,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert LX lidar points and selected camera frames into COLMAP "
            "with depth maps."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Capture folder containing image/img_pos.txt, image/cam_in_ex.txt, "
            "calib_online_final.yaml and MANIFOLD_*.lx."
        ),
    )
    parser.add_argument(
        "--dataset",
        help="Capture folder name when --input points to a parent folder.",
    )
    parser.add_argument(
        "--output",
        help="Separate output folder; defaults to <capture>_colmap beside the input.",
    )
    parser.add_argument(
        "--sequence",
        type=int,
        default=0,
        help="Camera sequence number (default: 0).",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "video", "images"),
        default="auto",
        help="Choose video or still-image input; auto prefers video (default: auto).",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=20,
        help="Keep one frame every N input frames (default: 20).",
    )
    parser.add_argument(
        "--sequence-fps",
        type=float,
        default=30.0,
        help="Assumed FPS for still-image sequences (default: 30).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="Override video FPS when the container does not report it correctly.",
    )
    parser.add_argument(
        "--time-offset",
        type=float,
        default=0.0,
        help="Add seconds to media times when pose alignment uses timestamps.",
    )
    parser.add_argument(
        "--pose-index-offset",
        type=int,
        default=0,
        help="Offset LX frame index when media and LX frame counts match.",
    )
    tcl_group = parser.add_mutually_exclusive_group()
    tcl_group.add_argument(
        "--apply-tcl",
        dest="apply_tcl",
        action="store_true",
        help="Apply Tcl_i to camera poses after Til alignment (default).",
    )
    tcl_group.add_argument(
        "--no-apply-tcl",
        dest="apply_tcl",
        action="store_false",
        help="Use Til alignment without the camera-to-lidar Tcl_i transform.",
    )
    parser.set_defaults(apply_tcl=True)
    parser.add_argument(
        "--point-stride",
        type=int,
        default=100,
        help="Write every Nth point from selected LX frames (default: 100).",
    )
    sampling_group = parser.add_mutually_exclusive_group()
    sampling_group.add_argument(
        "--sample-lidar",
        dest="sample_lidar",
        action="store_true",
        help="Apply --point-stride to the COLMAP cloud and point_cloud.ply (default).",
    )
    sampling_group.add_argument(
        "--no-sample-lidar",
        dest="sample_lidar",
        action="store_false",
        help="Keep all finite points from selected LX frames.",
    )
    parser.set_defaults(sample_lidar=True)
    visualization_group = parser.add_mutually_exclusive_group()
    visualization_group.add_argument(
        "--vis",
        dest="vis",
        action="store_true",
        help="Write RGB and depth projection visualizations (default).",
    )
    visualization_group.add_argument(
        "--no-vis",
        dest="vis",
        action="store_false",
        help="Skip both RGB and depth projection visualizations.",
    )
    parser.set_defaults(vis=True)
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=1000.0,
        help="Depth PNG units per meter; default 1000 stores millimeters in uint16.",
    )
    parser.add_argument(
        "--depth-vis-max",
        type=float,
        default=20.0,
        help=(
            "Maximum depth in meters mapped to the far color in depth_vis/ "
            "(default: 20)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version="convert_real_to_colmap_depth 1.0",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        convert_dataset(args)
    except (FileNotFoundError, FileExistsError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
