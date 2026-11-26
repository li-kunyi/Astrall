import json
import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from convert_real_to_colmap import (
    LX_HEADER,
    LX_POINT,
    build_parser,
    build_undistort_maps,
    convert_dataset,
    load_calibration,
    pose_at,
    pose_for_media_frame,
    read_lx_index,
    write_points3d,
)


class ConvertRealDataTests(unittest.TestCase):
    def test_loads_intrinsics_and_camera_to_lidar_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            image_dir = dataset / "image"
            image_dir.mkdir()
            (image_dir / "cam_in_ex.txt").write_text(
                "Tcl_0: [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1]\n"
                "cam_0:\n"
                "  image_width: 4\n"
                "  image_height: 3\n"
                "  k2: 0\n  k3: 0\n  k4: 0\n  k5: 0\n"
                "  k6: 0\n  k7: 0\n  p1: 0\n  p2: 0\n"
                "  A11: 2\n  A12: 0.25\n  A22: 2\n  u0: 1.5\n  v0: 1\n",
                encoding="utf-8",
            )
            calibration, _ = load_calibration(dataset, 0)
            self.assertEqual((calibration.width, calibration.height), (4, 3))
            np.testing.assert_allclose(calibration.camera_to_lidar[:3, 3], [1, 2, 3])
            np.testing.assert_allclose(
                calibration.camera_matrix,
                [[2, 0.25, 1.5], [0, 2, 1], [0, 0, 1]],
            )

    def test_uses_final_online_yaml_extrinsics_for_selected_sequence(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            image_dir = dataset / "image"
            image_dir.mkdir()
            camera_fields = (
                "  image_width: 4\n  image_height: 3\n"
                "  k2: 0\n  k3: 0\n  k4: 0\n  k5: 0\n"
                "  k6: 0\n  k7: 0\n  p1: 0\n  p2: 0\n"
                "  A11: 2\n  A12: 0\n  A22: 2\n  u0: 1.5\n  v0: 1\n"
            )
            (image_dir / "cam_in_ex.txt").write_text(
                "Tcl_0: [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1]\n"
                "Tcl_1: [1, 0, 0, 4, 0, 1, 0, 5, 0, 0, 1, 6, 0, 0, 0, 1]\n"
                "cam_0:\n" + camera_fields + "cam_1:\n" + camera_fields,
                encoding="utf-8",
            )
            online_calibration = dataset / "calib_online_final.yaml"
            online_calibration.write_text(
                "Tcl_0: [1, 0, 0, 7, 0, 1, 0, 8, 0, 0, 1, 9, "
                "0, 0, 0, 1]\n"
                "Tcl_1: [1, 0, 0, 10, 0, 1, 0, 11, 0, 0, 1, 12, "
                "0, 0, 0, 1]\n",
                encoding="utf-8",
            )

            calibration_0, intrinsics_path = load_calibration(dataset, 0)
            calibration_1, _ = load_calibration(dataset, 1)
            np.testing.assert_allclose(
                calibration_0.camera_to_lidar[:3, 3], [7, 8, 9]
            )
            np.testing.assert_allclose(
                calibration_1.camera_to_lidar[:3, 3], [10, 11, 12]
            )
            self.assertEqual(calibration_0.camera_to_lidar_source, online_calibration)
            self.assertEqual(calibration_1.camera_to_lidar_source, online_calibration)
            self.assertEqual(intrinsics_path, image_dir / "cam_in_ex.txt")

    def test_uses_fisheye_theta_polynomial_for_undistortion(self):
        from convert_real_to_colmap import CameraCalibration

        calibration = CameraCalibration(
            width=5,
            height=3,
            camera_to_lidar=np.eye(4),
            camera_matrix=np.array(
                [[2.0, 0.0, 2.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
            ),
            distortion=np.array([0.0, 0.1, 0.0, 0.0, 0.0, 0.0]),
        )
        map_x, map_y = build_undistort_maps(calibration)
        theta = np.arctan(0.5)
        expected_source_x = 2.0 * (theta + 0.1 * theta**3) + 2.0
        self.assertAlmostEqual(float(map_x[1, 3]), expected_source_x, places=5)
        self.assertAlmostEqual(float(map_y[1, 3]), 1.0, places=5)
        self.assertAlmostEqual(float(map_x[1, 2]), 2.0, places=5)

    def test_applies_calibration_skew_only_to_the_source_projection(self):
        from convert_real_to_colmap import CameraCalibration

        calibration = CameraCalibration(
            width=5,
            height=3,
            camera_to_lidar=np.eye(4),
            camera_matrix=np.array(
                [[2.0, 0.5, 2.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
            ),
            distortion=np.zeros(6),
        )
        map_x, map_y = build_undistort_maps(calibration)
        theta = np.arctan(0.5)
        self.assertAlmostEqual(float(map_x[1, 2]), 2.0, places=5)
        self.assertAlmostEqual(float(map_x[1, 3]), 2.0 * theta + 2.0, places=5)
        self.assertAlmostEqual(float(map_x[2, 2]), 0.5 * theta + 2.0, places=5)

    def test_reads_lx_blocks_and_interpolates_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            lx_path = Path(temporary) / "MANIFOLD_test.lx"
            with lx_path.open("wb") as stream:
                for index, timestamp in enumerate((10.0, 12.0)):
                    opaque = 2 if index == 0 else 123
                    header = LX_HEADER.pack(
                        opaque,
                        float(index),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        index,
                        timestamp,
                        0,
                        1,
                    )
                    point = struct.pack("<fffI", 1.0, 2.0, 3.0, 0x00112233)
                    stream.write(header + point)

            frames = read_lx_index(lx_path)
            self.assertEqual(len(frames), 2)
            self.assertEqual([frame.point_count for frame in frames], [1, 1])
            np.testing.assert_allclose(pose_at(frames, 11.0)[:3, 3], [0.5, 0, 0])
            np.testing.assert_allclose(
                pose_for_media_frame(frames, 1, 10, 10, 0, True)[:3, 3],
                [1, 0, 0],
            )

    def test_writes_lidar_points_in_reference_camera_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary:
            lx_path = Path(temporary) / "MANIFOLD_test.lx"
            points = np.zeros(2, dtype=LX_POINT)
            points["x"] = [1.0, 3.0]
            points["rgba"] = [0x00112233, 0x00445566]
            with lx_path.open("wb") as stream:
                stream.write(
                    LX_HEADER.pack(2, 0, 0, 0, 0, 0, 0, 1, 0, 1.0, 0, 2)
                )
                stream.write(points.tobytes())
            frames = read_lx_index(lx_path)
            reference_camera_from_world = np.eye(4)
            reference_camera_from_world[0, 3] = -2.0
            output = Path(temporary) / "points3D.txt"
            count = write_points3d(
                lx_path, frames, reference_camera_from_world, output, point_stride=1
            )
            lines = [line for line in output.read_text().splitlines() if line and not line.startswith("#")]
            self.assertEqual(count, 2)
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0].split()[1:4], ["-1", "0", "0"])
            self.assertEqual(lines[0].split()[4:7], ["17", "34", "51"])

    def test_converts_numbered_image_sequence_to_colmap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "capture"
            image_dir = dataset / "image"
            image_dir.mkdir(parents=True)
            (image_dir / "cam_in_ex.txt").write_text(
                "Tcl_0: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]\n"
                "cam_0:\n"
                "  image_width: 4\n"
                "  image_height: 3\n"
                "  k2: 0\n  k3: 0\n  k4: 0\n  k5: 0\n"
                "  k6: 0\n  k7: 0\n  p1: 0\n  p2: 0\n"
                "  A11: 2\n  A12: 0\n  A22: 2\n  u0: 1.5\n  v0: 1\n",
                encoding="utf-8",
            )
            for index in range(2):
                cv2.imwrite(
                    str(image_dir / "img0_{}.jpg".format(index)),
                    np.zeros((3, 4, 3), dtype=np.uint8),
                )

            with (dataset / "MANIFOLD_test.lx").open("wb") as stream:
                for index, timestamp in enumerate((10.0, 11.0)):
                    stream.write(
                        LX_HEADER.pack(
                            2 if index == 0 else 123,
                            float(index),
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            index,
                            timestamp,
                            0,
                            1,
                        )
                    )
                    stream.write(struct.pack("<fffI", 1.0, 2.0, 3.0, 0x00112233))

            output = root / "converted"
            args = build_parser().parse_args(
                [
                    "--input",
                    str(dataset),
                    "--output",
                    str(output),
                    "--source",
                    "images",
                    "--frame-step",
                    "1",
                    "--sequence-fps",
                    "1",
                    "--point-stride",
                    "1",
                ]
            )
            convert_dataset(args)

            self.assertEqual(len(list((output / "images").glob("*.jpg"))), 2)
            images_lines = [
                line
                for line in (output / "sparse" / "0" / "images.txt")
                .read_text(encoding="utf-8")
                .splitlines()
                if line and not line.startswith("#")
            ]
            self.assertEqual(len(images_lines), 2)
            self.assertAlmostEqual(float(images_lines[1].split()[5]), -1.0)
            metadata = json.loads((output / "conversion.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["pose_alignment"], "frame_index")


if __name__ == "__main__":
    unittest.main()
