import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from convert_real_to_colmap_depth import (
    LX_HEADER,
    build_parser,
    convert_dataset,
    CameraCalibration,
    load_calibration,
    project_lidar_points_to_depth,
    read_image_poses,
    read_lx_index,
    world_from_camera_pose,
)


class LidarDepthMapTests(unittest.TestCase):
    def test_sampling_and_tcl_application_are_enabled_by_default(self):
        args = build_parser().parse_args(["--input", "capture"])
        self.assertEqual(args.frame_step, 20)
        self.assertTrue(args.sample_lidar)
        self.assertTrue(args.apply_tcl)
        self.assertTrue(args.vis)
        args = build_parser().parse_args(
            [
                "--input",
                "capture",
                "--no-sample-lidar",
                "--no-apply-tcl",
                "--no-vis",
            ]
        )
        self.assertFalse(args.sample_lidar)
        self.assertFalse(args.apply_tcl)
        self.assertFalse(args.vis)

    def test_calibration_uses_tcl_from_online_yaml_and_intrinsics_from_cam_in_ex(self):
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
                "cam_0:\n" + camera_fields +
                "cam_1:\n" + camera_fields,
                encoding="utf-8",
            )
            online_calibration = dataset / "calib_online_final.yaml"
            online_calibration.write_text(
                "Tcl_0: [1, 0, 0, 7, 0, 1, 0, 8, 0, 0, 1, 9, "
                "0, 0, 0, 1]\n"
                "Tcl_1: [1, 0, 0, 10, 0, 1, 0, 11, 0, 0, 1, 12, "
                "0, 0, 0, 1]\n"
                "Til: [1, 0, 0, 0.5, 0, 1, 0, 0, 0, 0, 1, 0, "
                "0, 0, 0, 1]\n",
                encoding="utf-8",
            )

            calibration, intrinsics_path = load_calibration(dataset, 0)
            np.testing.assert_allclose(
                calibration.camera_to_lidar[:3, 3], [7, 8, 9]
            )
            self.assertEqual(
                calibration.camera_to_lidar_source, online_calibration
            )
            self.assertEqual(intrinsics_path, image_dir / "cam_in_ex.txt")
            np.testing.assert_allclose(calibration.imu_from_lidar[:3, 3], [0.5, 0, 0])
            world_from_imu = np.eye(4)
            world_from_camera = world_from_camera_pose(
                world_from_imu, calibration, apply_tcl=True
            )
            np.testing.assert_allclose(world_from_camera[:3, 3], [7.5, 8, 9])
            calibration_1, _ = load_calibration(dataset, 1)
            np.testing.assert_allclose(
                calibration_1.camera_to_lidar[:3, 3], [10, 11, 12]
            )
            np.testing.assert_allclose(
                world_from_camera_pose(
                    world_from_imu, calibration, apply_tcl=False
                )[:3, 3],
                [0.5, 0, 0],
            )

    def test_calibration_requires_online_yaml_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary)
            image_dir = dataset / "image"
            image_dir.mkdir()
            (image_dir / "cam_in_ex.txt").write_text(
                "Tcl_0: [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, "
                "0, 0, 0, 1]\n"
                "cam_0:\n"
                "  image_width: 4\n"
                "  image_height: 3\n"
                "  k2: 0\n  k3: 0\n  k4: 0\n  k5: 0\n"
                "  k6: 0\n  k7: 0\n  p1: 0\n  p2: 0\n"
                "  A11: 2\n  A12: 0\n  A22: 2\n  u0: 1.5\n  v0: 1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(FileNotFoundError, "calib_online_final.yaml"):
                load_calibration(dataset, 0)

    def test_reads_img_pos_pose_translation_and_wxyz_quaternion(self):
        with tempfile.TemporaryDirectory() as temporary:
            pose_path = Path(temporary) / "img_pos.txt"
            pose_path.write_text(
                "0 10 1 2 3 0.7071067811865476 0 0 "
                "0.7071067811865476 0.999 0.001 4.993000,2\n",
                encoding="utf-8",
            )

            poses = read_image_poses(pose_path)

            self.assertEqual(len(poses), 1)
            self.assertEqual(poses[0].timestamp, 10.0)
            np.testing.assert_allclose(poses[0].world_from_imu[:3, 3], [1, 2, 3])
            np.testing.assert_allclose(
                poses[0].world_from_imu[:3, :3],
                [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                atol=1e-7,
            )

    def test_projects_z_buffered_depth_and_keeps_empty_pixels_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = read_lx_index(self._write_single_frame_lx(root))[0]
            calibration = CameraCalibration(
                width=5,
                height=3,
                camera_to_lidar=np.eye(4),
                camera_matrix=np.array(
                    [[2.0, 0.0, 2.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
                ),
                distortion=np.zeros(6),
            )
            world_xyz = np.array(
                [
                    [0.0, 0.0, 3.0],
                    [0.0, 0.0, 2.0],
                    [0.0, 0.0, -1.0],
                    [1.0, 0.0, 2.0],
                    [0.0, 0.0, 70000.0],
                ]
            )
            output_path = root / "depth.png"
            rgb_visualization_path = root / "rgb_vis.png"
            projected, filled = project_lidar_points_to_depth(
                world_xyz,
                calibration.camera_to_lidar,
                calibration,
                output_path,
                rgb_visualization_path=rgb_visualization_path,
                world_rgb=np.array(
                    [
                        [255, 0, 0],
                        [0, 255, 0],
                        [255, 0, 0],
                        [0, 0, 255],
                        [0, 0, 255],
                    ],
                    dtype=np.uint8,
                ),
            )

            depth = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            rgb_visualization = cv2.imread(
                str(rgb_visualization_path), cv2.IMREAD_COLOR
            )
            self.assertEqual(depth.dtype, np.uint16)
            self.assertEqual(depth.shape, (3, 5))
            self.assertEqual(depth[1, 2], 2000)
            self.assertEqual(depth[1, 3], 2000)
            self.assertEqual(depth[0, 0], 0)
            np.testing.assert_array_equal(rgb_visualization[1, 2], [0, 255, 0])
            np.testing.assert_array_equal(rgb_visualization[1, 3], [255, 0, 0])
            np.testing.assert_array_equal(rgb_visualization[0, 0], [0, 0, 0])
            self.assertEqual(projected, 3)
            self.assertEqual(filled, 2)

    def test_projects_lidar_points_using_camera_to_lidar_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = read_lx_index(self._write_single_frame_lx(root))[0]
            camera_to_lidar = np.eye(4)
            camera_to_lidar[0, 3] = 1.0
            calibration = CameraCalibration(
                width=5,
                height=3,
                camera_to_lidar=camera_to_lidar,
                camera_matrix=np.array(
                    [[2.0, 0.0, 2.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]]
                ),
                distortion=np.zeros(6),
            )
            world_xyz = np.array([[1.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
            output_path = root / "depth.png"
            project_lidar_points_to_depth(
                world_xyz,
                camera_to_lidar,
                calibration,
                output_path,
                visualization_path=None,
            )

            depth = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
            self.assertEqual(depth[1, 2], 2000)
            self.assertEqual(depth[1, 3], 2000)

    @staticmethod
    def _write_single_frame_lx(root: Path) -> Path:
        lx_path = root / "MANIFOLD_test.lx"
        with lx_path.open("wb") as stream:
            stream.write(LX_HEADER.pack(0, 0, 0, 0, 0, 0, 0, 1, 0, 1.0, 0, 0))
            stream.write(b"\0\0\0\0")
        return lx_path

    def test_conversion_uses_img_pos_pose_and_all_selected_lidar_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "capture"
            image_dir = dataset / "image"
            image_dir.mkdir(parents=True)
            (image_dir / "cam_in_ex.txt").write_text(
                "Tcl_0: [1, 0, 0, 0.8, 0, 1, 0, 0, 0, 0, 1, 0, "
                "0, 0, 0, 1]\n"
                "cam_0:\n"
                "  image_width: 4\n"
                "  image_height: 3\n"
                "  k2: 0\n  k3: 0\n  k4: 0\n  k5: 0\n"
                "  k6: 0\n  k7: 0\n  p1: 0\n  p2: 0\n"
                "  A11: 2\n  A12: 0\n  A22: 2\n  u0: 1.5\n  v0: 1\n",
                encoding="utf-8",
            )
            online_calibration = dataset / "calib_online_final.yaml"
            online_calibration.write_text(
                "Tcl_0: [1, 0, 0, 0.2, 0, 1, 0, 0, 0, 0, 1, 0, "
                "0, 0, 0, 1]\n"
                "Til: [1, 0, 0, 0.3, 0, 1, 0, 0, 0, 0, 1, 0, "
                "0, 0, 0, 1]\n",
                encoding="utf-8",
            )
            (image_dir / "img_pos.txt").write_text(
                "0 10 0 0 0 1 0 0 0\n"
                "1 11 0.4 0 0 1 0 0 0\n"
                "2 12 1 0 0 1 0 0 0\n",
                encoding="utf-8",
            )
            for index in range(3):
                cv2.imwrite(
                    str(image_dir / "img0_{}.jpg".format(index)),
                    np.zeros((3, 4, 3), dtype=np.uint8),
                )

            with (dataset / "MANIFOLD_test.lx").open("wb") as stream:
                for index, timestamp in enumerate((10.0, 11.0, 12.0)):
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
                    point_x = 10.0 if index == 1 else 2.0 if index == 2 else 0.0
                    stream.write(
                        struct.pack("<fffI", point_x, 0.0, 2.0, 0x00112233)
                    )
                stream.write(b"\x10\x20\x30\x40")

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
                    "2",
                    "--sequence-fps",
                    "1",
                    "--point-stride",
                    "2",
                ]
            )
            convert_dataset(args)

            images = sorted((output / "images").glob("*.jpg"))
            depths = sorted((output / "depth").glob("*.png"))
            visualizations = sorted((output / "depth_vis").glob("*.png"))
            rgb_visualizations = sorted((output / "rgb_vis").glob("*.png"))
            self.assertEqual([path.stem for path in images], [path.stem for path in depths])
            self.assertEqual(
                [path.stem for path in images],
                [path.stem for path in visualizations],
            )
            self.assertEqual(
                [path.stem for path in images],
                [path.stem for path in rgb_visualizations],
            )
            self.assertEqual(len(depths), 2)
            self.assertEqual(len(visualizations), 2)
            self.assertEqual(len(rgb_visualizations), 2)
            for depth_path in depths:
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                self.assertEqual(depth.dtype, np.uint16)
                self.assertEqual(depth.shape, (3, 4))
            first_depth = cv2.imread(str(depths[0]), cv2.IMREAD_UNCHANGED)
            second_depth = cv2.imread(str(depths[1]), cv2.IMREAD_UNCHANGED)
            self.assertEqual(first_depth[1, 1], 2000)
            self.assertEqual(first_depth[1, 3], 2000)
            self.assertEqual(second_depth[1, 0], 2000)
            self.assertEqual(second_depth[1, 2], 2000)
            for index, visualization_path in enumerate(visualizations):
                visualization = cv2.imread(str(visualization_path), cv2.IMREAD_COLOR)
                self.assertEqual(visualization.dtype, np.uint8)
                self.assertEqual(visualization.shape, (3, 4, 3))
                hit_column = 1 if index == 0 else 0
                self.assertGreater(
                    int(visualization[1, hit_column, 2]),
                    int(visualization[1, hit_column, 0]),
                )
                np.testing.assert_array_equal(visualization[0, 3], [0, 0, 0])
            for index, rgb_visualization_path in enumerate(rgb_visualizations):
                rgb_visualization = cv2.imread(
                    str(rgb_visualization_path), cv2.IMREAD_COLOR
                )
                self.assertEqual(rgb_visualization.dtype, np.uint8)
                self.assertEqual(rgb_visualization.shape, (3, 4, 3))
                hit_column = 3 if index == 0 else 2
                np.testing.assert_array_equal(
                    rgb_visualization[1, hit_column], [17, 34, 51]
                )
                np.testing.assert_array_equal(rgb_visualization[0, 3], [0, 0, 0])
            ply_lines = (output / "point_cloud.ply").read_text(
                encoding="ascii"
            ).splitlines()
            self.assertIn("format ascii 1.0", ply_lines)
            vertex_line = next(
                line for line in ply_lines if line.startswith("element vertex ")
            )
            self.assertEqual(int(vertex_line.split()[-1]), 1)
            header_end = ply_lines.index("end_header")
            self.assertEqual(len(ply_lines) - header_end - 1, 1)
            ply_points = [line.split() for line in ply_lines[header_end + 1 :]]
            np.testing.assert_allclose(
                [float(value) for value in ply_points[0][:3]], [0.0, 0.0, 2.0]
            )
            self.assertEqual(ply_points[0][3:], ["51", "34", "17"])
            self.assertFalse((output / "point_cloud_lidar_world.ply").exists())
            self.assertFalse((output / "conversion.json").exists())

            full_output = root / "converted_full"
            args.output = str(full_output)
            args.sample_lidar = False
            args.apply_tcl = False
            convert_dataset(args)
            full_points = [
                line
                for line in (full_output / "sparse" / "0" / "points3D.txt")
                .read_text(encoding="utf-8")
                .splitlines()
                if line and not line.startswith("#")
            ]
            self.assertEqual(len(full_points), 2)
            np.testing.assert_allclose(
                [[float(value) for value in point.split()[1:4]] for point in full_points],
                [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]],
            )
            self.assertTrue((full_output / "point_cloud.ply").is_file())
            ply_full_points = [
                line.split()
                for line in (full_output / "point_cloud.ply")
                .read_text(encoding="ascii")
                .splitlines()
                if line and not line.startswith(("ply", "format", "element", "property", "end_header"))
            ]
            np.testing.assert_allclose(
                [[float(value) for value in point[:3]] for point in ply_full_points],
                [[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]],
            )
            self.assertFalse((full_output / "point_cloud_lidar_world.ply").exists())
            self.assertFalse((full_output / "conversion.json").exists())

            no_vis_output = root / "converted_no_vis"
            args.output = str(no_vis_output)
            args.vis = False
            convert_dataset(args)
            self.assertEqual(len(list((no_vis_output / "depth").glob("*.png"))), 2)
            self.assertFalse((no_vis_output / "depth_vis").exists())
            self.assertFalse((no_vis_output / "rgb_vis").exists())


if __name__ == "__main__":
    unittest.main()
