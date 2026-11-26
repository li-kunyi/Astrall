import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.viewpoint_sampler import ViewpointSampler


class FakeCamera:
    def __init__(self, image_path, extra_path=None):
        self.image_path = str(image_path)
        self.extra_path = extra_path
        self.load_count = 0

    def load_image(self):
        self.load_count += 1
        with open(self.image_path, "rb") as image:
            image.read()
        if self.extra_path is not None:
            with open(self.extra_path, "rb") as extra:
                extra.read()


class ViewpointSamplerTests(unittest.TestCase):
    def test_adjacent_windows_use_sorted_image_names_and_clamp_at_ends(self):
        cameras = [FakeCamera(f"{i}.png") for i in (4, 1, 5, 0, 3, 2)]
        for camera in cameras:
            camera.image_name = Path(camera.image_path).name
        sampler = ViewpointSampler(cameras)
        with patch("utils.viewpoint_sampler.load_camera_image", return_value=True):
            for center, size, expected in (
                (0, 5, [0, 1, 2, 3, 4]),
                (3, 5, [1, 2, 3, 4, 5]),
                (5, 5, [1, 2, 3, 4, 5]),
                (2, 4, [1, 2, 3, 4]),
                (2, 9, [0, 1, 2, 3, 4, 5]),
                (2, 1, [2]),
            ):
                anchor = next(camera for camera in cameras if camera.image_name == f"{center}.png")
                with patch.object(sampler, "next", return_value=anchor):
                    actual_center, window = sampler.next_window(size)
                self.assertIs(actual_center, anchor)
                self.assertEqual([int(camera.image_name[0]) for camera in window], expected)
            with self.assertRaisesRegex(ValueError, "positive"):
                sampler.next_window(0)

    def test_window_replaces_missing_neighbor_and_unloads_unused_images(self):
        cameras = [FakeCamera(f"{i}.png") for i in range(5)]
        for camera in cameras:
            camera.image_name = camera.image_path
            camera.unload_image = unittest.mock.Mock()
        sampler = ViewpointSampler(cameras)
        sampler.stack = cameras.copy()
        with patch.object(sampler, "next", return_value=cameras[3]), \
                patch("utils.viewpoint_sampler.load_camera_image",
                      side_effect=lambda camera: camera is not cameras[4]), \
                self.assertWarnsRegex(UserWarning, "skipping"):
            center, window = sampler.next_window(3, unload_unused=True)
        self.assertIs(center, cameras[3])
        self.assertEqual(window, cameras[1:4])
        self.assertNotIn(cameras[4], sampler.cameras)
        self.assertNotIn(cameras[4], sampler.stack)

    def test_missing_image_is_skipped_and_not_sampled_again(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = FakeCamera(Path(directory) / "missing.png")
            present_path = Path(directory) / "present.png"
            present_path.write_bytes(b"image")
            present = FakeCamera(present_path)
            cameras = [missing, present]
            sampler = ViewpointSampler(cameras)
            output = io.StringIO()
            with patch("utils.viewpoint_sampler.randint", return_value=0), contextlib.redirect_stdout(output):
                self.assertIs(sampler.next(), present)
                self.assertIs(sampler.next(), present)
            self.assertIn("Warning", output.getvalue())
            self.assertIn(missing.image_path, output.getvalue())
            self.assertEqual(missing.load_count, 1)
            self.assertEqual(cameras, [missing, present])

    def test_valid_cameras_are_sampled_without_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("a.png", "b.png")]
            for path in paths:
                path.write_bytes(b"image")
            first, second = [FakeCamera(path) for path in paths]
            sampler = ViewpointSampler([first, second])
            with patch("utils.viewpoint_sampler.randint", return_value=0):
                self.assertIs(sampler.next(), first)
                self.assertIs(sampler.next(), second)
                self.assertIs(sampler.next(), first)

    def test_all_missing_or_no_cameras_fails_without_looping(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = FakeCamera(Path(directory) / "missing.png")
            for cameras in ([missing], []):
                with self.subTest(cameras=cameras), contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "No training cameras"):
                        ViewpointSampler(cameras).next()

    def test_missing_non_image_file_is_not_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "present.png"
            image_path.write_bytes(b"image")
            depth_path = Path(directory) / "missing-depth.png"
            camera = FakeCamera(image_path, depth_path)
            with self.assertRaises(FileNotFoundError) as error:
                ViewpointSampler([camera]).next()
            self.assertEqual(error.exception.filename, str(depth_path))

    def test_other_loading_errors_are_not_skipped(self):
        camera = FakeCamera("image.png")
        with patch.object(camera, "load_image", side_effect=ValueError("invalid image")):
            with self.assertRaisesRegex(ValueError, "invalid image"):
                ViewpointSampler([camera]).next()


if __name__ == "__main__":
    unittest.main()
