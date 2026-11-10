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
