import importlib.util
import io
from contextlib import redirect_stderr
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import warnings

import numpy as np
from PIL import Image


DEMO_PATH = Path(__file__).resolve().parents[1] / "thirdparty" / "DA3" / "demo.py"
SPEC = importlib.util.spec_from_file_location("da3_demo", DEMO_PATH)
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


class DemoTests(unittest.TestCase):
    def test_main_saves_to_sibling_depths_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "images"
            input_dir.mkdir()
            (input_dir / "frame.jpg").touch()
            model = Mock()
            model.to.return_value = model
            model.inference.return_value = SimpleNamespace(
                depth=np.array([[[1.25]]], dtype=np.float32)
            )
            api = SimpleNamespace(DepthAnything3=SimpleNamespace(
                from_pretrained=Mock(return_value=model)
            ))
            modules = {
                "torch": SimpleNamespace(device=Mock()),
                "depth_anything_3": Mock(),
                "depth_anything_3.api": api,
            }
            with patch.dict(sys.modules, modules):
                with patch.object(sys, "argv", ["demo.py", "--input", str(input_dir)]):
                    demo.main()
            with Image.open(root / "depths" / "frame.png") as image:
                np.testing.assert_array_equal(np.asarray(image), [[1250]])
            self.assertFalse((input_dir / "depths").exists())

    def test_main_rejects_output_directory_as_input(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = Path(directory) / "depths"
            input_dir.mkdir()
            (input_dir / "frame.png").touch()
            with patch.object(sys, "argv", ["demo.py", "--input", str(input_dir)]):
                with self.assertRaises(SystemExit) as exc:
                    demo.main()
            self.assertEqual(exc.exception.code, 2)

    def test_processes_each_image_and_saves_metric_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = Path(directory)
            for name in ("b.JPG", "a.png", "ignored.txt"):
                (input_dir / name).touch()
            images = demo.collect_images(input_dir)
            model = Mock()
            model.inference.return_value = SimpleNamespace(
                depth=np.array([[[1.234, 2.5], [0.001, 65.535]]], dtype=np.float32)
            )
            progress = io.StringIO()
            with redirect_stderr(progress):
                demo.process_images(model, images, input_dir / "depths")

            self.assertEqual(model.inference.call_count, 2)
            self.assertIn("Processing images: 100%", progress.getvalue())
            self.assertIn("2/2", progress.getvalue())
            self.assertEqual(model.inference.call_args_list[0].args, ([str(input_dir / "a.png")],))
            self.assertEqual(model.inference.call_args_list[1].args, ([str(input_dir / "b.JPG")],))
            for name in ("a.png", "b.png"):
                with Image.open(input_dir / "depths" / name) as image:
                    self.assertEqual(image.format, "PNG")
                    np.testing.assert_array_equal(
                        np.asarray(image), [[1234, 2500], [1, 65535]]
                    )

    def test_invalid_and_overflow_values_warn(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "depth.png"
            depth = np.array([[np.nan, np.inf, -1, 0, 100]], dtype=np.float32)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                demo.save_depth(depth, output)
            self.assertEqual(len(caught), 2)
            self.assertIn("invalid depth", str(caught[0].message))
            self.assertIn("exceed 65.535", str(caught[1].message))
            with Image.open(output) as image:
                np.testing.assert_array_equal(np.asarray(image), [[0, 0, 0, 0, 65535]])

    def test_rejects_empty_missing_and_duplicate_stems(self):
        with tempfile.TemporaryDirectory() as directory:
            input_dir = Path(directory)
            with self.assertRaisesRegex(ValueError, "does not exist"):
                demo.collect_images(input_dir / "missing")
            with self.assertRaisesRegex(ValueError, "No supported images"):
                demo.collect_images(input_dir)
            (input_dir / "frame.png").touch()
            (input_dir / "frame.jpg").touch()
            with self.assertRaisesRegex(ValueError, "duplicate stems"):
                demo.collect_images(input_dir)

    def test_rejects_unexpected_prediction_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock()
            model.inference.return_value = SimpleNamespace(depth=np.zeros((2, 2)))
            progress = io.StringIO()
            with redirect_stderr(progress):
                with self.assertRaisesRegex(ValueError, "Unexpected depth shape"):
                    demo.process_images(model, [Path("frame.png")], Path(directory))
            self.assertIn("0/1", progress.getvalue())
            self.assertNotIn("100%", progress.getvalue())


if __name__ == "__main__":
    unittest.main()
