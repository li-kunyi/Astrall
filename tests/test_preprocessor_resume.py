import contextlib
import io
import os
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from preprocessor.frame_range import select_frame_range


ROOT = Path(__file__).resolve().parents[1]


class PreprocessorResumeTests(unittest.TestCase):
    def run_preprocessor(self, script, method, existing, extra_args=()):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            images = dataset / "images"
            images.mkdir()
            for name in ("000.png", "001.png", "002.png", "003.png", "004.png", "005.png"):
                (images / name).write_bytes(b"image")

            sam_dir = dataset / "preprocess" / "SAM"
            sam_dir.mkdir(parents=True)
            for name in existing:
                (sam_dir / (name + ".npy")).write_bytes(b"existing")

            events = []
            image = types.SimpleNamespace(shape=(100, 200, 3))

            class Processor:
                def __init__(self, **kwargs):
                    events.append(("init", method))

                def process_images(self, image, name, save_folder, empty_bg):
                    events.append(("segmentation", name))
                    (Path(save_folder) / "SAM" / (name + ".npy")).write_bytes(b"new")

            class Extractor:
                def __init__(self, save_folder, model):
                    pass

                def create_features(self, name, method, level):
                    self_test = Path(directory) / "preprocess" / "SAM" / (name + ".npy")
                    if not self_test.is_file():
                        raise AssertionError("Feature extraction called without SAM output")
                    events.append(("features", name))
                    if method == "siglip":
                        events.append(("encoder", method))

            class Encoder:
                def __init__(self, config=None):
                    pass

            modules = {
                "cv2": types.SimpleNamespace(
                    imread=lambda path: events.append(("read", os.path.basename(path))) or image,
                    resize=lambda image, size: image,
                ),
                "torch": types.SimpleNamespace(
                    no_grad=contextlib.nullcontext,
                    cuda=types.SimpleNamespace(is_available=lambda: False),
                ),
                "tqdm": types.SimpleNamespace(tqdm=lambda items, **kwargs: items),
                "feature_extractor": types.SimpleNamespace(FeatureExtractor=Extractor),
                "sam": types.SimpleNamespace(SAMProcessor=Processor),
                "fastSAM": types.SimpleNamespace(FastSAMProcessor=Processor),
                "CLIP": types.SimpleNamespace(
                    OpenCLIPNetwork=Encoder,
                    OpenCLIPNetworkConfig=object,
                ),
                "SigLIP": types.SimpleNamespace(SigLIPNetwork=Encoder),
            }
            argv = [
                script, "--dataset_path", str(dataset),
                "--start_frame", "1", "--end_frame", "2",
                "--segmentation_method", method,
            ]
            argv.extend(extra_args)
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
                with patch.object(sys, "path", [str(ROOT / "preprocessor")] + sys.path):
                    with contextlib.redirect_stdout(io.StringIO()):
                        runpy.run_path(str(ROOT / "preprocessor" / script), run_name="__main__")

            for name in existing:
                self.assertEqual((sam_dir / (name + ".npy")).read_bytes(), b"existing")
            return events

    def test_existing_results_skip_segmentation_but_keep_feature_encoding(self):
        for script in ("run.py", "run_stream.py"):
            for method in ("sam", "fastsam"):
                with self.subTest(script=script, method=method):
                    events = self.run_preprocessor(script, method, existing=["001", "003"])
                    self.assertEqual([event for event in events if event[0] == "init"], [("init", method)])
                    self.assertEqual([event for event in events if event[0] == "read"], [("read", "002.png")])
                    self.assertEqual([event for event in events if event[0] == "segmentation"], [("segmentation", "002")])
                    self.assertEqual([event for event in events if event[0] == "features"], [
                        ("features", "001"), ("features", "002"),
                    ])

    def test_all_existing_results_avoid_loading_segmentation_model(self):
        for script in ("run.py", "run_stream.py"):
            for method in ("sam", "fastsam"):
                with self.subTest(script=script, method=method):
                    events = self.run_preprocessor(script, method, existing=["001", "002"])
                    self.assertEqual(events, [("features", "001"), ("features", "002")])

    def test_sampling_applies_to_segmentation_and_features(self):
        for script in ("run.py", "run_stream.py"):
            with self.subTest(script=script):
                events = self.run_preprocessor(
                    script, "sam", existing=["003"],
                    extra_args=["--end-frame", "5", "--kf-every", "2"],
                )
                self.assertEqual(
                    [event for event in events if event[0] == "segmentation"],
                    [("segmentation", "001"), ("segmentation", "005")],
                )
                self.assertEqual(
                    [event for event in events if event[0] == "features"],
                    [("features", "001"), ("features", "003"), ("features", "005")],
                )

    def test_siglip_encoder_available_in_both_entry_points(self):
        for script in ("run.py", "run_stream.py"):
            with self.subTest(script=script):
                events = self.run_preprocessor(script, "sam", existing=["001", "002"],
                                               extra_args=["--encoder", "siglip"])
                self.assertEqual(events, [
                    ("features", "001"), ("encoder", "siglip"),
                    ("features", "002"), ("encoder", "siglip"),
                ])

    def test_sampling_range_boundaries_and_invalid_interval(self):
        frames = list(range(8))
        self.assertEqual(select_frame_range(frames, 1, 6, 2), [1, 3, 5])
        self.assertEqual(select_frame_range(frames, 1, None, 3), [1, 4, 7])
        self.assertEqual(select_frame_range(frames, 3, 3, 10), [3])
        for interval in (0, -1):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "kf_every must be positive"):
                select_frame_range(frames, 0, None, interval)


if __name__ == "__main__":
    unittest.main()
