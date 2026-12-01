import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import train_pipeline


class PipelineScriptTests(unittest.TestCase):
    def test_orders_stages_and_uses_matching_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data"
            dataset.mkdir()
            sam = root / "sam.pth"
            sam.touch()
            output = root / "output"
            commands = []

            def execute(command):
                commands.append(command)
                if command[1] == "train_abs.py":
                    path = output / "appearance/l/ckpt3"
                    path.mkdir(parents=True)
                    (path / "gaussians.pth").touch()
                    (path / "point_cloud.ply").touch()
                elif command[1] == "train_semantic.py":
                    instance = output / "semantic/l/ckpt4"
                    attention = output / "semantic/l/ckpt_attn5"
                    instance.mkdir(parents=True)
                    attention.mkdir(parents=True)
                    (instance / "gaussians.pth").touch()
                    (attention / "attn_module.pth").touch()

            argv = ["train_pipeline.py", "--dataset", str(dataset), "--output", str(output),
                    "--sam-checkpoint", str(sam), "--finetune-iterations", "3",
                    "--instance-iterations", "4", "--semantic-iterations", "5",
                    "--stream", "--start-frame", "1", "--end-frame", "6", "--kf-every", "2"]
            with patch.object(sys, "argv", argv), patch.object(train_pipeline, "run", side_effect=execute):
                train_pipeline.main()

            self.assertEqual([cmd[1] for cmd in commands], [
                "train_abs.py", "preprocessor/run_stream.py", "train_semantic.py", "-m",
            ])
            self.assertIn(str(output / "appearance/l/ckpt3"), commands[2])
            self.assertIn(str(output / "semantic/l/ckpt4/gaussians.pth"), commands[3])
            self.assertIn(str(output / "semantic/l/ckpt_attn5"), commands[3])
            self.assertEqual(commands[1][commands[1].index("--kf-every") + 1], "2")

    def test_existing_output_and_feed_forward_stop_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sam").touch()
            output = root / "output"
            output.mkdir()
            (output / "existing").touch()
            base = ["train_pipeline.py", "--dataset", str(root), "--output", str(output),
                    "--sam-checkpoint", str(root / "sam")]
            for extra in ([], ["--mode", "feed-forward"]):
                with self.subTest(extra=extra), patch.object(sys, "argv", base + extra), \
                        patch.object(train_pipeline, "run") as run:
                    with self.assertRaises(SystemExit):
                        train_pipeline.main()
                    run.assert_not_called()

    def test_feed_forward_skips_preprocessing_and_invokes_chorus_and_viewer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            commands = []

            def execute(command):
                commands.append(command)
                if command[1] == "train_abs.py":
                    path = output / "appearance/l/ckpt3"
                    path.mkdir(parents=True)
                    (path / "point_cloud.ply").touch()
                elif command[1] == "scripts/feed_forward.py":
                    path = output / "semantic/gaussians_siglip.pth"
                    path.parent.mkdir(parents=True)
                    path.touch()

            argv = ["train_pipeline.py", "--dataset", str(root), "--output", str(output),
                    "--mode", "feed-forward", "--chorus-python", "/other/python",
                    "--chorus-checkpoint", "chorus-model", "--finetune-iterations", "3"]
            with patch.object(sys, "argv", argv), patch.object(train_pipeline, "run", side_effect=execute):
                train_pipeline.main()

            self.assertEqual([cmd[1] for cmd in commands], ["train_abs.py", "scripts/feed_forward.py", "-m"])
            self.assertIn("/other/python", commands[1])
            self.assertIn("chorus-model", commands[1])
            self.assertIn("feed-forward", commands[2])
            self.assertIn(str(output / "semantic/gaussians_siglip.pth"), commands[2])


if __name__ == "__main__":
    unittest.main()
