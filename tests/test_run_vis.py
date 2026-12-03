import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_vis


class RunVisTests(unittest.TestCase):
    def test_per_scene_passes_checkpoint_directories_and_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gaussian, mlp, attention = (root / name for name in ("gaussian", "mlp", "attention"))
            for path in (gaussian, mlp, attention):
                path.mkdir()
            (gaussian / "gaussians.pth").touch()
            (mlp / "mlp.pth").touch()
            (attention / "attn_module.pth").touch()
            argv = ["run_vis.py", "--gaussian_dir", str(gaussian), "--mlp_dir", str(mlp),
                    "--attn_dir", str(attention), "--encoder", "CLIP"]
            with patch.object(sys, "argv", argv), patch.object(run_vis, "run") as run:
                run_vis.main()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--mode") + 1], "per-scene")
            self.assertEqual(command[command.index("--gaussian-checkpoint") + 1], str(gaussian / "gaussians.pth"))
            self.assertEqual(command[command.index("--mlp-checkpoint") + 1], str(mlp))
            self.assertEqual(command[command.index("--attention-checkpoint") + 1], str(attention))
            self.assertEqual(command[command.index("--encoder") + 1], "clip")
            with patch.object(sys, "argv", argv[:-2]), patch.object(run_vis, "run") as run:
                run_vis.main()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--encoder") + 1], "clip")

    def test_feed_forward_passes_separate_features_and_siglip_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gaussian.pth").touch()
            (root / "lang_feat.pth").touch()
            argv = ["run_vis.py", "--mode", "feed-forward", "--gaussian-dir", str(root),
                    "--language-feature-dir", str(root), "--encoder", "SigLIP",
                    "--encoder-checkpoint", "local-or-hf/model"]
            with patch.object(sys, "argv", argv), patch.object(run_vis, "run") as run:
                run_vis.main()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--mode") + 1], "feed-forward")
            self.assertEqual(command[command.index("--gaussian-checkpoint") + 1], str(root / "gaussian.pth"))
            self.assertEqual(command[command.index("--language-feature-checkpoint") + 1], str(root / "lang_feat.pth"))
            self.assertEqual(command[command.index("--encoder") + 1], "siglip")
            self.assertEqual(command[command.index("--encoder-checkpoint") + 1], "local-or-hf/model")
            with patch.object(sys, "argv", argv[:-4]), patch.object(run_vis, "run") as run:
                run_vis.main()
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--encoder") + 1], "siglip")

    def test_missing_and_ambiguous_paths_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gaussians.pth").touch()
            base = ["run_vis.py", "--mode", "feed-forward", "--gaussian_dir", str(root)]
            cases = [
                base,
                base + ["--language_feature_dir", str(root)],
                base + ["--language_feature_dir", str(root), "--mlp_dir", str(root)],
            ]
            for argv in cases:
                with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                        patch.object(run_vis, "run") as run:
                    with self.assertRaises(SystemExit):
                        run_vis.main()
                    run.assert_not_called()
            (root / "lang_feat.pth").touch()
            (root / "gaussians_lang_feat.pt").touch()
            with patch.object(sys, "argv", base + ["--language_feature_dir", str(root)]), \
                    patch.object(run_vis, "run") as run:
                with self.assertRaises(SystemExit):
                    run_vis.main()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
