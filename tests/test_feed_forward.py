import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts import feed_forward


def gaussian_params():
    count = 4
    return (
        1, torch.arange(count * 3, dtype=torch.float32).reshape(count, 3),
        torch.arange(count * 3, dtype=torch.float32).reshape(count, 1, 3),
        torch.arange(count * 9, dtype=torch.float32).reshape(count, 3, 3),
        torch.full((count, 3), -2.), torch.tensor([[1., 0., 0., 0.]] * count),
        torch.zeros(count, 1), None, None, None, None,
        torch.zeros(count), torch.zeros(count, 1), torch.zeros(count, 1), {}, 1.,
    )


class FeedForwardTests(unittest.TestCase):
    def test_subprocess_contract_with_simulated_chorus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chorus = root / "chorus"
            chorus.mkdir()
            (chorus / "run_block.py").write_text(
                "import argparse\n"
                "from pathlib import Path\n"
                "from plyfile import PlyData\n"
                "import torch\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--input-root', required=True)\n"
                "p.add_argument('--output-dir', required=True)\n"
                "p.add_argument('--scene-name', required=True)\n"
                "p.add_argument('--block-size', type=int, required=True)\n"
                "p.add_argument('--disable-outlier-filter', action='store_true', required=True)\n"
                "a = p.parse_args()\n"
                "n = len(PlyData.read(a.input_root)['vertex'])\n"
                "torch.save(torch.arange(n).float().unsqueeze(1).expand(n, 1152).clone(), "
                "Path(a.output_dir) / (a.scene_name + '_lang_feat.pt'))\n"
            )
            source = root / "gaussians.pth"
            torch.save((gaussian_params(), 11), source)
            output = root / "semantic.pth"
            with patch.object(feed_forward, "CHORUS_ROOT", chorus):
                feed_forward.run_inference(source, output, sys.executable)
            params, iteration = feed_forward.read_checkpoint(output, feature=True)
            self.assertEqual(iteration, 11)
            torch.testing.assert_close(params[-1][:, 0], torch.arange(4).float())

    def test_ply_preferred_and_pth_fallback_preserve_order_and_parameters(self):
        params = gaussian_params()
        features = torch.arange(4 * 1152, dtype=torch.float32).reshape(4, 1152)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            torch.save((params, 37), source / "gaussians.pth")
            feed_forward.write_ply(source / "point_cloud.ply", params)
            calls = []

            def chorus(command, cwd, check):
                calls.append(command)
                self.assertEqual(cwd, feed_forward.CHORUS_ROOT)
                self.assertTrue(check)
                self.assertIn("--disable-outlier-filter", command)
                ply = Path(command[command.index("--input-root") + 1])
                actual, _ = feed_forward.read_ply(ply)
                for index in range(1, 7):
                    torch.testing.assert_close(actual[index], params[index])
                output = Path(command[command.index("--output-dir") + 1])
                torch.save(features, output / "gaussians_lang_feat.pt")

            with patch.object(feed_forward.subprocess, "run", side_effect=chorus):
                ply_output = root / "ply_output.pth"
                feed_forward.run_inference(source, ply_output, "/chorus/python")
                result, iteration = feed_forward.read_checkpoint(ply_output, feature=True)
                self.assertIsNone(iteration)
                for index in range(1, 7):
                    torch.testing.assert_close(result[index], params[index])
                torch.testing.assert_close(result[-1], features)
                self.assertEqual(Path(calls[-1][calls[-1].index("--input-root") + 1]),
                                 source / "point_cloud.ply")

                (source / "point_cloud.ply").unlink()
                pth_output = root / "pth_output.pth"
                feed_forward.run_inference(source, pth_output, "/chorus/python")
                result, iteration = feed_forward.read_checkpoint(pth_output, feature=True)
                self.assertEqual(iteration, 37)
                for index in range(1, 7):
                    torch.testing.assert_close(result[index], params[index])
                torch.testing.assert_close(result[-1], features)

    def test_rejects_filtered_incomplete_or_invalid_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "gaussians.pth"
            torch.save((gaussian_params(), 1), source)

            def chorus(command, cwd, check):
                output = Path(command[command.index("--output-dir") + 1])
                torch.save(torch.zeros(3, 1152), output / "gaussians_lang_feat.pt")

            with patch.object(feed_forward.subprocess, "run", side_effect=chorus):
                with self.assertRaisesRegex(ValueError, "shape"):
                    feed_forward.run_inference(source, root / "output.pth", "/chorus/python")
                self.assertFalse((root / "output.pth").exists())
            with self.assertRaisesRegex(ValueError, "non-finite"):
                feed_forward.validate_features(torch.full((4, 1152), float("nan")), 4)

            def filtered(command, cwd, check):
                output = Path(command[command.index("--output-dir") + 1])
                np.save(output / "gaussians_lang_feat_index.npy", np.arange(4))

            with patch.object(feed_forward.subprocess, "run", side_effect=filtered):
                with self.assertRaisesRegex(ValueError, "filtered"):
                    feed_forward.run_inference(source, root / "output.pth", "/chorus/python")

    def test_query_scoring_matches_unbatched_computation(self):
        from vis.interactive_feature_viewer.app import score_query

        features = torch.randn(33000, 4)
        positive = torch.randn(1, 4)
        negatives = torch.randn(3, 4)
        actual = score_query(features, positive, negatives)
        normalized = torch.nn.functional.normalize(features, dim=-1)
        positive = torch.nn.functional.normalize(positive, dim=-1)
        negatives = torch.nn.functional.normalize(negatives, dim=-1)
        pos = (normalized @ positive.T).expand(-1, 3)
        neg = normalized @ negatives.T
        expected = torch.softmax(torch.stack((pos, neg), dim=-1) * 10, dim=-1)[..., 0].min(dim=-1).values
        torch.testing.assert_close(actual, expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required by the viewer")
    def test_viewer_loads_feed_forward_checkpoint_and_queries(self):
        from vis.interactive_feature_viewer import app

        class FakeSigLIP:
            def __init__(self, model_path, device):
                self.device = device

            def tokenize(self, texts):
                return torch.ones(len(texts), 2, device=self.device)

            def encode_text(self, tokens):
                return torch.ones((len(tokens), 1152), device=self.device)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory, "semantic.pth")
            features = torch.rand(4, 1152)
            torch.save((gaussian_params() + (features,), 1), checkpoint)
            args = SimpleNamespace(
                mode="feed-forward", gaussian_checkpoint=str(checkpoint),
                siglip_model="siglip2", opacity_threshold=0.05,
            )
            with patch.object(app, "SigLIPNetwork", FakeSigLIP):
                models = app.load_models(args, "cuda:0")
            torch.testing.assert_close(models["language_features"].cpu(), features)
            scores = app.score_query(models["language_features"], torch.ones(1152, device="cuda"),
                                     models["negative_embeddings"])
            self.assertEqual(scores.shape, (4,))
            self.assertTrue(torch.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
