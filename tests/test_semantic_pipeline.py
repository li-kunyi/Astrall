import os
import tempfile
import unittest
import json
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import train_semantic
from arguments import OptimizationParams
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel


class SemanticPipelineTests(unittest.TestCase):
    def test_selects_only_complete_feature_views(self):
        cameras = [SimpleNamespace(image_name=name) for name in ("a", "b", "c")]
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a_feats.npy", "a_seg_map.npy", "a_feats_compressed.npy", "b_feats.npy"):
                Path(directory, name).touch()
            self.assertEqual(train_semantic.semantic_cameras(cameras, directory), cameras[:1])
            self.assertEqual(train_semantic.semantic_cameras(cameras, directory, True), cameras[:1])
            os.remove(Path(directory, "a_feats_compressed.npy"))
            with self.assertRaisesRegex(ValueError, "No training cameras"):
                train_semantic.semantic_cameras(cameras, directory, True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_instance_and_attention_stages_run_consecutively(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        opt = group.extract(parser.parse_args(["--iterations", "1", "--semantic_iterations", "1",
                                               "--slot_num", "4", "--hidden_dim", "8"]))
        opt.verbose = False
        opt.margin = 0
        opt.gt_depth = False
        with tempfile.TemporaryDirectory() as directory:
            feature_dir = Path(directory, "features")
            feature_dir.mkdir()
            np.save(feature_dir / "a_feats.npy", np.random.randn(2, 512).astype(np.float32))
            np.save(feature_dir / "a_feats_compressed.npy", np.random.randn(2, 16).astype(np.float32))
            mask = np.zeros((32, 32), dtype=np.int32)
            mask[:, 16:] = 1
            np.save(feature_dir / "a_seg_map.npy", {"l": mask})

            model = GaussianModel(0, "default", opt)
            model._xyz = torch.nn.Parameter(torch.tensor(
                [[-0.2, 0., 3.], [0.2, 0., 3.], [0., 0.2, 3.], [0., -0.2, 3.]], device="cuda"
            ))
            model._features_dc = torch.nn.Parameter(torch.zeros(4, 1, 3, device="cuda"))
            model._features_rest = torch.nn.Parameter(torch.zeros(4, 0, 3, device="cuda"))
            model._scaling = torch.nn.Parameter(torch.full((4, 3), -1.5, device="cuda"))
            model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 4, device="cuda"))
            model._opacity = torch.nn.Parameter(torch.zeros(4, 1, device="cuda"))
            model.max_radii2D = torch.zeros(4, device="cuda")
            model.spatial_lr_scale = 1.
            model.training_setup(opt)
            source = Path(directory, "source")
            source.mkdir()
            torch.save((model.capture_feature(), 42), source / "gaussians.pth")

            class FakeScene:
                def __init__(self, dataset, gaussians):
                    self.model_path = dataset.model_path
                    self.gaussians = gaussians
                    self.cameras = []
                    for name in ("a", "missing"):
                        camera = Camera(
                            (32, 32), 0, np.eye(3), np.zeros(3), 1., 1., None, None, None,
                            name, 0, image_width=32, image_height=32,
                        )
                        camera.original_image = torch.full((3, 32, 32), 0.5, device="cuda")
                        self.cameras.append(camera)

                def getTrainCameras(self):
                    return self.cameras

                def save(self, iteration):
                    pass

            dataset = SimpleNamespace(
                sh_degree=0, model_path=directory, white_background=False,
                load_all_images=True, lf_path=str(feature_dir),
            )
            pipe = SimpleNamespace(debug=False)
            with patch.object(train_semantic, "Scene", FakeScene):
                train_semantic.training(dataset, opt, pipe, [], checkpoint=str(source), tb_writer=Mock())
                instance_dir = Path(directory, "l", "ckpt1")
                self.assertTrue((instance_dir / "gaussians.pth").is_file())
                self.assertTrue((instance_dir / "mlp.pth").is_file())
                train_semantic.training_semantic(dataset, opt, pipe, [], checkpoint=str(instance_dir),
                                                 tb_writer=Mock())
                self.assertTrue(Path(directory, "l", "ckpt_attn1", "attn_module.pth").is_file())
                config = json.loads(Path(directory, "l", "ckpt_attn1", "viewer_config.json").read_text())
                self.assertEqual(config["ins_feature_dim"], 16)
                self.assertTrue(config["use_mlp"])
                self.assertEqual(config["hidden_dim"], 8)

                from vis.interactive_feature_viewer import app

                class FakeClip(torch.nn.Module):
                    def encode_text(self, tokens):
                        return torch.ones((tokens.shape[0], 512), device=tokens.device)

                args = SimpleNamespace(
                    mode="per-scene", gaussian_checkpoint=str(instance_dir / "gaussians.pth"),
                    attention_checkpoint=str(Path(directory, "l", "ckpt_attn1")),
                    encoder="clip", encoder_checkpoint="", mlp_checkpoint="", opacity_threshold=0.05,
                )
                with patch.object(app.open_clip, "create_model_and_transforms", return_value=(FakeClip(), None, None)), \
                        patch.object(app.open_clip, "get_tokenizer", return_value=lambda text: torch.ones(1, 3)):
                    models = app.load_models(args, "cuda:0")
                    scores = app.score_query(models["language_features"], torch.ones(512, device="cuda"),
                                             models["negative_embeddings"])
                    self.assertEqual(scores.shape, (4,))
                    self.assertTrue(torch.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
