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

    def test_only_feature_cameras_load_images(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("a_feats.npy", "a_seg_map.npy", "a_feats_compressed.npy",
                         "b_feats.npy", "b_seg_map.npy"):
                Path(directory, name).touch()
            cameras = [SimpleNamespace(image_name=name, image_path=name, load_image=Mock())
                       for name in ("a.png", "b.png", "missing.png")]
            dataset = SimpleNamespace(lf_path=directory, load_all_images=True)
            fake_scene = SimpleNamespace(getTrainCameras=lambda: cameras)
            with patch.object(train_semantic, "Scene", return_value=fake_scene) as scene_factory:
                scene = train_semantic.semantic_scene(dataset, object())
                self.assertFalse(scene_factory.call_args.args[0].load_all_images)
                self.assertTrue(dataset.load_all_images)
            sampler = train_semantic.semantic_sampler(scene.getTrainCameras(), dataset, True)
            self.assertEqual(sampler.cameras, cameras[:1])
            cameras[0].load_image.assert_called_once()
            cameras[1].load_image.assert_not_called()
            cameras[2].load_image.assert_not_called()

            for camera in cameras:
                camera.load_image.reset_mock()
            dataset.load_all_images = False
            sampler = train_semantic.semantic_sampler(cameras, dataset)
            self.assertEqual(sampler.cameras, cameras[:2])
            for camera in cameras:
                camera.load_image.assert_not_called()

    def test_compressed_features_are_prepared_for_instance_training(self):
        with tempfile.TemporaryDirectory() as directory:
            opt = SimpleNamespace(use_preprocessed_feature=False, random_init=True, ins_feature_dim=16)
            with patch.object(train_semantic, "clustering") as clustering:
                with self.assertRaisesRegex(ValueError, "No preprocessed feature files"):
                    train_semantic.prepare_semantic_features(directory, opt)
                Path(directory, "a_feats.npy").touch()
                train_semantic.prepare_semantic_features(directory, opt)
                clustering.assert_called_once_with(directory, dim=16, cluster_feat=False)
                clustering.reset_mock()
                Path(directory, "a_feats_compressed.npy").touch()
                train_semantic.prepare_semantic_features(directory, opt)
                clustering.assert_not_called()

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
                attention_dir = Path(directory, "l", "ckpt_attn1")
                self.assertTrue((attention_dir / "attn_module.pth").is_file())
                language_features = torch.load(instance_dir / "lang_feat.pth", map_location="cpu", weights_only=True)
                self.assertFalse((attention_dir / "lang_feat.pth").exists())
                self.assertEqual(language_features.shape, (4, 512))
                self.assertEqual(language_features.dtype, torch.float32)
                self.assertTrue(torch.isfinite(language_features).all())
                config = json.loads((attention_dir / "viewer_config.json").read_text())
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
                    reconstructed = models["attention_weights"].to("cuda") @ models["slots"]
                    torch.testing.assert_close(language_features, reconstructed.cpu())
                    scores = app.score_slot_query(
                        models["attention_weights"], models["slots"], models["slot_basis"],
                        torch.ones(512, device="cuda"), models["negative_embeddings"],
                    )
                    expected_scores = app.score_query(
                        language_features, torch.ones(512, device="cuda"), models["negative_embeddings"],
                    )
                    torch.testing.assert_close(scores, expected_scores, rtol=1e-5, atol=1e-6)
                    self.assertEqual(scores.shape, (4,))
                    self.assertTrue(torch.isfinite(scores).all())
                    args.mode = "feed-forward"
                    args.language_feature_checkpoint = str(instance_dir / "lang_feat.pth")
                    exported_models = app.load_models(args, "cuda:0")
                    torch.testing.assert_close(exported_models["language_features"], language_features)
                    torch.testing.assert_close(exported_models["gaussians"].get_xyz, models["gaussians"].get_xyz)
                    args.mode = "per-scene"

                class FakeSigLIP:
                    def __init__(self, model_path, device):
                        self.device = device

                    def tokenize(self, texts):
                        return torch.ones(len(texts), 2, device=self.device)

                    def encode_text(self, tokens):
                        return torch.ones((len(tokens), 1152), device=self.device)

                siglip_dir = Path(directory, "siglip_attention")
                attention = train_semantic.Attention(
                    feat_dim=16, vl_feat_dim=1152, num_slots=4, hidden_dim=8,
                    vl_slot_dim=1152, use_rgb=False, use_geo=False, random_init=True,
                )
                attention.save(str(siglip_dir))
                config.update(vl_feature_dim=1152, vl_slot_dim=1152)
                (siglip_dir / "viewer_config.json").write_text(json.dumps(config))
                args.attention_checkpoint = str(siglip_dir)
                args.encoder = "siglip"
                args.encoder_checkpoint = "local-siglip"
                with patch.object(app, "SigLIPNetwork", FakeSigLIP):
                    models = app.load_models(args, "cuda:0")
                self.assertIsNone(models["language_features"])
                self.assertEqual(models["attention_weights"].shape, (4, 4))
                self.assertEqual(models["slots"].shape, (4, 1152))
                self.assertEqual(models["negative_embeddings"].shape, (4, 1152))
                scores = app.score_slot_query(
                    models["attention_weights"], models["slots"], models["slot_basis"],
                    torch.ones(1152, device="cuda"), models["negative_embeddings"],
                )
                features = models["attention_weights"].to("cuda") @ models["slots"]
                expected_scores = app.score_query(features, torch.ones(1152, device="cuda"),
                                                  models["negative_embeddings"])
                torch.testing.assert_close(scores, expected_scores, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
