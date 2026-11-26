import os
import tempfile
import unittest
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData

import train_abs
import train_block
from arguments.args_block import ModelParams, OptimizationParams
from scene import Scene
from utils.camera_utils import loadCam


class StageResolutionTests(unittest.TestCase):
    def test_defaults_and_legacy_trainer_rejection(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        defaults = group.extract(parser.parse_args([]))
        self.assertEqual((defaults.stage1_resolution, defaults.stage2_resolution,
                          defaults.stage3_resolution), (0, 0, 0))
        args = group.extract(parser.parse_args([
            "--stage1_resolution", "8", "--stage2_resolution", "4", "--stage3_resolution", "1",
        ]))
        self.assertEqual((args.stage1_resolution, args.stage2_resolution,
                          args.stage3_resolution), (8, 4, 1))
        with self.assertRaisesRegex(ValueError, "supported by train_abs.py"):
            train_block.training(None, args, None, [])

    def test_depth_calibration_shares_parameters(self):
        def camera(name):
            return SimpleNamespace(
                image_name=name,
                gt_depth_scale=torch.nn.Parameter(torch.tensor(1.)),
                gt_depth_shift=torch.nn.Parameter(torch.tensor(0.)),
            )
        a, b, c = camera("a"), camera("a"), camera("a")
        train_abs.share_depth_calibration([[a], [b], [c]])
        self.assertIs(a.gt_depth_scale, b.gt_depth_scale)
        self.assertIs(a.gt_depth_shift, c.gt_depth_shift)
        with torch.no_grad():
            b.gt_depth_scale.fill_(2.)
        self.assertEqual(c.gt_depth_scale.item(), 2.)
        with self.assertRaisesRegex(ValueError, "differ"):
            train_abs.share_depth_calibration([[a], [camera("b")]])


@unittest.skipUnless(torch.cuda.is_available(), "Camera and gsplat require CUDA")
class StageResolutionGPUTests(unittest.TestCase):
    def test_scene_loads_requested_absolute_resolutions(self):
        with tempfile.TemporaryDirectory() as output:
            os.makedirs(os.path.join(output, "sparse"))
            ply = os.path.join(output, "source.ply")
            with open(ply, "wb") as file:
                file.write(b"ply")
            image_path = os.path.join(output, "image.png")
            Image.new("RGB", (320, 160)).save(image_path)
            info = SimpleNamespace(
                width=320, height=160, depth_path="", image_path=image_path, uid=0,
                R=np.eye(3), T=np.zeros(3), FovX=1., FovY=1., depth_params=None,
                image_name="000_cam0.png", is_test=False,
            )
            scene_info = SimpleNamespace(
                ply_path=ply, test_cameras=[], train_cameras=[info],
                nerf_normalization={"radius": 1.}, is_nerf_synthetic=False, point_cloud=None,
            )
            args = SimpleNamespace(
                model_path=output, source_path=output, images="images", depths="",
                eval=False, train_test_exp=False, resolution=8, data_device="cuda",
                load_all_images=False, downsample_factor=1,
            )
            model = SimpleNamespace(create_from_pcd=Mock())
            with patch.dict("scene.sceneLoadTypeCallbacks", {"Colmap": Mock(return_value=scene_info)}), \
                    patch("scene.camera_to_JSON", return_value={}):
                scene = Scene(args, model, shuffle=False, camera_resolutions=[8, 2, 1, 2])
            self.assertEqual(list(scene.train_cameras), [8, 2, 1])
            self.assertEqual([(scene.getTrainCameras(r)[0].image_width,
                               scene.getTrainCameras(r)[0].image_height)
                              for r in (8, 2, 1)], [(40, 20), (160, 80), (320, 160)])
            self.assertEqual(args.resolution, 8)

    def test_stage_training_and_block_resume_use_requested_resolutions(self):
        class FakeScene:
            def __init__(self, dataset, model, camera_resolutions):
                self.model_path = dataset.model_path
                self.gaussians = model
                self.cameras_extent = 10
                info = SimpleNamespace(
                    width=128, height=128, depth_path="", image_path=dataset.image_path,
                    uid=0, R=np.eye(3), T=np.zeros(3), FovX=1., FovY=1.,
                    depth_params=None, image_name="000_cam0.png", is_test=False,
                )
                self.cameras = {}
                for resolution in set(camera_resolutions):
                    camera_args = SimpleNamespace(
                        resolution=resolution, load_all_images=False, data_device="cuda",
                        train_test_exp=False,
                    )
                    self.cameras[resolution] = [loadCam(camera_args, 0, info, 1.0, False, False)]
                model._xyz = torch.nn.Parameter(torch.tensor([[0.1, 0.1, 3.]], device="cuda"))
                model._features_dc = torch.nn.Parameter(torch.zeros(1, 1, 3, device="cuda"))
                model._features_rest = torch.nn.Parameter(torch.zeros(1, 0, 3, device="cuda"))
                model._scaling = torch.nn.Parameter(torch.full((1, 3), -2., device="cuda"))
                model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]], device="cuda"))
                model._opacity = torch.nn.Parameter(torch.zeros(1, 1, device="cuda"))
                model.max_radii2D = torch.zeros(1, device="cuda")
                model.spatial_lr_scale = 1

            def getTrainCameras(self, resolution):
                return self.cameras[resolution]

            def save(self, iteration):
                pass

        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--iterations", "1", "--num_blocks", "1", "--block_iterations", "1",
            "--block_strategy", "divide",
            "--finetune_iterations", "1", "--stage1_resolution", "8",
            "--stage2_resolution", "4", "--stage3_resolution", "2",
            "--densify", "False", "--gt_depth", "True", "--use_light_refinement", "False",
            "--random_background", "False", "--verbose", "False", "--depth_normal_from_iter", "0",
            "--lambda_gt_depth_normal", "0",
        ]))
        opt.margin = 0
        seen = []
        starting_calibration = []
        original_train = train_abs.train_stage

        def capture_stage(scene, model, cameras, dataset, opt, pipe, bg, iterations,
                          stage, level, depth_optimizer, *args, **kwargs):
            seen.append((stage, cameras[0].image_width, cameras[0].gt_depth_scale))
            starting_calibration.append((stage, cameras[0].gt_depth_scale.item()))
            return original_train(scene, model, cameras, dataset, opt, pipe, bg, iterations,
                                  stage, level, depth_optimizer, *args, **kwargs)

        with tempfile.TemporaryDirectory() as output:
            os.makedirs(os.path.join(output, "images"))
            os.makedirs(os.path.join(output, "depths"))
            image_path = os.path.join(output, "images", "000_cam0.png")
            Image.new("RGB", (128, 128), (128, 128, 128)).save(image_path)
            Image.fromarray(np.full((128, 128), 3000, dtype=np.uint16)).save(
                os.path.join(output, "depths", "000_cam0.png")
            )
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=False,
                source_path=output, images="images", image_path=image_path, resolution=1,
            )
            with patch.object(train_abs, "Scene", FakeScene), \
                    patch.object(train_abs, "train_stage", side_effect=capture_stage), \
                    patch.object(train_abs, "tqdm", return_value=Mock()):
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                block_path = os.path.join(output, "stage2_blocks", "block_0001.pth")
                ply_path = os.path.join(output, "stage2_blocks", "block_0001.ply")
                saved = torch.load(block_path, map_location="cpu", weights_only=True)
                vertices = PlyData.read(ply_path)["vertex"]
                np.testing.assert_allclose(vertices["x"], saved["gaussians"]["_xyz"][:, 0].numpy())
                self.assertEqual(len(vertices), len(saved["gaussians"]["_xyz"]))
                os.remove(ply_path)
                self.assertEqual([(stage, width) for stage, width, _ in seen],
                                 [("stage1", 16), ("stage2", 32), ("stage3", 64)])
                self.assertIs(seen[0][2], seen[1][2])
                self.assertIs(seen[1][2], seen[2][2])
                self.assertNotEqual(seen[2][2].item(), 1.)
                self.assertNotEqual(starting_calibration[-1][1], 1.)
                stage3_start = starting_calibration[-1][1]
                seen.clear()
                starting_calibration.clear()
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                restored = PlyData.read(ply_path)["vertex"]
                np.testing.assert_allclose(restored["x"], saved["gaussians"]["_xyz"][:, 0].numpy())
                self.assertEqual([(stage, width) for stage, width, _ in seen],
                                 [("stage1", 16), ("stage3", 64)])
                self.assertAlmostEqual(starting_calibration[-1][1], stage3_start)
                opt.stage2_resolution = 2
                with self.assertRaisesRegex(ValueError, "does not match"):
                    train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())


if __name__ == "__main__":
    unittest.main()
