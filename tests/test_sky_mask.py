import math
import os
import tempfile
import unittest
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from plyfile import PlyData

import train_abs
import train_block
from arguments.args_block import ModelParams, OptimizationParams
from gaussian_renderer import render
from scene import Scene
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.sky_utils import load_sky_bounds, save_sky_bounds
from utils.graphics_utils import BasicPointCloud


def camera_info(center=(0., 0., 1.)):
    rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    return SimpleNamespace(R=rotation, T=-rotation.T @ np.asarray(center))


class SkyMaskTests(unittest.TestCase):
    def setUp(self):
        self.points = torch.tensor([
            [-5., -4., 0.], [5., 4., 2.], [-5., 4., 1.], [5., -4., 1.],
        ])
        self.cameras = [camera_info(), camera_info((2., 1., 1.5))]

    def test_dome_encloses_points_and_cameras_and_adapts_to_scale(self):
        dome, scale, bounds = GaussianModel._create_sky_dome(
            self.points, self.cameras, torch.tensor(0.1),
        )
        scaled_dome, scaled_scale, scaled_bounds = GaussianModel._create_sky_dome(
            self.points * 10, [camera_info((0., 0., 10.)), camera_info((20., 10., 15.))],
            torch.tensor(1.),
        )
        torch.testing.assert_close(scaled_dome, dome * 10, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(scaled_scale, scale * 10)
        np.testing.assert_allclose(scaled_bounds["center"], np.array(bounds["center"]) * 10)
        self.assertAlmostEqual(scaled_bounds["radius"], bounds["radius"] * 10, places=4)
        center = torch.tensor([0., 0., 0.])
        radii = torch.linalg.vector_norm(dome - center, dim=1)
        torch.testing.assert_close(radii, radii[0].expand_as(radii))
        self.assertGreaterEqual(dome[:, 2].min().item(), 0.)
        self.assertGreater(radii[0].item(), torch.linalg.vector_norm(self.points, dim=1).max().item())
        self.assertAlmostEqual(bounds["radius"], radii[0].item() * 0.9, places=5)
        self.assertGreater(len(dome), 1000)
        self.assertLess(len(dome), 26000)

        coarse, coarse_scale, _ = GaussianModel._create_sky_dome(
            self.points, self.cameras, torch.tensor(1.),
        )
        self.assertLess(len(coarse), len(dome))
        self.assertGreater(coarse_scale, scale)

    def test_invalid_or_ambiguous_up_is_rejected(self):
        inverted = camera_info()
        inverted.R = inverted.R @ np.diag([1., -1., -1.])
        with self.assertRaisesRegex(ValueError, "consistent upward"):
            GaussianModel._create_sky_dome(
                self.points, [camera_info(), inverted], torch.tensor(0.1),
            )
        with self.assertRaisesRegex(ValueError, "non-empty"):
            GaussianModel._create_sky_dome(torch.empty((0, 3)), self.cameras, torch.tensor(0.1))

    def test_argument_and_scene_initialization(self):
        parser = ArgumentParser()
        params = ModelParams(parser)
        self.assertFalse(params.extract(parser.parse_args(["--sky_mask", "False"])).sky_mask)
        self.assertTrue(params.extract(parser.parse_args(["--sky_mask", "True"])).sky_mask)
        with tempfile.TemporaryDirectory() as output:
            os.mkdir(os.path.join(output, "sparse"))
            ply = os.path.join(output, "source.ply")
            with open(ply, "wb") as file:
                file.write(b"ply")
            info = SimpleNamespace(
                ply_path=ply, test_cameras=[camera_info((0., 8., 1.))], train_cameras=self.cameras,
                nerf_normalization={"radius": 1.}, is_nerf_synthetic=False, point_cloud="points",
            )
            args = SimpleNamespace(
                model_path=output, source_path=output, images="images", depths="",
                eval=False, train_test_exp=False, downsample_factor=1, sky_mask=True,
            )
            model = SimpleNamespace(create_from_pcd=Mock(), load_ply=Mock())
            with patch.dict("scene.sceneLoadTypeCallbacks", {"Colmap": Mock(return_value=info)}), \
                    patch("scene.camera_to_JSON", return_value={}), \
                    patch("scene.cameraList_from_camInfos", return_value=[]):
                Scene(args, model, shuffle=False)
                model.create_from_pcd.assert_called_once_with(
                    "points", self.cameras + info.test_cameras, 1., downsample_factor=1, sky_mask=True,
                )
                model.create_from_pcd.reset_mock()
                Scene(args, model, load_iteration=1, shuffle=False)
                model.create_from_pcd.assert_not_called()
                model.load_ply.assert_called_once()

    def test_sky_bounds_checkpoint_round_trip_and_legacy(self):
        bounds = {"center": [1., 2., 3.], "radius": 4.}
        with tempfile.TemporaryDirectory() as output:
            save_sky_bounds(output, bounds)
            self.assertEqual(load_sky_bounds(output, False), bounds)
            save_sky_bounds(output, None)
            self.assertIsNone(load_sky_bounds(output, True, bounds))
            os.remove(os.path.join(output, "sky_bounds.json"))
            with self.assertWarnsRegex(UserWarning, "current input scene"):
                self.assertEqual(load_sky_bounds(output, True, bounds), bounds)
            with self.assertRaises(FileNotFoundError):
                load_sky_bounds(output, True)
            with open(os.path.join(output, "sky_bounds.json"), "w") as file:
                file.write('{"version": 1, "bounds": {"center": [0, 0, 0], "radius": -1}}')
            with self.assertRaisesRegex(ValueError, "Invalid sky boundary"):
                load_sky_bounds(output, True)

    @unittest.skipUnless(torch.cuda.is_available(), "Three-stage training requires CUDA")
    def test_three_stage_outputs_and_resume_use_saved_boundary(self):
        class FakeScene:
            bounds = {"center": [0., 0., 3.], "radius": 3.}

            def __init__(self, dataset, model, camera_resolutions=None):
                self.model_path = dataset.model_path
                self.gaussians = model
                self.sky_bounds = self.bounds
                self.cameras_extent = 10.
                camera = Camera(
                    (32, 32), 0, np.eye(3), np.zeros(3), 1., 1., None, None, None,
                    "000_cam0.png", 0, image_path="unused", image_width=32, image_height=32,
                )
                camera.original_image = torch.full((3, 32, 32), 0.5, device="cuda")
                self.cameras = [camera]
                model._xyz = torch.nn.Parameter(torch.tensor([[0., 0., 3.], [0., 0., 9.]], device="cuda"))
                model._features_dc = torch.nn.Parameter(torch.zeros(2, 1, 3, device="cuda"))
                model._features_rest = torch.nn.Parameter(torch.zeros(2, 0, 3, device="cuda"))
                model._scaling = torch.nn.Parameter(torch.full((2, 3), -2., device="cuda"))
                model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 2, device="cuda"))
                model._opacity = torch.nn.Parameter(torch.zeros(2, 1, device="cuda"))
                model.max_radii2D = torch.zeros(2, device="cuda")
                model.spatial_lr_scale = 1.

            def getTrainCameras(self, resolution=1.0):
                return self.cameras

            def save(self, iteration):
                self.gaussians.save_ply(os.path.join(
                    self.model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply",
                ))

        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--iterations", "1", "--num_blocks", "1", "--block_iterations", "1",
            "--finetune_iterations", "1", "--block_strategy", "opacity", "--densify", "False",
            "--gt_depth", "False", "--use_light_refinement", "False",
            "--random_background", "False", "--verbose", "False",
        ]))
        opt.margin = 0
        bounds = {"center": [0., 0., 3.], "radius": 3.}
        with tempfile.TemporaryDirectory() as output:
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=True,
                source_path=output, resolution=1, sky_mask=True,
            )
            with patch.object(train_abs, "Scene", FakeScene), \
                    patch.object(train_abs, "tqdm", return_value=Mock()):
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                checkpoint = os.path.join(output, "ckpt1")
                self.assertEqual(load_sky_bounds(checkpoint, True), bounds)
                stage1 = torch.load(os.path.join(checkpoint, "gaussians.pth"), weights_only=False)
                self.assertEqual(len(stage1[0][1]), 2)
                final = os.path.join(output, "l", "ckpt1")
                first = torch.load(os.path.join(final, "gaussians.pth"), weights_only=False)
                self.assertEqual(len(first[0][1]), 2)
                self.assertEqual(len(PlyData.read(os.path.join(final, "point_cloud.ply"))["vertex"]), 2)
                self.assertEqual(len(PlyData.read(os.path.join(
                    output, "point_cloud", "iteration_3", "point_cloud.ply",
                ))["vertex"]), 2)

                FakeScene.bounds = {"center": [0., 0., 3.], "radius": 100.}
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                resumed = torch.load(os.path.join(final, "gaussians.pth"), weights_only=False)
                self.assertEqual(len(resumed[0][1]), 2)
                self.assertEqual(load_sky_bounds(final, True), bounds)

        FakeScene.bounds = bounds
        opt.stage1_resolution = opt.stage2_resolution = opt.stage3_resolution = 0
        opt.denoise_gt_image = True
        opt.lambda_wavelet_detail = 0.05
        opt.use_mlp = False
        opt.ins_feature_dim = 2
        opt.ins_feature_lr = 0.01
        opt.lambda_normal = opt.lambda_scaling = 0.
        with tempfile.TemporaryDirectory() as output:
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=True,
                source_path=output, resolution=1, sky_mask=True,
            )
            with patch.object(train_block, "Scene", FakeScene), \
                    patch.object(train_block, "tqdm", return_value=Mock()), \
                    patch.object(train_block, "instance_losses",
                                 side_effect=lambda camera, model, *args: (model._ins_feature.sum() * 0, {})):
                train_block.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                checkpoint = os.path.join(output, "ckpt1")
                final = os.path.join(output, "l", "ckpt1")
                self.assertEqual(load_sky_bounds(checkpoint, True), bounds)
                result = torch.load(os.path.join(final, "gaussians.pth"), weights_only=False)
                self.assertEqual(len(result[0][1]), 2)
                self.assertEqual(len(result[0][9]), 2)
                self.assertEqual(len(result[0][10]), 2)
                self.assertEqual(len(PlyData.read(os.path.join(
                    output, "point_cloud", "iteration_3", "point_cloud.ply",
                ))["vertex"]), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "Gaussian initialization and rendering require CUDA")
    def test_initialized_sky_covers_upward_views(self):
        points = np.array([[x, y, z] for x in (-5., 0., 5.)
                           for y in (-4., 0., 4.) for z in (0., 1., 2.)], dtype=np.float32)
        pcd = BasicPointCloud(points=points, colors=np.full_like(points, 0.5),
                              normals=np.zeros_like(points))
        model = GaussianModel(0)
        model.create_from_pcd(pcd, self.cameras, 10.)
        self.assertEqual(len(model.get_xyz), len(points))
        model.create_from_pcd(pcd, self.cameras, 10., sky_mask=True)
        self.assertGreater(len(model.get_xyz), len(points))
        self.assertEqual(len(model.max_radii2D), len(model.get_xyz))
        self.assertTrue(model._xyz.requires_grad)
        sky_only = torch.arange(len(model.get_xyz), device="cuda") >= len(points)
        for angle in (30, 60, 90):
            elevation = math.radians(angle)
            forward = np.array([0., math.cos(elevation), math.sin(elevation)])
            right = np.array([1., 0., 0.])
            down = np.cross(forward, right)
            rotation = np.stack((right, down, forward), axis=1)
            center = np.array([0., 0., 1.])
            view = np.eye(4)
            view[:3, :3] = rotation.T
            view[:3, 3] = -rotation.T @ center
            camera = SimpleNamespace(
                FoVx=math.radians(40), FoVy=math.radians(40),
                image_width=64, image_height=64,
                world_view_transform=torch.tensor(view.T, dtype=torch.float32, device="cuda"),
            )
            result = render(camera, model, None, torch.zeros(3, device="cuda"),
                            mask=sky_only, render_normals=False)
            self.assertGreater(result["alpha"].min().item(), 0.5, msg=f"elevation={angle}")
        result["render"].mean().backward()
        self.assertGreater(model._features_dc.grad[sky_only].abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
