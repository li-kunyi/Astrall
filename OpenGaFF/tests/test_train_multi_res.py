import os
import tempfile
import unittest
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

import train_multi_res
from arguments.args_multi_res import ModelParams, OptimizationParams
from scene.cameras import Camera
from utils.camera_utils import loadCam


class MultiResolutionArgumentsTests(unittest.TestCase):
    def test_resolution_is_automatic_and_multiview_options_are_removed(self):
        parser = ArgumentParser()
        model = ModelParams(parser)
        optimization = OptimizationParams(parser)
        args = parser.parse_args([])
        self.assertEqual(model.extract(args).resolution, 1)
        self.assertEqual(optimization.extract(args).iterations, 10000)
        self.assertFalse(hasattr(args, "num_render_views"))
        self.assertEqual(train_multi_res.RESOLUTIONS, (8, 4, 2, 1))


@unittest.skipUnless(torch.cuda.is_available(), "gsplat requires CUDA")
class MultiResolutionTrainingTests(unittest.TestCase):
    def test_camera_dimensions_follow_resolution_sequence(self):
        args = SimpleNamespace(resolution=1, load_all_images=False, data_device="cuda",
                               train_test_exp=False)
        info = SimpleNamespace(width=320, height=160, depth_path="", image_path="unused",
                               uid=0, R=np.eye(3), T=np.zeros(3), FovX=1., FovY=1.,
                               depth_params=None, image_name="camera", is_test=False)
        dimensions = []
        for resolution in train_multi_res.RESOLUTIONS:
            camera = loadCam(args, 0, info, resolution, False, False)
            dimensions.append((camera.image_width, camera.image_height))
        self.assertEqual(dimensions, [(40, 20), (80, 40), (160, 80), (320, 160)])

    def test_four_resolutions_single_view_densification_and_resume(self):
        class FakeScene:
            def __init__(self, dataset, gaussians, resolution_scales):
                self.model_path = dataset.model_path
                self.cameras_extent = 10
                self.cameras = {}
                for resolution in resolution_scales:
                    self.cameras[resolution] = []
                    for index in range(2):
                        camera = Camera(
                            (32, 32), index, np.eye(3), np.zeros(3), 1., 1.,
                            None, None, None, f"{index}.png", index,
                            image_path=os.path.join(dataset.source_path, "images", f"{index}.png"),
                            image_width=32, image_height=32,
                        )
                        camera.original_image = torch.full((3, 32, 32), 0.5, device="cuda")
                        camera.load_image = Mock()
                        self.cameras[resolution].append(camera)
                gaussians._xyz = torch.nn.Parameter(torch.tensor(
                    [[-0.2, 0., 3.], [0.2, 0., 3.], [0., 0.2, 3.]], device="cuda"))
                gaussians._features_dc = torch.nn.Parameter(torch.zeros(3, 1, 3, device="cuda"))
                gaussians._features_rest = torch.nn.Parameter(torch.zeros(3, 0, 3, device="cuda"))
                gaussians._scaling = torch.nn.Parameter(torch.full((3, 3), -1.5, device="cuda"))
                gaussians._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 3, device="cuda"))
                gaussians._opacity = torch.nn.Parameter(torch.zeros(3, 1, device="cuda"))
                gaussians.max_radii2D = torch.zeros(3, device="cuda")
                gaussians.spatial_lr_scale = 1

            def getTrainCameras(self, resolution):
                return self.cameras[resolution]

            def save(self, iteration):
                pass

        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--iterations", "3", "--gt_depth", "True", "--use_light_refinement", "True",
            "--random_background", "False", "--verbose", "False",
            "--depth_normal_from_iter", "0", "--lambda_gt_depth_normal", "0",
            "--densify_from_iter", "1", "--densify_until_iter", "3",
            "--densification_interval", "1", "--densify_grad_threshold", "-1",
        ]))
        opt.margin = 0
        with tempfile.TemporaryDirectory() as output:
            os.makedirs(os.path.join(output, "depths"))
            for index in range(2):
                Image.fromarray(np.full((32, 32), 3000, dtype=np.uint16)).save(
                    os.path.join(output, "depths", f"{index}.png")
                )
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=True,
                source_path=output, images="images", resolution=8,
            )
            samples = []
            original_render = train_multi_res.render
            original_train = train_multi_res.train_resolution
            optimizer_steps = []
            gaussian_counts = []
            depth_optimizer_steps = []
            light_optimizer_steps = []

            def record_render(camera, *args, **kwargs):
                samples.append(camera.image_name)
                return original_render(camera, *args, **kwargs)

            def record_resolution(*args, **kwargs):
                result = original_train(*args, **kwargs)
                model = args[1]
                optimizer_steps.append((args[7], model.optimizer.state[model._xyz]["step"].item()))
                gaussian_counts.append(model.get_xyz.shape[0])
                depth_optimizer = args[11]
                light_optimizer = args[13]
                depth_optimizer_steps.append(sum(state["step"].item() for state in depth_optimizer.state.values()))
                light_optimizer_steps.append(max(state["step"].item() for state in light_optimizer.state.values()))
                return result

            with patch.object(train_multi_res, "Scene", FakeScene), \
                    patch.object(train_multi_res, "render", side_effect=record_render), \
                    patch.object(train_multi_res, "train_resolution", side_effect=record_resolution), \
                    patch.object(train_multi_res, "tqdm", return_value=Mock()):
                train_multi_res.training(dataset, opt, SimpleNamespace(debug=False), {1, 2}, tb_writer=Mock())
                self.assertEqual(len(samples), 12)
                self.assertEqual([item[0] for item in optimizer_steps], [8, 4, 2, 1])
                self.assertEqual(gaussian_counts[0], 3)
                self.assertGreater(gaussian_counts[1], gaussian_counts[0])
                self.assertTrue(all(b[1] > a[1] for a, b in zip(optimizer_steps, optimizer_steps[1:])))
                self.assertEqual(depth_optimizer_steps, sorted(depth_optimizer_steps))
                self.assertTrue(all(b > a for a, b in zip(light_optimizer_steps, light_optimizer_steps[1:])))
                for resolution in train_multi_res.RESOLUTIONS:
                    path = os.path.join(output, f"resolution_{resolution}", "ckpt3")
                    state = torch.load(os.path.join(path, "multi_res.pth"), weights_only=True)
                    self.assertEqual((state["resolution"], state["iteration"]), (resolution, 3))
                    if resolution == 8:
                        self.assertIsNone(state["strategy_state"])
                    else:
                        self.assertIsNotNone(state["strategy_state"])
                    self.assertTrue(os.path.isfile(os.path.join(path, "gt_depth_calibration.pth")))
                    self.assertTrue(os.path.isfile(os.path.join(path, "light_refinement.pth")))
                    counts = [
                        torch.load(os.path.join(output, f"resolution_{resolution}", f"ckpt{step}",
                                                "gaussians.pth"), weights_only=False)[0][1].shape[0]
                        for step in (1, 2, 3)
                    ]
                    if resolution == 8:
                        self.assertEqual(counts[1], counts[0])
                    else:
                        self.assertGreater(counts[1], counts[0])
                    self.assertEqual(counts[2], counts[1])
                samples.clear()
                optimizer_steps.clear()
                train_multi_res.training(
                    dataset, opt, SimpleNamespace(debug=False), set(), tb_writer=Mock(),
                    checkpoint=os.path.join(output, "resolution_4", "ckpt3"),
                )
                self.assertEqual(len(samples), 6)
                self.assertEqual([item[0] for item in optimizer_steps], [4, 2, 1])
                samples.clear()
                optimizer_steps.clear()
                train_multi_res.training(
                    dataset, opt, SimpleNamespace(debug=False), set(), tb_writer=Mock(),
                    checkpoint=os.path.join(output, "resolution_8", "ckpt1"),
                )
                self.assertEqual(len(samples), 11)
                self.assertEqual([item[0] for item in optimizer_steps], [8, 4, 2, 1])
                with patch.object(train_multi_res, "setup_densification",
                                  side_effect=AssertionError("densification disabled")):
                    opt.densify = False
                    train_multi_res.training(
                        dataset, opt, SimpleNamespace(debug=False), set(), tb_writer=Mock(),
                        checkpoint=os.path.join(output, "resolution_8", "ckpt3"),
                    )


if __name__ == "__main__":
    unittest.main()
