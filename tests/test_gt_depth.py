import tempfile
import unittest
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

import train
from arguments import OptimizationParams
from scene.cameras import Camera


def camera(root, name="frame.jpg", height=5, width=5, device="cpu"):
    return SimpleNamespace(
        image_path=str(root / "images" / name),
        image_name=name,
        image_height=height,
        image_width=width,
        gt_depth_scale=torch.nn.Parameter(torch.tensor(1.0, device=device)),
        gt_depth_shift=torch.nn.Parameter(torch.tensor(0.0, device=device)),
    )


class GTDepthTests(unittest.TestCase):
    def setUp(self):
        self.opt = SimpleNamespace(
            margin=0, lambda_gt_depth=0.05, lambda_gt_depth_normal=0.05, gt_depth_lr=0.01,
        )

    def test_loads_nested_16bit_png_and_converts_mm_to_meters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "depths" / "nested" / "frame.png"
            path.parent.mkdir(parents=True)
            Image.fromarray(np.array([[1000, 0], [2500, 65535]], dtype=np.uint16)).save(path)
            view = camera(root, "nested/frame.jpg", height=4, width=4)
            depth = train.load_gt_depth(view, SimpleNamespace(source_path=str(root), images="images"))
            self.assertEqual(depth.shape, (1, 4, 4))
            torch.testing.assert_close(depth[0, ::2, ::2], torch.tensor([[1.0, 0], [2.5, 65.535]]))

    def test_missing_and_invalid_depth_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            view = camera(root)
            dataset = SimpleNamespace(source_path=str(root), images="images")
            with self.assertRaises(FileNotFoundError):
                train.load_gt_depth(view, dataset)
            (root / "depths").mkdir()
            path = root / "depths" / "frame.png"
            Image.fromarray(np.zeros((5, 5), dtype=np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError, "16-bit"):
                train.load_gt_depth(view, dataset)
            Image.fromarray(np.zeros((5, 5), dtype=np.uint16)).save(path)
            with self.assertRaisesRegex(ValueError, "no valid pixels"):
                train.load_gt_depth(view, dataset)

    def test_losses_use_corrected_depth_mask_and_propagate_gradients(self):
        view = camera(Path("/data"))
        with torch.no_grad():
            view.gt_depth_scale.fill_(2.0)
            view.gt_depth_shift.fill_(0.5)
        depth = torch.ones(1, 5, 5)
        depth[0, 0, 0] = 0
        rendered = torch.full((1, 5, 5), 3.0, requires_grad=True)
        normal = torch.zeros(1, 5, 5, 3)
        normal[..., 0] = 1
        normal.requires_grad_()
        image_mask = torch.ones(5, 5, dtype=torch.bool)
        image_mask[0, 1] = False
        derived_normal = torch.zeros(5, 5, 3)
        derived_normal[..., 2] = 1
        with patch.object(train, "depth_to_normal", return_value=(derived_normal, None)) as convert:
            loss, metrics = train.gt_depth_losses(
                view, depth, image_mask, {"depth": rendered, "normals": normal}, self.opt
            )
        torch.testing.assert_close(convert.call_args.args[1], depth * 2 + 0.5)
        self.assertTrue(convert.call_args.kwargs["world_frame"])
        self.assertAlmostEqual(metrics["gt_depth_loss"].item(), 0.5)
        self.assertIn("gt_depth_normal_loss", metrics)
        loss.backward()
        self.assertNotEqual(view.gt_depth_scale.grad.item(), 0)
        self.assertNotEqual(view.gt_depth_shift.grad.item(), 0)
        self.assertEqual(rendered.grad[0, 0, 0].item(), 0)
        self.assertEqual(rendered.grad[0, 0, 1].item(), 0)
        self.assertGreater(rendered.grad[0, 2, 2].item(), 0)
        self.assertEqual(normal.grad[0, 1, 1].abs().sum().item(), 0)
        self.assertGreater(normal.grad[0, 2, 2].abs().sum().item(), 0)

    def test_no_valid_pixels_or_missing_normals_raise(self):
        view = camera(Path("/data"))
        depth = torch.ones(1, 5, 5)
        with self.assertRaisesRegex(ValueError, "No valid depth"):
            train.gt_depth_losses(view, depth, torch.zeros(5, 5, dtype=torch.bool),
                                  {"depth": depth}, self.opt)
        with self.assertRaisesRegex(RuntimeError, "requires rendered normals"):
            train.gt_depth_losses(view, depth, None, {"depth": depth}, self.opt)
        self.opt.lambda_gt_depth_normal = 0
        _, metrics = train.gt_depth_losses(view, depth, None, {"depth": depth}, self.opt)
        self.assertNotIn("gt_depth_normal_loss", metrics)

    def test_calibration_checkpoint_restores_by_name_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = SimpleNamespace(source_path=str(root), images="images")
            first = camera(root, "a.jpg")
            second = camera(root, "b.jpg")
            cameras, optimizer = train.depth_calibration_setup([second, first], dataset, self.opt, None)
            (first.gt_depth_scale * 3 + second.gt_depth_shift).backward()
            optimizer.step()
            train.save_depth_calibration(directory, cameras, optimizer)
            (root / "gaussians.pth").touch()
            new_first, new_second = camera(root, "a.jpg"), camera(root, "b.jpg")
            restored, restored_optimizer = train.depth_calibration_setup(
                [new_first, new_second], dataset, self.opt, directory
            )
            self.assertEqual([key for key, _ in restored], ["a.jpg", "b.jpg"])
            torch.testing.assert_close(new_first.gt_depth_scale, first.gt_depth_scale)
            torch.testing.assert_close(new_second.gt_depth_shift, second.gt_depth_shift)
            self.assertEqual(len(restored_optimizer.state), len(optimizer.state))
            with self.assertRaisesRegex(ValueError, "does not match"):
                train.depth_calibration_setup([new_first], dataset, self.opt, directory)

    def test_default_weights_are_configurable(self):
        parser = ArgumentParser()
        params = OptimizationParams(parser)
        opt = params.extract(parser.parse_args(["--lambda_gt_depth", "0.2",
                                                 "--lambda_gt_depth_normal", "0.3"]))
        self.assertEqual(opt.lambda_gt_depth, 0.2)
        self.assertEqual(opt.lambda_gt_depth_normal, 0.3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required by Camera")
    def test_camera_has_independent_depth_parameters(self):
        view = Camera(
            resolution=(5, 5), colmap_id=1, R=np.eye(3), T=np.zeros(3),
            FoVx=1.0, FoVy=1.0, depth_params=None, image=None, invdepthmap=None,
            image_name="frame.jpg", uid=1, image_width=5, image_height=5, scale=2.0,
        )
        self.assertEqual(view.scale, 2.0)
        self.assertIsInstance(view.gt_depth_scale, torch.nn.Parameter)
        self.assertIsInstance(view.gt_depth_shift, torch.nn.Parameter)
        self.assertEqual(view.gt_depth_scale.item(), 1.0)
        self.assertEqual(view.gt_depth_shift.item(), 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required by training")
    def test_training_updates_and_saves_per_camera_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "depths").mkdir()
            Image.fromarray(np.full((5, 5), 1000, dtype=np.uint16)).save(
                root / "depths" / "frame.png"
            )
            view = camera(root, device="cuda")
            view.original_image = torch.zeros(3, 5, 5, device="cuda")
            view.load_image = Mock()
            gaussian = Mock()
            gaussian.mlp = None
            gaussian.ins_optimizer = None
            rendered_depth = torch.nn.Parameter(torch.tensor(3.0, device="cuda"))
            gaussian.optimizer = torch.optim.Adam([rendered_depth], lr=0.01)
            gaussian.capture_feature.return_value = {}
            scene = Mock()
            scene.getTrainCameras.return_value = [view]
            scene.model_path = directory
            dataset = SimpleNamespace(
                source_path=directory, images="images", sh_degree=0,
                white_background=False, load_all_images=True,
            )
            opt = SimpleNamespace(
                gt_depth=True, gt_depth_lr=0.01, lambda_gt_depth=0.05,
                lambda_gt_depth_normal=0, optimizer_type="default", iterations=2,
                random_background=False, image_mask=False, densify=False,
                densify_until_iter=100, margin=0, verbose=False,
            )
            def fake_render(*args, **kwargs):
                return {
                    "render": torch.zeros(3, 5, 5, device="cuda"),
                    "depth": rendered_depth.expand(1, 5, 5),
                    "viewspace_points": None, "visibility_filter": None, "radii": None,
                }

            with patch.object(train, "GaussianModel", return_value=gaussian), \
                 patch.object(train, "Scene", return_value=scene), \
                 patch.object(train, "render", side_effect=fake_render), \
                 patch.object(train, "appearance_losses", return_value=(0.0, {})):
                train.training(dataset, opt, SimpleNamespace(), [], tb_writer=Mock(),
                               test_every=100)

            self.assertGreater(view.gt_depth_scale.item(), 1)
            self.assertGreater(view.gt_depth_shift.item(), 0)
            for path in (root / "ckpt1", root / "l" / "ckpt2"):
                self.assertTrue((path / "gt_depth_calibration.pth").is_file())
            state = torch.load(root / "l" / "ckpt2" / "gt_depth_calibration.pth",
                               map_location="cpu", weights_only=True)
            torch.testing.assert_close(state["parameters"][0][0], view.gt_depth_scale.cpu())
            self.assertEqual(state["camera_keys"], ["frame.jpg"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required by depth_to_normal")
    def test_real_depth_to_normal_has_gradients_on_cuda(self):
        view = camera(Path("/data"), device="cuda")
        view.FoVx = view.FoVy = 1.0
        view.world_view_transform = torch.eye(4, device="cuda")
        depth = torch.linspace(1, 2, 25, device="cuda").reshape(1, 5, 5)
        rendered = (depth * 1.5).detach().requires_grad_()
        normals = torch.zeros(1, 5, 5, 3, device="cuda")
        normals[..., 2] = -1
        loss, metrics = train.gt_depth_losses(
            view, depth, None, {"depth": rendered, "normals": normals}, self.opt
        )
        normal_grads = torch.autograd.grad(
            metrics["gt_depth_normal_loss"], (view.gt_depth_scale, view.gt_depth_shift),
            retain_graph=True,
        )
        self.assertTrue(all(torch.isfinite(grad) for grad in normal_grads))
        self.assertGreater(abs(normal_grads[1].item()), 1e-8)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(view.gt_depth_scale.grad))
        self.assertTrue(torch.isfinite(view.gt_depth_shift.grad))
        self.assertTrue(torch.isfinite(rendered.grad).all())
        self.assertIn("gt_depth_normal_loss", metrics)


if __name__ == "__main__":
    unittest.main()
