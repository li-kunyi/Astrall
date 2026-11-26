import tempfile
import unittest
import json
import ast
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

import train
from arguments import ModelParams, OptimizationParams, PipelineParams


class Camera:
    def __init__(self, value, loaded=False, missing=False):
        self.value = value
        self.image_name = str(value)
        self.image_path = f"/images/{value}.png"
        self.missing = missing
        self.original_image = torch.zeros(3, 8, 8) if loaded else None
        self.unloads = 0

    def load_image(self):
        if self.missing:
            raise FileNotFoundError(2, "missing image", self.image_path)
        if self.original_image is None:
            self.original_image = torch.zeros(3, 8, 8)

    def unload_image(self):
        self.unloads += 1
        self.original_image = None


def render_camera(camera, *args, **kwargs):
    return {
        "render": torch.full((3, 8, 8), camera.value),
        "normals": None,
        "visibility_filter": torch.tensor([True]),
    }


class TrainingReportTests(unittest.TestCase):
    def setUp(self):
        self.run = Mock()
        self.opt = SimpleNamespace(
            margin=0, lambda_dssim=0.2, lambda_fft=0.05, frequency_warmup=2000,
            depth_normal_from_iter=7000, densify_until_iter=15000,
        )
        self.dataset = SimpleNamespace(image_mask=False, lf_path="features")

    def test_gaussian_count_written_after_densify_and_prune(self):
        source = Path(train.__file__).read_text()
        module = ast.parse(source)
        training = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "training")
        densify = next(
            node for node in ast.walk(training)
            if isinstance(node, ast.If)
            and any(
                isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "densify_and_prune"
                for stmt in node.body
            )
        )
        class FakeGaussians:
            def __init__(self):
                self.get_xyz = torch.zeros(4, 3)

            def densify_and_prune(self, *args):
                self.get_xyz = torch.zeros(7, 3)

        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(log_dir=directory) as writer:
                context = {
                    "iteration": 500, "opt": SimpleNamespace(
                        densify_from_iter=0, densification_interval=500, densify=True,
                        opacity_reset_interval=1000, densify_grad_threshold=0.1,
                    ),
                    "scene": SimpleNamespace(cameras_extent=1.0), "gaussians": FakeGaussians(),
                    "radii": torch.zeros(4), "tb_writer": writer,
                }
                code = compile(ast.fix_missing_locations(ast.Module(body=[densify], type_ignores=[])), train.__file__, "exec")
                exec(code, context)
                context["iteration"] = 501
                exec(code, context)
            events = EventAccumulator(directory).Reload()
            scalar, = events.Scalars("appearance/gaussian_count")
            self.assertEqual((scalar.step, scalar.value), (500, 7.0))

    def test_timestamped_runs_store_all_effective_parameters_as_text(self):
        fixed_time = datetime(2026, 11, 10, 14, 47, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            parser = ArgumentParser()
            model = ModelParams(parser)
            optimization = OptimizationParams(parser)
            pipeline = PipelineParams(parser)
            parser.add_argument("--test_every", type=int, default=1000)
            args = parser.parse_args(["-m", directory, "--iterations", "123", "--lambda_fft", "0.05"])
            dataset_args = model.extract(args)
            opt_args = optimization.extract(args)
            pipe_args = pipeline.extract(args)
            opt_args.vl_feature_dim = 512
            opt_args.margin = 3
            with patch.object(train, "datetime") as clock:
                clock.now.return_value.astimezone.return_value = fixed_time
                first_dir, run_time = train.prepare_output_and_logger(dataset_args)
                second_dir, _ = train.prepare_output_and_logger(dataset_args)
            self.assertNotEqual(first_dir, second_dir)
            self.assertRegex(Path(first_dir).name, r"^2026-11-10-1447-.+$")
            self.assertRegex(Path(second_dir).name, r"^2026-11-10-1447-.+$")
            self.assertEqual(Path(first_dir).parent, Path(directory) / "tensorboard")
            with SummaryWriter(log_dir=first_dir) as writer:
                train.log_run_parameters(writer, run_time, args, dataset_args, opt_args, pipe_args)
                train.training_report(writer, 100, {"loss": 1.25})
            events = EventAccumulator(first_dir).Reload()
            start = events.Tensors("run/start_time/text_summary")[0]
            self.assertEqual(start.step, 0)
            self.assertEqual(start.tensor_proto.string_val[0].decode(), "2026-11-10T14:47+00:00")
            text = events.Tensors("run/parameters/text_summary")[0]
            content = text.tensor_proto.string_val[0].decode()
            self.assertTrue(content.startswith("```json\n") and content.endswith("\n```"))
            params = json.loads(content[len("```json\n"):-len("\n```")])
            self.assertEqual(params["command_line"], vars(args))
            self.assertEqual(params["model"], vars(dataset_args))
            self.assertEqual(params["optimization"], vars(opt_args))
            self.assertEqual(params["pipeline"], vars(pipe_args))
            self.assertEqual(params["optimization"]["iterations"], 123)
            self.assertEqual(params["optimization"]["lambda_fft"], 0.05)
            self.assertEqual(params["optimization"]["margin"], 3)
            self.assertEqual(events.Scalars("appearance/train/loss")[0].step, 100)
            self.assertIn("model_path=", (Path(directory) / "cfg_args").read_text())

    def test_test_psnr_average_and_preserve_image_lifetimes(self):
        cameras = [Camera(0.2), Camera(0.4, loaded=True)]
        scene = SimpleNamespace(gaussians=object())
        with patch.object(train, "render", side_effect=render_camera), \
             patch.object(train, "appearance_losses", side_effect=AssertionError("PSNR must not compute losses")), \
             patch.object(train, "instance_losses", side_effect=AssertionError("PSNR must not compute instance losses")):
            train.psnr_report(self.run, 1000, "test", cameras, scene, object(), object())
        tag, value, step = self.run.add_scalar.call_args.args
        self.assertEqual(tag, "appearance/test/psnr")
        self.assertEqual(step, 1000)
        self.assertAlmostEqual(
            value,
            (20 * torch.log10(torch.tensor(5.0)) + 20 * torch.log10(torch.tensor(2.5))).item() / 2,
            places=5,
        )
        self.assertEqual([camera.unloads for camera in cameras], [1, 0])

    def test_loss_report_only_records_current_view(self):
        train.training_report(self.run, 100, {"loss": 1.0, "l1_loss": torch.tensor(0.25)})
        self.assertEqual(self.run.add_scalar.call_args_list, [
            call("appearance/train/loss", 1.0, 100),
            call("appearance/train/l1_loss", 0.25, 100),
        ])

    def test_psnr_images_released_on_render_error(self):
        camera = Camera(0.2)
        scene = SimpleNamespace(gaussians=object())
        with patch.object(train, "render", side_effect=RuntimeError("render failed")):
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                train.psnr_report(self.run, 1000, "test", [camera], scene, None, None)
        self.assertEqual(camera.unloads, 1)

    def test_train_and_test_psnr_skip_missing_and_preserve_loaded_images(self):
        train_cameras = [Camera(0.1, loaded=True), Camera(0.2), Camera(0.3, missing=True)]
        test_cameras = [Camera(0.4), Camera(0.5, missing=True), Camera(0.8)]
        scene = SimpleNamespace(gaussians=object())
        with patch.object(train, "render", side_effect=render_camera) as render:
            train.psnr_report(self.run, 1000, "train", train_cameras, scene, None, None)
            train.psnr_report(self.run, 1000, "test", test_cameras, scene, None, None)
        self.assertEqual(self.run.add_scalar.call_count, 2)
        (train_tag, train_psnr, train_step), (test_tag, test_psnr, test_step) = [
            item.args for item in self.run.add_scalar.call_args_list
        ]
        self.assertEqual((train_tag, test_tag), ("appearance/train/psnr", "appearance/test/psnr"))
        self.assertEqual((train_step, test_step), (1000, 1000))
        self.assertAlmostEqual(train_psnr, (20.0 + 20 * torch.log10(torch.tensor(5.0)).item()) / 2, places=5)
        self.assertAlmostEqual(test_psnr,
                               (20 * torch.log10(torch.tensor(2.5)).item() + 20 * torch.log10(torch.tensor(1.25)).item()) / 2, places=5)
        self.assertEqual(render.call_count, 4)
        self.assertIsNotNone(train_cameras[0].original_image)
        self.assertEqual([camera.unloads for camera in train_cameras], [0, 1, 1])
        self.assertEqual([camera.unloads for camera in test_cameras], [1, 1, 1])

    def test_all_missing_images_omit_psnr_without_dividing_by_zero(self):
        scene = SimpleNamespace(gaussians=object())
        train.psnr_report(self.run, 1000, "train", [Camera(0.1, missing=True)], scene, None, None)
        train.psnr_report(self.run, 1000, "test", [Camera(0.2, missing=True)], scene, None, None)
        train.psnr_report(self.run, 1000, "test", [], scene, None, None)
        self.run.add_scalar.assert_not_called()

    def test_missing_non_image_files_are_not_suppressed(self):
        for split in ("train", "test"):
            camera = Camera(0.2)
            camera.load_image = Mock(side_effect=FileNotFoundError(2, "missing depth", "/depth/0.2.png"))
            scene = SimpleNamespace(gaussians=object())
            with self.subTest(split=split), self.assertRaises(FileNotFoundError) as error:
                train.psnr_report(self.run, 1000, split, [camera], scene, None, None)
            self.assertEqual(error.exception.filename, "/depth/0.2.png")
            self.assertEqual(camera.unloads, 1)

    def test_semantic_metrics_are_separate(self):
        vl_loss = torch.tensor(2.0)
        ent_loss = torch.tensor(3.0)
        loss = vl_loss + 0.1 * ent_loss
        train.semantic_report(self.run, 1000, loss, vl_loss, ent_loss)
        entries = {item.args[0]: item.args[1:] for item in self.run.add_scalar.call_args_list}
        self.assertEqual(set(entries), {"semantic/loss", "semantic/vl_loss", "semantic/ent_loss"})
        self.assertAlmostEqual(entries["semantic/loss"][0], 2.3, places=6)
        self.assertEqual(entries["semantic/vl_loss"], (2.0, 1000))
        self.assertEqual(entries["semantic/ent_loss"], (3.0, 1000))
        self.assertEqual(entries["semantic/loss"][1], 1000)

    def test_tensorboard_event_file_contains_correct_tags_values_and_steps(self):
        scene = SimpleNamespace(gaussians=object())
        with tempfile.TemporaryDirectory() as directory:
            with SummaryWriter(log_dir=directory) as writer:
                train.training_report(writer, 100, {"loss": torch.tensor(1.25), "l1_loss": 0.5})
                train.semantic_report(writer, 200, torch.tensor(2.3), torch.tensor(2.0), torch.tensor(3.0))
                with patch.object(train, "render", side_effect=render_camera):
                    train.psnr_report(writer, 1000, "train", [Camera(0.2)], scene, None, None)
                    train.psnr_report(writer, 1000, "test", [Camera(0.4)], scene, None, None)
            events = EventAccumulator(directory).Reload()
            expected = {
                "appearance/train/loss": (100, 1.25),
                "appearance/train/l1_loss": (100, 0.5),
                "appearance/train/psnr": (1000, 20 * torch.log10(torch.tensor(5.0)).item()),
                "appearance/test/psnr": (1000, 20 * torch.log10(torch.tensor(2.5)).item()),
                "semantic/loss": (200, 2.3),
                "semantic/vl_loss": (200, 2.0),
                "semantic/ent_loss": (200, 3.0),
            }
            self.assertEqual(set(events.Tags()["scalars"]), set(expected))
            for tag, (step, value) in expected.items():
                with self.subTest(tag=tag):
                    scalar, = events.Scalars(tag)
                    self.assertEqual(scalar.step, step)
                    self.assertAlmostEqual(scalar.value, value, places=5)

    def test_appearance_loss_uses_same_half_image_patch_and_gradients(self):
        torch.manual_seed(7)
        image = torch.rand(3, 8, 8, requires_grad=True)
        target = torch.rand(3, 8, 8)
        mask = torch.ones(8, 8, dtype=torch.bool)
        mask[:2, :3] = False
        self.opt.margin = 1
        self.opt.depth_normal_from_iter = 1
        self.opt.lambda_normal = 0.05
        self.opt.lambda_scaling = 1.0
        camera = Camera(0.2)
        scaling = torch.tensor([[1.0, 2.0, 3.0], [3.0, 3.0, 3.0]], requires_grad=True)
        gaussians = SimpleNamespace(get_scaling=scaling)
        normals = torch.rand(8, 8, 3, requires_grad=True)
        depth_normals = torch.rand(8, 8, 3)
        package = {"normals": normals, "depth": torch.ones(8, 8),
                   "visibility_filter": torch.tensor([True, False])}
        with patch.object(train, "depth_to_normal", return_value=(depth_normals, None)), \
             patch.object(torch, "randint", side_effect=[torch.tensor(2), torch.tensor(3)]):
            actual, terms = train.appearance_losses(image, target, mask, package, camera, gaussians, self.opt, 1000)
        crop = image[:, 2:6, 3:7]
        gt_crop = target[:, 2:6, 3:7]
        mask_crop = mask[2:6, 3:7]
        l1 = train.l1_loss(crop[:, mask_crop], gt_crop[:, mask_crop])
        expected = 0.8 * l1 + 0.2 * (1 - train.ssim(crop, gt_crop, mask=mask_crop))
        expected = expected + 0.5 * self.opt.lambda_fft * train.fft_high_frequency_loss(crop, gt_crop)
        expected = expected + self.opt.lambda_normal * train.normal_consistency_loss(
            normals[2:6, 3:7], depth_normals[2:6, 3:7],
        )
        visible_scaling = scaling[package["visibility_filter"]]
        expected = expected + torch.abs(visible_scaling - visible_scaling.mean(dim=1).view(-1, 1)).mean()
        self.assertTrue(torch.allclose(actual, expected))
        self.assertEqual(set(terms), {"l1_loss", "fft_loss", "normal_loss", "scaling_loss"})
        actual_grads = torch.autograd.grad(actual, (image, scaling, normals), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (image, scaling, normals))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertTrue(torch.allclose(actual_grad, expected_grad))
        image_gradient = actual_grads[0].clone()
        image_gradient[:, 2:6, 3:7] = 0
        self.assertEqual(image_gradient.abs().sum().item(), 0)
        normal_gradient = actual_grads[2].clone()
        normal_gradient[2:6, 3:7] = 0
        self.assertEqual(normal_gradient.abs().sum().item(), 0)
        self.assertIs(package["rendered_normal"], normals)
        self.assertIs(package["depth_normals"], depth_normals)

    def test_full_image_loss_matches_original_formula_without_sampling(self):
        torch.manual_seed(8)
        image = torch.rand(3, 8, 10, requires_grad=True)
        target = torch.rand_like(image)
        mask = torch.ones(8, 10, dtype=torch.bool)
        mask[2, 3] = False
        self.opt.margin = 1
        self.opt.depth_normal_from_iter = 1
        self.opt.lambda_normal = 0.05
        self.opt.lambda_scaling = 1.0
        normals = torch.rand(8, 10, 3, requires_grad=True)
        depth_normals = torch.rand(8, 10, 3)
        scaling = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
        gaussians = SimpleNamespace(get_scaling=scaling)
        package = {"normals": normals, "depth": torch.ones(1, 8, 10),
                   "visibility_filter": torch.tensor([True])}
        with patch.object(torch, "randint", side_effect=AssertionError("full image should not sample")), \
             patch.object(train, "depth_to_normal", return_value=(depth_normals, None)):
            actual, metrics = train.appearance_losses(
                image, target, mask, package, Camera(0.2), gaussians, self.opt, 1000, full_image=True,
            )
        crop = image[:, 1:-1, 1:-1]
        gt_crop = target[:, 1:-1, 1:-1]
        mask_crop = mask[1:-1, 1:-1]
        l1 = train.l1_loss(crop[:, mask_crop], gt_crop[:, mask_crop])
        expected = 0.8 * l1 + 0.2 * (1 - train.ssim(crop, gt_crop, mask=mask_crop))
        expected += 0.5 * self.opt.lambda_fft * train.fft_high_frequency_loss(image, target)
        expected += self.opt.lambda_normal * train.normal_consistency_loss(normals, depth_normals, margin=1)
        expected += torch.abs(scaling - scaling.mean(dim=1, keepdim=True)).mean()
        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(metrics["l1_loss"], l1))
        actual_grads = torch.autograd.grad(actual, (image, scaling, normals), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (image, scaling, normals))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            self.assertTrue(torch.allclose(actual_grad, expected_grad))

    def test_full_image_mask_excluded_by_margin_raises(self):
        self.opt.margin = 1
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[0, 0] = True
        with self.assertRaisesRegex(ValueError, "Mask has no valid pixels"), \
             patch.object(torch, "randint", side_effect=AssertionError("full image should not sample")):
            train.appearance_losses(torch.zeros(3, 8, 8), torch.zeros(3, 8, 8), mask,
                                    {"normals": None}, Camera(0.2), None, self.opt, 1000, full_image=True)

    def test_random_patch_odd_shape_and_global_margin(self):
        image = torch.rand(3, 11, 13, requires_grad=True)
        target = torch.rand_like(image)
        self.opt.margin = 1
        camera = Camera(0.2)
        with patch.object(torch, "randint", side_effect=[torch.tensor(0), torch.tensor(0)]), \
             patch.object(train, "fft_high_frequency_loss", wraps=train.fft_high_frequency_loss) as fft:
            loss, terms = train.appearance_losses(image, target, None, {"normals": None}, camera, None, self.opt, 1000)
        patch_image, patch_target = fft.call_args.args
        self.assertEqual(patch_image.shape, (3, 5, 6))
        self.assertTrue(torch.equal(patch_image, image[:, :5, :6]))
        self.assertTrue(torch.equal(patch_target, target[:, :5, :6]))
        self.assertTrue(torch.allclose(terms["l1_loss"], train.l1_loss(image[:, 1:5, 1:6], target[:, 1:5, 1:6])))
        loss.backward()
        self.assertEqual(image.grad[:, 5:, :].abs().sum().item(), 0)
        self.assertEqual(image.grad[:, :, 6:].abs().sum().item(), 0)

    def test_empty_random_mask_patch_selects_valid_pixel(self):
        image = torch.rand(3, 8, 8)
        target = torch.rand_like(image)
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[6, 6] = True
        camera = Camera(0.2)
        with patch.object(torch, "randint", side_effect=[
                torch.tensor(0), torch.tensor(0), torch.tensor(0), torch.tensor(3), torch.tensor(3)]):
            loss, terms = train.appearance_losses(image, target, mask, {"normals": None}, camera, None, self.opt, 1000)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.allclose(terms["l1_loss"], train.l1_loss(image[:, 6, 6], target[:, 6, 6])))

    def test_empty_mask_inside_margin_raises(self):
        self.opt.margin = 1
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[0, 0] = True
        with self.assertRaisesRegex(ValueError, "Mask has no valid pixels"):
            train.appearance_losses(torch.zeros(3, 8, 8), torch.zeros(3, 8, 8), mask,
                                    {"normals": None}, Camera(0.2), None, self.opt, 1000)

    def test_patch_positions_can_reach_both_image_corners(self):
        image = torch.ones(3, 8, 10)
        target = torch.zeros_like(image)
        self.opt.lambda_fft = 0
        image[:, :4, :5] = 0.25
        image[:, 4:, 5:] = 0.75
        package = {"normals": None}
        for top, left, expected in ((0, 0, 0.25), (4, 5, 0.75)):
            with self.subTest(top=top, left=left), \
                 patch.object(torch, "randint", side_effect=[torch.tensor(top), torch.tensor(left)]):
                _, terms = train.appearance_losses(
                    image, target, None, package, Camera(0.2), None, self.opt, 1000,
                )
                self.assertAlmostEqual(terms["l1_loss"].item(), expected)

    def test_channel_first_normal_is_cropped_after_layout_conversion(self):
        normals = torch.randn(3, 8, 10, requires_grad=True)
        depth_normals = torch.randn(8, 10, 3)
        gaussians = SimpleNamespace(get_scaling=torch.ones(1, 3))
        package = {"normals": normals, "depth": torch.ones(1, 8, 10),
                   "visibility_filter": torch.tensor([True])}
        self.opt.depth_normal_from_iter = 1
        self.opt.lambda_normal = 0.05
        self.opt.lambda_scaling = 1
        with patch.object(torch, "randint", side_effect=[torch.tensor(1), torch.tensor(2)]), \
             patch.object(train, "depth_to_normal", return_value=(depth_normals, None)):
            _, terms = train.appearance_losses(
                torch.rand(3, 8, 10), torch.rand(3, 8, 10), None, package, Camera(0.2), gaussians, self.opt, 1000,
            )
        expected = train.normal_consistency_loss(normals[:, 1:5, 2:7], depth_normals[1:5, 2:7])
        self.assertTrue(torch.allclose(terms["normal_loss"], expected))
        terms["normal_loss"].backward()
        self.assertEqual(normals.grad[:, :1, :].abs().sum().item(), 0)
        self.assertEqual(normals.grad[:, 5:, :].abs().sum().item(), 0)

    def test_instance_loss_both_feature_modes(self):
        camera = Camera(0.2)
        camera.load_target_feature = Mock(return_value=(
            torch.ones(2, 4, 4), torch.ones(4, 4, dtype=torch.bool), torch.zeros(4, 4),
        ))
        opt = SimpleNamespace(ins_feature_dim=2, use_preprocessed_feature=True, lambda_cons=0.1, lambda_ins=0.2)
        instance = torch.full((2, 4, 4), 0.5, requires_grad=True)
        with patch.object(train, "render", return_value={"render_ins_feature": instance}), \
             patch.object(torch.Tensor, "cuda", lambda tensor: tensor), \
             patch.object(train, "consistency_loss", return_value=torch.tensor(3.0)), \
             patch.object(train, "contrastive_clustering_loss_fast", return_value=torch.tensor(4.0)):
            total, terms = train.instance_losses(camera, None, None, None, self.dataset, opt, "l", None, {})
            self.assertEqual(set(terms), {"ins_loss", "cons_loss"})
            self.assertTrue(torch.allclose(total, 0.1 * terms["cons_loss"] + 0.2 * terms["ins_loss"]))
            opt.use_preprocessed_feature = False
            total, terms = train.instance_losses(camera, None, None, None, self.dataset, opt, "l", None, {})
            self.assertEqual(terms["ins_loss"].item(), 4.0)
            self.assertAlmostEqual(total.item(), 0.4, places=6)


if __name__ == "__main__":
    unittest.main()
