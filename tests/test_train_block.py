import unittest
import os
import tempfile
import weakref
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

import torch
import numpy as np
from PIL import Image

import train_block
from arguments.args_block import OptimizationParams
from utils.vis_utils import visualizer_rgb


class FakeGaussian:
    def __init__(self, sh_degree=3, optimizer_type="default", args=None):
        self.max_sh_degree = sh_degree
        self.active_sh_degree = 2
        self.optimizer_type = optimizer_type
        self.spatial_lr_scale = 1
        self.training_setup = Mock()

    @property
    def get_xyz(self):
        return self._xyz


def make_model(values):
    model = FakeGaussian()
    for name in train_block.GAUSSIAN_ATTRIBUTES:
        setattr(model, name, torch.nn.Parameter(torch.tensor(values, dtype=torch.float32).reshape(-1, 1)))
    return model


class BlockTrainingTests(unittest.TestCase):
    def test_argument_defaults_and_boolean_flags(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        defaults = group.extract(parser.parse_args([]))
        self.assertEqual((defaults.iterations, defaults.num_blocks, defaults.block_iterations,
                          defaults.finetune_iterations), (30000, 16, 30000, 10000))
        self.assertEqual(defaults.block_overlap, 0)
        args = group.extract(parser.parse_args(["--num_blocks", "2", "--block_iterations", "5",
                                                "--densify", "False"]))
        self.assertEqual((args.num_blocks, args.block_iterations, args.densify), (2, 5, False))

    def test_partition_keeps_viewpoints_together_and_balances_groups(self):
        cameras = [SimpleNamespace(image_name=f"{i:03}_cam{j}.png")
                   for i in range(5) for j in range(3)]
        blocks = train_block.partition_viewpoints(list(reversed(cameras)), 2)
        self.assertEqual([len(block) for block in blocks], [9, 6])
        self.assertEqual({camera.image_name[:3] for camera in blocks[0]}, {"000", "001", "002"})
        self.assertEqual({camera.image_name[:3] for camera in blocks[1]}, {"003", "004"})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            train_block.partition_viewpoints(cameras, 6)
        with self.assertRaisesRegex(ValueError, "Expected"):
            train_block.partition_viewpoints([SimpleNamespace(image_name="invalid.png")], 1)
        overlapping = train_block.partition_viewpoints(list(reversed(cameras)), 2, 2)
        self.assertEqual({camera.image_name[:3] for camera in overlapping[0]}
                         & {camera.image_name[:3] for camera in overlapping[1]}, {"001", "002"})
        with self.assertRaisesRegex(ValueError, "block_overlap"):
            train_block.partition_viewpoints(cameras, 2, -1)
        with self.assertRaisesRegex(ValueError, "block_overlap"):
            train_block.partition_viewpoints(cameras, 2, 4)

    def test_visibility_uses_union_and_rejects_empty(self):
        cameras = [object(), object()]
        gaussians = make_model([1, 2, 3])
        def fake_render(camera, batch, *args, **kwargs):
            return {"visibility_filter": batch.get_xyz[:, 0] == (1 if camera is cameras[0] else 3)}

        with patch.object(train_block, "GaussianModel", FakeGaussian), \
             patch.object(train_block, "render", side_effect=fake_render) as render:
            mask = train_block.block_visibility(cameras, gaussians, None, torch.zeros(3), 2)
            self.assertEqual(mask.tolist(), [True, False, True])
            self.assertEqual(render.call_count, 4)
        with patch.object(train_block, "GaussianModel", FakeGaussian), \
             patch.object(train_block, "render", side_effect=lambda camera, batch, *args, **kwargs: {
                 "visibility_filter": torch.zeros(batch.get_xyz.shape[0], dtype=torch.bool)
             }):
            with self.assertRaisesRegex(ValueError, "No Gaussians"):
                train_block.block_visibility(cameras, gaussians, None, torch.zeros(3), 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            train_block.block_visibility(cameras, gaussians, None, torch.zeros(3), 0)

    def test_block_extraction_and_disk_merge(self):
        global_model = make_model([1, 2, 3, 4])
        mask = torch.tensor([False, True, False, True])
        with tempfile.TemporaryDirectory() as output, patch.object(train_block, "GaussianModel", FakeGaussian):
            block = train_block.extract_block_gaussians(global_model, mask, object(), "cpu")
            self.assertEqual(block.get_xyz.flatten().tolist(), [2, 4])
            for name in train_block.GAUSSIAN_ATTRIBUTES:
                setattr(block, name, torch.nn.Parameter(torch.tensor([[20.], [40.], [50.]])))
            path1, path2 = os.path.join(output, "1.pth"), os.path.join(output, "2.pth")
            train_block.save_block(path1, block, "signature", [], False)
            train_block.save_block(path2, block, "signature", [], False)
            merged = train_block.merge_block_gaussians(
                [path1, path2], "signature", [[], []], SimpleNamespace(sh_degree=3),
                SimpleNamespace(optimizer_type="default", gt_depth=False))
            with self.assertRaisesRegex(ValueError, "does not match"):
                train_block.load_block(path1, "other", [], False)
        for name in train_block.GAUSSIAN_ATTRIBUTES:
            self.assertEqual(getattr(global_model, name).flatten().tolist(), [1, 2, 3, 4])
            self.assertEqual(getattr(merged, name).flatten().tolist(), [20, 40, 50, 20, 40, 50])
        global_model.training_setup.assert_not_called()

    def test_block_checkpoint_restores_depth_calibration(self):
        camera = SimpleNamespace(gt_depth_scale=torch.nn.Parameter(torch.tensor(2.)),
                                 gt_depth_shift=torch.nn.Parameter(torch.tensor(3.)))
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block.pth")
            train_block.save_block(path, make_model([1]), "signature", [camera], True)
            with torch.no_grad():
                camera.gt_depth_scale.fill_(1)
                camera.gt_depth_shift.zero_()
            train_block.load_block(path, "signature", [camera], True, restore_depth=False)
            self.assertEqual(camera.gt_depth_scale.item(), 1)
            train_block.load_block(path, "signature", [camera], True)
            self.assertEqual((camera.gt_depth_scale.item(), camera.gt_depth_shift.item()), (2, 3))

    def test_move_gaussians_preserves_values_and_discards_optimizer(self):
        model = make_model([1, 2, 3])
        model.optimizer = torch.optim.Adam([model._xyz])
        model.ins_optimizer = object()
        model._xyz.sum().backward()
        model.optimizer.step()
        before = {name: getattr(model, name).detach().clone() for name in train_block.GAUSSIAN_ATTRIBUTES}
        train_block.move_gaussians(model, "cpu")
        for name, value in before.items():
            self.assertTrue(torch.equal(getattr(model, name), value))
            self.assertIsNone(getattr(model, name).grad)
        self.assertIsNone(model.optimizer)
        self.assertIsNone(model.ins_optimizer)
        for name in train_block.GAUSSIAN_STATS:
            self.assertEqual(getattr(model, name).numel(), 0)

    def test_stage_loss_gating_optimizer_steps_and_densification(self):
        camera = SimpleNamespace(original_image=torch.zeros(3, 2, 2), image_name="a_cam0.png")
        camera.load_image = Mock()
        camera.unload_image = Mock()
        model = make_model([1])
        model.update_learning_rate = Mock()
        model.oneupSHdegree = Mock()
        model.add_densification_stats = Mock()
        model.densify_and_prune = Mock()
        model.reset_opacity = Mock()
        model.max_radii2D = torch.zeros(1)
        model.optimizer = torch.optim.SGD([model._xyz], lr=0.1)
        ins_param = torch.nn.Parameter(torch.tensor(1.0))
        model.ins_optimizer = torch.optim.SGD([ins_param], lr=0.1)
        opt = SimpleNamespace(random_background=False, image_mask=False, depth_normal_from_iter=7000,
                              densify=True, densify_until_iter=3, densify_from_iter=0,
                              densification_interval=1, opacity_reset_interval=1,
                              densify_grad_threshold=0.1, verbose=False)
        dataset = SimpleNamespace(load_all_images=True)
        scene = SimpleNamespace(cameras_extent=1, gaussians=model, getTestCameras=lambda: [])
        render_result = {"render": torch.zeros(3, 2, 2), "visibility_filter": torch.tensor([True]),
                         "radii": torch.tensor([1.]), "viewspace_points": torch.zeros(1, 1, 2)}

        def image_loss(*args, **kwargs):
            return model._xyz.sum(), {}

        with patch.object(train_block, "render", return_value=render_result), \
             patch.object(train_block, "appearance_losses", side_effect=image_loss) as appearance, \
             patch.object(train_block, "load_gt_depth", return_value=torch.ones(1, 2, 2)) as load_depth, \
             patch.object(train_block, "gt_depth_losses", side_effect=lambda *a: (model._xyz.sum(), {})), \
             patch.object(train_block, "instance_losses", side_effect=lambda *a: (ins_param, {})) as instance:
            depth_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.0))], lr=0.1)
            camera.gt_depth_scale = torch.nn.Parameter(torch.tensor(1.0))
            for stage in ("stage1", "stage2", "stage3"):
                train_block.train_stage(scene, model, [camera], dataset, opt, None, torch.zeros(3),
                                        2, stage, "l", depth_optimizer, Mock(), 100, 0, None,
                                        block_index=0 if stage == "stage2" else None)
                expected = 0 if stage == "stage1" else 2
                self.assertEqual(model.add_densification_stats.call_count, expected)
                self.assertEqual(model.densify_and_prune.call_count, expected)
                self.assertEqual(model.reset_opacity.call_count, expected)
        self.assertEqual([call.kwargs["image_only"] for call in appearance.call_args_list],
                         [True, True, False, False, False, False])
        self.assertEqual([call.args[-1] for call in appearance.call_args_list], [1, 2, 1, 2, 1, 2])
        self.assertEqual(load_depth.call_count, 4)
        self.assertEqual(instance.call_count, 2)
        self.assertEqual(model.densify_and_prune.call_count, 2)
        self.assertAlmostEqual(model._xyz.item(), 0.0, places=5)
        self.assertAlmostEqual(ins_param.item(), 0.8, places=5)

    def test_visualizations_are_separate_per_block(self):
        camera = SimpleNamespace(original_image=torch.zeros(3, 4, 4), image_name="a_cam0.png")
        camera.load_image = Mock()
        model = make_model([1])
        model.update_learning_rate = Mock()
        model.optimizer = torch.optim.SGD([model._xyz], lr=0.01)
        instance = torch.nn.Parameter(torch.tensor(1.0))
        model.ins_optimizer = torch.optim.SGD([instance], lr=0.01)
        opt = SimpleNamespace(random_background=False, image_mask=False, densify=False,
                              densify_until_iter=0, verbose=True)
        dataset = SimpleNamespace(load_all_images=True)
        render_result = {"render": torch.zeros(3, 4, 4), "depth": torch.ones(1, 4, 4),
                         "render_ins_feature": None, "depth_normals": torch.zeros(4, 4, 3)}
        with tempfile.TemporaryDirectory() as output:
            scene = SimpleNamespace(model_path=output, gaussians=model)
            with patch.object(train_block, "render", return_value=render_result), \
                 patch.object(train_block, "appearance_losses", side_effect=lambda *a, **k: (model._xyz.sum(), {})), \
                 patch.object(train_block, "instance_losses", side_effect=lambda *a: (instance, {})):
                for stage, index, offset in (("stage1", None, 0), ("stage2", 0, 100),
                                             ("stage2", 1, 200), ("stage3", None, 300)):
                    train_block.train_stage(scene, model, [camera], dataset, opt, None, torch.zeros(3),
                                            100, stage, "l", None, Mock(), 1000, offset, None,
                                            block_index=index)
            files = sorted(str(path.relative_to(output)) for path in Path(output).rglob("*.jpg"))
            self.assertEqual(files, ["log_images/block_1/200.jpg", "log_images/block_2/300.jpg",
                                     "log_images/rgb/100.jpg", "log_images/rgb/400.jpg"])

    def test_visualizer_default_and_block_paths(self):
        render_pkg = {"gt_image": torch.zeros(3, 4, 4), "render": torch.zeros(3, 4, 4),
                      "depth": torch.ones(1, 4, 4), "depth_normals": torch.zeros(4, 4, 3),
                      "render_ins_feature": None}
        with tempfile.TemporaryDirectory() as output:
            visualizer_rgb(render_pkg, 1, output)
            visualizer_rgb(render_pkg, 2, output, subfolder="block_1")
            self.assertTrue((Path(output) / "log_images/rgb/1.jpg").is_file())
            self.assertTrue((Path(output) / "log_images/block_1/2.jpg").is_file())

    def test_visualizer_adds_gt_depth_row_when_available(self):
        render_pkg = {"gt_image": torch.zeros(3, 4, 4), "render": torch.zeros(3, 4, 4),
                      "depth": torch.ones(1, 4, 4), "depth_normals": torch.zeros(4, 4, 3),
                      "gt_depth": torch.ones(1, 4, 4),
                      "gt_depth_normals": torch.zeros(4, 4, 3),
                      "render_ins_feature": None}
        with tempfile.TemporaryDirectory() as output, \
                patch("utils.vis_utils.torchvision.utils.save_image") as save_image:
            gt_depth = render_pkg.pop("gt_depth")
            gt_depth_normals = render_pkg.pop("gt_depth_normals")
            visualizer_rgb(render_pkg, 1, output)
            self.assertEqual(save_image.call_args.args[0].shape, (3, 8, 8))

            render_pkg["gt_depth"] = gt_depth
            render_pkg["gt_depth_normals"] = gt_depth_normals
            visualizer_rgb(render_pkg, 1, output)

        image_to_show = save_image.call_args.args[0]
        self.assertEqual(image_to_show.shape, (3, 12, 8))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat integration")
    def test_three_stage_gpu_smoke(self):
        class Camera:
            def __init__(self, group, number, source_path):
                self.image_name = f"{group:03}_cam{number}.png"
                self.image_path = os.path.join(source_path, "images", self.image_name)
                self.image_width = self.image_height = 32
                self.FoVx = self.FoVy = 1.0
                self.world_view_transform = torch.eye(4, device="cuda")
                self.original_image = torch.full((3, 32, 32), 0.5, device="cuda")
                self.gt_depth_scale = torch.nn.Parameter(torch.tensor(1., device="cuda"))
                self.gt_depth_shift = torch.nn.Parameter(torch.tensor(0., device="cuda"))

            def load_image(self):
                return self.original_image

            def load_target_feature(self, path, height, width, level):
                return (torch.ones(16, height, width, device="cuda"),
                        torch.ones(height, width, dtype=torch.bool, device="cuda"),
                        torch.zeros(height, width, device="cuda"))

        class Scene:
            def __init__(self, dataset, gaussians):
                self.model_path = dataset.model_path
                self.gaussians = gaussians
                self.cameras_extent = 10
                self.cameras = [Camera(group, i, dataset.source_path) for group in range(2) for i in range(3)]
                xyz = torch.tensor([[-0.2, 0, 3], [0.2, 0, 3], [0, 0.2, 3], [100, 0, 3]], device="cuda")
                gaussians._xyz = torch.nn.Parameter(xyz)
                gaussians._features_dc = torch.nn.Parameter(torch.zeros(4, 1, 3, device="cuda"))
                gaussians._features_rest = torch.nn.Parameter(torch.zeros(4, 0, 3, device="cuda"))
                gaussians._scaling = torch.nn.Parameter(torch.full((4, 3), -1.5, device="cuda"))
                gaussians._rotation = torch.nn.Parameter(torch.tensor([[1., 0, 0, 0]] * 4, device="cuda"))
                gaussians._opacity = torch.nn.Parameter(torch.zeros(4, 1, device="cuda"))
                gaussians.max_radii2D = torch.zeros(4, device="cuda")
                gaussians.spatial_lr_scale = 1

            def getTrainCameras(self):
                return self.cameras

            def getTestCameras(self):
                return []

            def save(self, iteration):
                pass

        parser = ArgumentParser()
        group = OptimizationParams(parser)
        opt = group.extract(parser.parse_args([
            "--iterations", "2", "--num_blocks", "2", "--block_iterations", "2",
            "--block_overlap", "1",
            "--finetune_iterations", "2", "--use_mlp", "False", "--verbose", "False",
            "--visibility_batch_size", "2",
            "--densify_from_iter", "0", "--densify_until_iter", "3",
            "--densification_interval", "1", "--densify_grad_threshold", "1000", "--lambda_gt_depth", "0.05",
            "--gt_depth_lr", "0.05",
        ]))
        opt.gt_depth = True
        opt.use_light_refinement = False
        opt.margin = 0
        with tempfile.TemporaryDirectory() as output:
            os.makedirs(os.path.join(output, "depths"))
            for group_id in range(2):
                for i in range(3):
                    Image.fromarray(np.full((32, 32), 3000, dtype=np.uint16)).save(
                        os.path.join(output, "depths", f"{group_id:03}_cam{i}.png")
                    )
            dataset = SimpleNamespace(sh_degree=0, model_path=output, white_background=False,
                                      load_all_images=True, lf_path=output, source_path=output, images="images")
            original_visibility = train_block.block_visibility
            original_extract = train_block.extract_block_gaussians
            original_merge = train_block.merge_block_gaussians
            original_stage = train_block.train_stage
            global_models = []
            initial_global_values = []
            saved_values = []
            stage_optimizers = []
            stage1_refs = []

            def checked_visibility(cameras, gaussians, pipe, background, batch_size):
                self.assertTrue(all(reference() is None for reference in stage1_refs))
                self.assertEqual(gaussians.get_xyz.device.type, "cpu")
                self.assertIsNone(gaussians.optimizer)
                self.assertTrue(all(getattr(gaussians, name).device.type == "cpu"
                                    for name in train_block.GAUSSIAN_ATTRIBUTES))
                if not initial_global_values:
                    initial_global_values.append({name: getattr(gaussians, name).detach().clone()
                                                  for name in train_block.GAUSSIAN_ATTRIBUTES})
                for name, value in initial_global_values[0].items():
                    self.assertTrue(torch.equal(getattr(gaussians, name), value))
                global_models.append(gaussians)
                return original_visibility(cameras, gaussians, pipe, background, batch_size)

            def checked_extract(gaussians, visible, opt, device):
                block = original_extract(gaussians, visible, opt, device)
                self.assertEqual(block.get_xyz.device.type, "cuda")
                self.assertEqual(block.get_xyz.shape[0], 3)
                for name in train_block.GAUSSIAN_ATTRIBUTES:
                    self.assertTrue(torch.equal(getattr(block, name).detach().cpu(),
                                                getattr(gaussians, name).detach()[visible]))
                return block

            def checked_merge(paths, signature, blocks, dataset, opt):
                merged = original_merge(paths, signature, blocks, dataset, opt)
                self.assertEqual(merged.get_xyz.device.type, "cpu")
                self.assertEqual(merged.get_xyz.shape[0], 6)
                saved_values.append({name: getattr(merged, name).detach().clone()
                                     for name in train_block.GAUSSIAN_ATTRIBUTES})
                return merged

            def checked_stage(scene, gaussians, cameras, dataset, opt, pipe, background,
                              iterations, stage, level, depth_optimizer, *args, **kwargs):
                stage_optimizers.append(depth_optimizer)
                if stage == "stage1":
                    stage1_refs.extend([weakref.ref(gaussians.optimizer), weakref.ref(gaussians._xyz)])
                if stage == "stage2":
                    self.assertEqual(global_models[-1].get_xyz.device.type, "cpu")
                    self.assertEqual(gaussians.get_xyz.device.type, "cuda")
                if stage == "stage3":
                    self.assertEqual(gaussians.get_xyz.device.type, "cuda")
                    self.assertFalse(gaussians.optimizer.state)
                    for name, value in saved_values[-1].items():
                        self.assertTrue(torch.equal(getattr(gaussians, name).detach().cpu(), value))
                return original_stage(scene, gaussians, cameras, dataset, opt, pipe, background,
                                      iterations, stage, level, depth_optimizer, *args, **kwargs)

            def interrupt_first_block(*args, **kwargs):
                if args[8] == "stage2":
                    raise RuntimeError("interrupted")
                return original_stage(*args, **kwargs)

            with patch.object(train_block, "Scene", Scene), \
                 patch.object(train_block, "train_stage", side_effect=interrupt_first_block):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    train_block.training(dataset, opt, SimpleNamespace(debug=False), [],
                                         tb_writer=Mock(), test_every=100)
            stage1_file = os.path.join(output, "ckpt2", "gaussians.pth")
            stage1_hash = train_block.file_sha256(stage1_file)
            self.assertTrue(os.path.isdir(os.path.join(output, "stage2_blocks")))
            with patch.object(train_block, "Scene", Scene), \
                 patch.object(train_block, "block_visibility", side_effect=checked_visibility), \
                 patch.object(train_block, "extract_block_gaussians", side_effect=checked_extract), \
                 patch.object(train_block, "merge_block_gaussians", side_effect=checked_merge), \
                 patch.object(train_block, "train_stage", side_effect=checked_stage):
                train_block.training(dataset, opt, SimpleNamespace(debug=False), [],
                                     tb_writer=Mock(), test_every=100)
            self.assertEqual(train_block.file_sha256(stage1_file), stage1_hash)
            self.assertIsNone(stage_optimizers[0])
            self.assertEqual(len({id(optimizer) for optimizer in stage_optimizers[1:]}), 3)
            stage1 = torch.load(os.path.join(output, "ckpt2", "gaussians.pth"), weights_only=False)
            final = torch.load(os.path.join(output, "l", "ckpt2", "gaussians.pth"), weights_only=False)
            self.assertIsNone(stage1[0][10])
            self.assertIsNotNone(final[0][10])
            self.assertTrue(torch.isfinite(final[0][1]).all())
            self.assertTrue(os.path.isfile(os.path.join(output, "l", "ckpt2", "gt_depth_calibration.pth")))

            first_block = os.path.join(output, "stage2_blocks", "block_0001.pth")
            second_block = os.path.join(output, "stage2_blocks", "block_0002.pth")
            first_hash = train_block.file_sha256(first_block)
            saved_depth = torch.load(first_block, weights_only=True)["depth_calibration"]
            os.remove(second_block)
            resumed_stages = []

            def checked_resume(scene, gaussians, cameras, dataset, opt, pipe, background,
                               iterations, stage, level, depth_optimizer, *args, **kwargs):
                resumed_stages.append((stage, kwargs.get("block_index")))
                if stage == "stage1":
                    self.assertEqual(args[4], opt.iterations)
                if stage == "stage2":
                    self.assertEqual(kwargs["block_index"], 1)
                    for camera, (scale, shift) in zip(cameras[:3], saved_depth):
                        torch.testing.assert_close(camera.gt_depth_scale.cpu(), scale)
                        torch.testing.assert_close(camera.gt_depth_shift.cpu(), shift)
                return original_stage(scene, gaussians, cameras, dataset, opt, pipe, background,
                                      iterations, stage, level, depth_optimizer, *args, **kwargs)

            with patch.object(train_block, "Scene", Scene), \
                 patch.object(train_block, "train_stage", side_effect=checked_resume):
                train_block.training(dataset, opt, SimpleNamespace(debug=False), [],
                                     tb_writer=Mock(), test_every=100)
            self.assertEqual(resumed_stages, [("stage1", None), ("stage2", 1), ("stage3", None)])
            self.assertEqual(train_block.file_sha256(first_block), first_hash)
            self.assertTrue(os.path.isfile(second_block))
            opt.block_iterations = 1
            with patch.object(train_block, "Scene", Scene):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    train_block.training(dataset, opt, SimpleNamespace(debug=False), [],
                                         tb_writer=Mock(), test_every=100)

            resumed_output = os.path.join(output, "resumed")
            os.makedirs(resumed_output)
            dataset.model_path = resumed_output
            opt.finetune_iterations = 1
            opt.use_mlp = True
            mlp_updated = []

            def checked_mlp_stage(scene, gaussians, cameras, dataset, opt, pipe, background,
                                  iterations, stage, level, depth_optimizer, *args, **kwargs):
                if stage == "stage3":
                    self.assertIsNotNone(gaussians.mlp)
                    self.assertIn("mlp", [group["name"] for group in gaussians.ins_optimizer.param_groups])
                    before = [parameter.detach().clone() for parameter in gaussians.mlp.parameters()]
                result = original_stage(scene, gaussians, cameras, dataset, opt, pipe, background,
                                        iterations, stage, level, depth_optimizer, *args, **kwargs)
                if stage == "stage3":
                    mlp_updated.append(any(not torch.equal(old, new) for old, new in zip(before, gaussians.mlp.parameters())))
                return result

            with patch.object(train_block, "Scene", Scene), \
                 patch.object(train_block, "train_stage", side_effect=checked_mlp_stage):
                train_block.training(dataset, opt, SimpleNamespace(debug=False), [],
                                     checkpoint=os.path.join(output, "ckpt2"),
                                     tb_writer=Mock(), test_every=100)
            self.assertTrue(os.path.isfile(os.path.join(resumed_output, "l", "ckpt1", "gaussians.pth")))
            self.assertTrue(os.path.isfile(os.path.join(resumed_output, "l", "ckpt1", "mlp.pth")))
            self.assertEqual(mlp_updated, [True])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat visibility")
    def test_chunked_visibility_matches_full_render(self):
        torch.manual_seed(10)
        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([]))
        model = train_block.GaussianModel(0, "default", opt)
        count = 15
        xyz = torch.randn(count, 3, device="cuda")
        xyz[:, 2] += 2
        model._xyz = torch.nn.Parameter(xyz)
        model._features_dc = torch.nn.Parameter(torch.zeros(count, 1, 3, device="cuda"))
        model._features_rest = torch.nn.Parameter(torch.zeros(count, 0, 3, device="cuda"))
        model._scaling = torch.nn.Parameter(torch.full((count, 3), -2., device="cuda"))
        model._rotation = torch.nn.Parameter(torch.tensor([[1., 0, 0, 0]] * count, device="cuda"))
        model._opacity = torch.nn.Parameter(torch.zeros(count, 1, device="cuda"))
        cameras = []
        for offset in (0., 0.7):
            view = torch.eye(4, device="cuda")
            view[3, 0] = offset
            cameras.append(SimpleNamespace(FoVx=1., FoVy=1., image_width=32, image_height=32,
                                           world_view_transform=view))
        background = torch.zeros(3, device="cuda")
        with torch.no_grad():
            expected = torch.zeros(count, dtype=torch.bool, device="cuda")
            for camera in cameras:
                expected |= train_block.render(camera, model, None, background,
                                               render_normals=False)["visibility_filter"]
        train_block.move_gaussians(model, "cpu")
        for batch_size in (1, 4, 20):
            actual = train_block.block_visibility(cameras, model, None, background, batch_size)
            self.assertTrue(torch.equal(actual, expected.cpu()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Gaussian densification")
    def test_single_gaussian_densification_keeps_parameter_dimensions(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        opt = group.extract(parser.parse_args([]))
        model = train_block.GaussianModel(0, "default", opt)
        model.spatial_lr_scale = 1
        model._xyz = torch.nn.Parameter(torch.zeros(1, 3, device="cuda"))
        model._features_dc = torch.nn.Parameter(torch.zeros(1, 1, 3, device="cuda"))
        model._features_rest = torch.nn.Parameter(torch.zeros(1, 0, 3, device="cuda"))
        model._scaling = torch.nn.Parameter(torch.zeros(1, 3, device="cuda"))
        model._rotation = torch.nn.Parameter(torch.tensor([[1., 0, 0, 0]], device="cuda"))
        model._opacity = torch.nn.Parameter(torch.zeros(1, 1, device="cuda"))
        model.max_radii2D = torch.zeros(1, device="cuda")
        model.training_setup(opt)
        model.densify_and_prune(1000, 0.01, 10, None, torch.ones(1, device="cuda"))
        self.assertEqual(model.get_xyz.shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
