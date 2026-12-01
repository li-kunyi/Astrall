import unittest
import os
import tempfile
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import numpy as np

import train_abs
import train_block
from arguments.args_block import OptimizationParams
from model.light_refinement import LightRefinement


class AbsDensificationTests(unittest.TestCase):
    def test_loads_legacy_block_with_numpy_spatial_scale(self):
        state = {
            "signature": "signature", "merge_format": "spatial_region_v1",
            "region": {}, "depth_calibration": None, "spatial_lr_scale": np.float64(1.0),
        }
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block.pth")
            torch.save(state, path)
            loaded = train_abs.load_block(path, "signature", [], False)
            self.assertEqual(loaded["spatial_lr_scale"], 1.0)

    def test_opacity_strategy_copies_all_and_concatenates_blocks(self):
        class FakeGaussian:
            def __init__(self, sh_degree, optimizer_type, opt):
                self.max_sh_degree = sh_degree
                self.optimizer_type = optimizer_type

            @property
            def get_xyz(self):
                return self._xyz

            def training_setup(self, opt):
                pass

        xyz = torch.tensor([[-1., 0., 0.], [1., 0., 0.]])
        global_model = SimpleNamespace(
            max_sh_degree=0, optimizer_type="default", active_sh_degree=0, spatial_lr_scale=1.,
            **{name: torch.nn.Parameter(xyz.clone() if name == "_xyz" else torch.zeros(2, 1))
               for name in train_abs.GAUSSIAN_ATTRIBUTES},
        )
        opt = SimpleNamespace(block_strategy="opacity", gt_depth=False,
                              optimizer_type="default", ins_feature_dim=16)
        with patch.object(train_abs, "GaussianModel", FakeGaussian):
            block = train_abs.extract_block_gaussians(global_model, slice(None), opt, "cpu")
        torch.testing.assert_close(block._opacity.sigmoid(), torch.full((2, 1), 0.01))
        torch.testing.assert_close(global_model._opacity, torch.zeros(2, 1))
        torch.testing.assert_close(block._xyz, global_model._xyz)
        region = {
            "basis": torch.eye(3)[:, :2], "lower": torch.tensor([-float("inf"), -float("inf")]),
            "upper": torch.tensor([0., float("inf")]),
        }
        block.save_ply = Mock()
        with tempfile.TemporaryDirectory() as output:
            paths = [os.path.join(output, f"block_{index}.pth") for index in range(2)]
            for path in paths:
                train_abs.save_block(path, block, "signature", [], False, region=region)
            model = train_abs.merge_block_gaussians(
                paths, "signature", [[], []], SimpleNamespace(sh_degree=0), opt,
            )
        self.assertEqual(model.get_xyz.shape[0], 4)
        with torch.no_grad():
            model._opacity[0] = 4.
        train_abs.reset_stage3_opacity(model, "opacity")
        torch.testing.assert_close(model.get_opacity, torch.full((4, 1), 0.01))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_opacity_stage3_densifies_only_inside_finetune_window(self):
        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--block_strategy", "opacity", "--densify", "True", "--abs_grad", "False",
            "--finetune_densify_from_iter", "1", "--finetune_densify_until_iter", "3",
            "--densification_interval", "1", "--densify_grad_threshold", "1000",
            "--opacity_lr", "0.00000001", "--use_light_refinement", "False",
            "--random_background", "False", "--verbose", "False",
        ]))
        opt.margin = 0
        model = train_abs.GaussianModel(0, "default", opt)
        model._xyz = torch.nn.Parameter(torch.tensor([[-0.2, 0., 3.], [0.2, 0., 3.]], device="cuda"))
        model._features_dc = torch.nn.Parameter(torch.zeros(2, 1, 3, device="cuda"))
        model._features_rest = torch.nn.Parameter(torch.zeros(2, 0, 3, device="cuda"))
        model._scaling = torch.nn.Parameter(torch.full((2, 3), -3., device="cuda"))
        model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 2, device="cuda"))
        model._opacity = torch.nn.Parameter(torch.logit(torch.tensor([[0.1], [0.01]], device="cuda")))
        model.spatial_lr_scale = 1
        model.max_radii2D = torch.zeros(2, device="cuda")
        model.training_setup(opt)
        camera = SimpleNamespace(
            image_name="camera", image_width=32, image_height=32, FoVx=1., FoVy=1.,
            world_view_transform=torch.eye(4, device="cuda"),
            original_image=torch.full((3, 32, 32), 0.5, device="cuda"), load_image=Mock(),
        )
        counts = []
        original_render = train_abs.render

        def capture_render(camera, gaussians, *args, **kwargs):
            counts.append(gaussians.get_xyz.shape[0])
            return original_render(camera, gaussians, *args, **kwargs)

        with patch.object(train_abs, "render", side_effect=capture_render):
            train_abs.train_stage(
                SimpleNamespace(cameras_extent=10), model, [camera],
                SimpleNamespace(load_all_images=True), opt, SimpleNamespace(debug=False),
                torch.zeros(3, device="cuda"), 3, "stage3", "l", None, Mock(), 100, 0, None,
            )
        self.assertEqual(counts, [2, 2, 1])
        self.assertEqual(model.get_xyz.shape[0], 1)

    def test_spatial_partition_and_merge_keep_only_region_gaussians(self):
        cameras = [
            SimpleNamespace(
                image_name=f"camera_{index}", camera_center=torch.tensor([float(index), 0., 0.]),
                world_view_transform=torch.eye(4),
            )
            for index in range(4)
        ]
        xyz = torch.tensor([[-2., 0., 0.], [0., 0., 0.], [1.5, 0., 0.],
                            [3., 0., 0.], [5., 0., 0.]])
        global_model = SimpleNamespace(get_xyz=xyz)
        blocks, regions = train_abs.partition_spatial_blocks(cameras, global_model, 2)
        self.assertEqual([len(block) for block in blocks], [2, 2])
        ownership = torch.stack([train_abs.gaussian_region_mask(xyz, region) for region in regions])
        self.assertTrue(torch.equal(ownership.sum(dim=0), torch.ones(len(xyz), dtype=torch.long)))
        for block, region in zip(blocks, regions):
            camera_positions = torch.stack([camera.camera_center for camera in block])
            self.assertTrue(train_abs.gaussian_region_mask(camera_positions, region).all())

        with tempfile.TemporaryDirectory() as output:
            paths = []
            for index, region in enumerate(regions):
                block = SimpleNamespace(
                    active_sh_degree=0, spatial_lr_scale=1., save_ply=Mock(),
                    **{name: torch.nn.Parameter(xyz.clone()) for name in train_abs.GAUSSIAN_ATTRIBUTES},
                )
                path = os.path.join(output, f"block_{index}.pth")
                train_abs.save_block(path, block, "signature", blocks[index], False, region=region)
                paths.append(path)
            opt = SimpleNamespace(gt_depth=False, optimizer_type="default", ins_feature_dim=16)
            merged = train_abs.merge_block_gaussians(
                paths, "signature", blocks, SimpleNamespace(sh_degree=0), opt,
            )
        self.assertEqual(merged.get_xyz.shape[0], len(xyz))
        self.assertEqual(sorted(merged.get_xyz[:, 0].tolist()), sorted(xyz[:, 0].tolist()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_pose_gradients_and_multiresolution_synchronization(self):
        from scene.cameras import Camera
        from utils.camera_pose import pose_optimization_setup, step_pose_optimizer

        def camera():
            return Camera(
                (32, 32), 0, torch.eye(3).numpy(), torch.zeros(3).numpy(),
                1., 1., None, None, None, "camera", 0,
                image_width=32, image_height=32,
            )

        first, second = camera(), camera()
        pose_cameras, optimizer = pose_optimization_setup(
            [first], SimpleNamespace(cam_rotation_lr=0.0005, cam_translation_lr=0.0005),
        )
        aliases = train_abs.share_camera_poses([[first], [second]], pose_cameras)
        second._pose_optimization_enabled = True
        pc = SimpleNamespace(
            get_xyz=torch.tensor([[0.2, 0.1, 3.], [-0.5, 0.4, 4.]], device="cuda"),
            get_opacity=torch.tensor([[0.8], [0.7]], device="cuda"),
            get_scaling=torch.full((2, 3), 0.2, device="cuda"),
            get_rotation=torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]], device="cuda"),
            get_features=torch.ones((2, 1, 3), device="cuda"), active_sh_degree=0,
        )
        initial = first.world_view_transform.clone()
        image = train_abs.render(second, pc, None, torch.zeros(3, device="cuda"),
                                 render_normals=False)["render"]
        (image * torch.arange(32, device="cuda").view(1, 1, 32)).sum().backward()
        second._pose_optimization_enabled = False
        step_pose_optimizer([second], optimizer)
        for alias in aliases[second.image_name]:
            if alias is not second:
                matrix = second._world_view_transform.T
                alias.update_RT(matrix[:3, :3], matrix[:3, 3])
        self.assertFalse(torch.equal(initial, first.world_view_transform))
        torch.testing.assert_close(first.world_view_transform, second.world_view_transform)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_multiple_spatial_blocks_save_and_resume(self):
        from scene.cameras import Camera

        class FakeScene:
            def __init__(self, dataset, model, camera_resolutions=None):
                self.model_path = dataset.model_path
                self.gaussians = model
                self.cameras_extent = 10
                self.cameras = []
                for index, position in enumerate((-0.15, 0.15)):
                    camera = Camera(
                        (32, 32), index, torch.eye(3).numpy(),
                        torch.tensor([-position, 0., 0.]).numpy(),
                        1., 1., None, None, None, f"camera_{index}", index,
                        image_width=32, image_height=32,
                    )
                    camera.original_image = torch.full((3, 32, 32), 0.5, device="cuda")
                    self.cameras.append(camera)
                model._xyz = torch.nn.Parameter(torch.tensor(
                    [[-0.15, 0., 3.], [0.15, 0., 3.]], device="cuda",
                ))
                model._features_dc = torch.nn.Parameter(torch.zeros(2, 1, 3, device="cuda"))
                model._features_rest = torch.nn.Parameter(torch.zeros(2, 0, 3, device="cuda"))
                model._scaling = torch.nn.Parameter(torch.full((2, 3), -3., device="cuda"))
                model._rotation = torch.nn.Parameter(torch.tensor(
                    [[1., 0., 0., 0.]] * 2, device="cuda",
                ))
                model._opacity = torch.nn.Parameter(torch.zeros(2, 1, device="cuda"))
                model.max_radii2D = torch.zeros(2, device="cuda")
                model.spatial_lr_scale = 1

            def getTrainCameras(self, resolution=1.0):
                return self.cameras

            def save(self, iteration):
                pass

        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--iterations", "1", "--num_blocks", "2", "--block_iterations", "1",
            "--block_strategy", "divide",
            "--finetune_iterations", "1", "--densify", "False", "--gt_depth", "False",
            "--use_light_refinement", "False", "--random_background", "False",
            "--verbose", "False", "--lambda_normal", "0", "--lambda_scaling", "0",
        ]))
        opt.margin = 0
        with tempfile.TemporaryDirectory() as output:
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=True,
                lf_path=output, source_path=output, resolution=1,
            )
            with patch.object(train_abs, "Scene", FakeScene):
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                paths = [os.path.join(output, "stage2_blocks", f"block_{i:04d}.pth")
                         for i in (1, 2)]
                states = [torch.load(path, weights_only=True) for path in paths]
                self.assertEqual([len(state["gaussians"]["_xyz"]) for state in states], [2, 2])
                self.assertEqual(
                    [train_abs.gaussian_region_mask(state["gaussians"]["_xyz"], state["region"]).sum().item()
                     for state in states], [1, 1],
                )
                final_path = os.path.join(output, "l", "ckpt1")
                final_model = torch.load(os.path.join(final_path, "gaussians.pth"), weights_only=False)
                self.assertEqual(final_model[0][1].shape[0], 2)
                self.assertTrue(os.path.isfile(os.path.join(final_path, "point_cloud.ply")))
                hashes = [train_abs.file_sha256(path) for path in paths]
                with patch.object(train_abs, "block_visibility", side_effect=AssertionError("retrained")):
                    train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                self.assertEqual([train_abs.file_sha256(path) for path in paths], hashes)
                final_poses = torch.load(os.path.join(final_path, "camera_poses.pth"), weights_only=True)
                for actual, expected in zip(
                        final_poses["world_to_camera"], states[-1]["camera_poses"]["world_to_camera"]):
                    torch.testing.assert_close(actual, expected)

        opt.block_strategy = "opacity"
        with tempfile.TemporaryDirectory() as output:
            dataset = SimpleNamespace(
                sh_degree=0, model_path=output, white_background=False, load_all_images=True,
                lf_path=output, source_path=output, resolution=1,
            )
            initial_blocks = []
            initial_stage3 = []
            extract = train_abs.extract_block_gaussians
            reset = train_abs.reset_stage3_opacity

            def capture_block(*args):
                block = extract(*args)
                initial_blocks.append(block.get_opacity.detach().cpu().clone())
                return block

            def capture_stage3(*args):
                reset(*args)
                initial_stage3.append(args[0].get_opacity.detach().cpu().clone())

            with patch.object(train_abs, "Scene", FakeScene), \
                    patch.object(train_abs, "block_visibility", side_effect=AssertionError("visibility used")), \
                    patch.object(train_abs, "extract_block_gaussians", side_effect=capture_block), \
                    patch.object(train_abs, "reset_stage3_opacity", side_effect=capture_stage3):
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                paths = [os.path.join(output, "stage2_blocks", f"block_{i:04d}.pth")
                         for i in (1, 2)]
                self.assertEqual(len(initial_blocks), 2)
                for opacity in initial_blocks:
                    torch.testing.assert_close(opacity, torch.full((2, 1), 0.01))
                torch.testing.assert_close(initial_stage3[0], torch.full((4, 1), 0.01))
                hashes = [train_abs.file_sha256(path) for path in paths]
                opt.finetune_densify_from_iter = 10
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                self.assertEqual(len(initial_blocks), 2)
                self.assertEqual([train_abs.file_sha256(path) for path in paths], hashes)
                opt.block_strategy = "divide"
                with self.assertRaisesRegex(ValueError, "does not match"):
                    train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())

    def test_partition_viewpoints_uses_top_view_and_balances_camera_counts(self):
        gaussians = SimpleNamespace(get_xyz=torch.zeros(1, 3))
        cameras = []
        for index, angle in enumerate((0, torch.pi / 2, torch.pi, 3 * torch.pi / 2)):
            position = torch.tensor([torch.cos(torch.tensor(angle)), 0.0,
                                     torch.sin(torch.tensor(angle))])
            for camera_index in range(3):
                cameras.append(SimpleNamespace(
                    image_name=f"{index:03}_cam{camera_index}.png",
                    camera_center=position,
                    world_view_transform=torch.eye(4),
                ))

        blocks = train_abs.partition_viewpoints(cameras, gaussians, 2)

        self.assertEqual([len(block) for block in blocks], [6, 6])
        block_groups = [
            {camera.image_name[:3] for camera in block} for block in blocks
        ]
        self.assertEqual([len(groups) for groups in block_groups], [2, 2])
        for block, groups in zip(blocks, block_groups):
            for group in groups:
                camera_indices = {
                    camera.image_name.split("_cam")[1].split(".")[0]
                    for camera in block if camera.image_name.startswith(group)
                }
                self.assertEqual(camera_indices, {"0", "1", "2"})
        self.assertEqual(block_groups[0] | block_groups[1], {"000", "001", "002", "003"})
        self.assertEqual(len(block_groups[0] & block_groups[1]), 0)
        for groups in block_groups:
            indices = [int(group) for group in groups]
            self.assertIn((indices[0] - indices[1]) % 4, (1, 3))

        weighted_cameras = []
        for index, (angle, count) in enumerate(zip(
                (0, torch.pi / 2, torch.pi, 3 * torch.pi / 2), (3, 3, 1, 1))):
            position = torch.tensor([torch.cos(torch.tensor(angle)), 0.0,
                                     torch.sin(torch.tensor(angle))])
            weighted_cameras.extend(SimpleNamespace(
                image_name=f"{index:03}_cam{camera_index}.png",
                camera_center=position,
                world_view_transform=torch.eye(4),
            ) for camera_index in range(count))
        weighted_blocks = train_abs.partition_viewpoints(
            weighted_cameras, gaussians, 2,
        )
        weighted_sizes = [len(block) for block in weighted_blocks]
        self.assertLessEqual(max(weighted_sizes) - min(weighted_sizes), 2)

    def test_gravity_axis_falls_back_to_planar_camera_trajectory(self):
        rotations = (
            torch.eye(3),
            torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
        )
        positions = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, -1.0, 0.0))
        cameras = []
        for rotation, position in zip(rotations, positions):
            camera_to_world = torch.eye(4)
            camera_to_world[:3, :3] = rotation
            camera_to_world[:3, 3] = torch.tensor(position)
            world_to_camera = torch.linalg.inv(camera_to_world)
            cameras.append(SimpleNamespace(
                camera_center=torch.tensor(position),
                world_view_transform=world_to_camera.T,
            ))

        gravity = train_abs._estimate_gravity_axis(cameras)

        self.assertAlmostEqual(abs(gravity[2]), 1.0, places=6)

    def test_occlusion_filter_excludes_gaussians_behind_rendered_depth(self):
        camera = SimpleNamespace(
            world_view_transform=torch.eye(4),
            image_width=8, image_height=8, FoVx=torch.pi / 2, FoVy=torch.pi / 2,
        )
        gaussians = SimpleNamespace(
            get_xyz=torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]),
            get_rotation=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
            get_scaling=torch.full((2, 3), 0.1),
        )
        render_package = {
            "visibility_filter": torch.ones(2, dtype=torch.bool),
            "depth": torch.full((1, 8, 8), 2.0),
            "alpha": torch.ones(8, 8),
        }

        visible = train_abs._filter_occluded_gaussians(camera, gaussians, render_package)

        self.assertEqual(visible.tolist(), [True, False])
        render_package["alpha"].fill_(0.5)
        self.assertEqual(
            train_abs._filter_occluded_gaussians(camera, gaussians, render_package).tolist(),
            [True, True],
        )

    def test_occlusion_filter_relaxes_tolerance_at_greater_depths(self):
        camera = SimpleNamespace(
            world_view_transform=torch.eye(4),
            image_width=8, image_height=8, FoVx=torch.pi / 2, FoVy=torch.pi / 2,
        )
        gaussians = SimpleNamespace(
            get_xyz=torch.tensor([[-1.25, 0., 2.5], [0., 0., 10.5], [0., 0., 12.]]),
            get_rotation=torch.tensor([[1., 0., 0., 0.]] * 3),
            get_scaling=torch.full((3, 3), 0.1),
        )
        depth = torch.full((1, 8, 8), 10.)
        depth[0, 4, 2] = 2.
        package = {
            "visibility_filter": torch.ones(3, dtype=torch.bool),
            "depth": depth,
            "alpha": torch.ones(8, 8),
        }

        self.assertEqual(
            train_abs._filter_occluded_gaussians(camera, gaussians, package).tolist(),
            [False, True, False],
        )
        self.assertEqual(
            train_abs._filter_occluded_gaussians(camera, gaussians, package, 0.).tolist(),
            [False, False, False],
        )
        for invalid in (-0.1, float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "visibility_depth_tolerance"):
                train_abs._filter_occluded_gaussians(camera, gaussians, package, invalid)

    def test_visibility_depth_tolerance_changes_block_signature(self):
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "stage1.pth")
            with open(path, "wb") as file:
                file.write(b"stage1")
            dataset = SimpleNamespace()
            pipe = SimpleNamespace(debug=False)
            default = train_abs.block_run_signature(
                path, [], dataset, SimpleNamespace(), pipe,
            )
            explicit = train_abs.block_run_signature(
                path, [], dataset, SimpleNamespace(visibility_depth_tolerance=0.1), pipe,
            )
            changed = train_abs.block_run_signature(
                path, [], dataset, SimpleNamespace(visibility_depth_tolerance=0.2), pipe,
            )
        self.assertEqual(default, explicit)
        self.assertNotEqual(default, changed)

    def test_block_visibility_moves_gaussians_to_render_device_and_back(self):
        class FakeGaussians:
            def __init__(self):
                self._xyz = torch.nn.Parameter(torch.zeros(3, 3))
                for name in train_abs.GAUSSIAN_ATTRIBUTES:
                    if name != "_xyz":
                        setattr(self, name, torch.nn.Parameter(torch.zeros(3, 1)))
                self.optimizer = None
                self.ins_optimizer = None
                for name in train_abs.GAUSSIAN_STATS:
                    setattr(self, name, torch.empty(0))

            @property
            def get_xyz(self):
                return self._xyz

            @property
            def get_rotation(self):
                return torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(3, 4)

            @property
            def get_scaling(self):
                return torch.full((3, 3), 0.1)

        cameras = [
            SimpleNamespace(
                image_width=2, image_height=2, FoVx=torch.pi / 2, FoVy=torch.pi / 2,
                world_view_transform=torch.eye(4), camera_center=torch.zeros(3),
            )
            for _ in range(2)
        ]
        gaussians = FakeGaussians()
        moves = []
        current_device = [None]

        def fake_move(model, device):
            moves.append(device)
            current_device[0] = device

        def fake_render(camera, model, pipe, background, **kwargs):
            self.assertEqual(current_device[0], background.device)
            return {"visibility_filter": torch.tensor(
                [camera is cameras[0], camera is cameras[1], False],
                device=background.device,
            ), "depth": torch.zeros(1, 2, 2), "alpha": torch.zeros(2, 2)}

        with patch.object(train_abs, "move_gaussians", side_effect=fake_move), \
                patch.object(train_abs, "render", side_effect=fake_render):
            visible = train_abs.block_visibility(
                cameras, gaussians, None, torch.zeros(3),
            )

        self.assertEqual(moves, [torch.device("cpu"), "cpu"])
        self.assertEqual(visible.tolist(), [True, True, False])
        self.assertEqual(current_device[0], "cpu")

    def test_texture_scores_suppress_noise_and_retain_structured_detail(self):
        x = torch.arange(128, dtype=torch.float32)
        texture = (0.5 + 0.16 * torch.sin(2 * torch.pi * x / 16)).repeat(128, 1)
        noise = torch.randn(128, 128, generator=torch.Generator().manual_seed(17)) * 0.16
        flat_noise = (0.5 + noise).clamp(0, 1)
        noisy_texture = (texture + noise).clamp(0, 1)

        score = train_abs.texture_score
        clean_score = score(texture, None, "clean")
        noise_score = score(flat_noise, None, "noise")
        noisy_score = score(noisy_texture, None, "noisy texture")
        self.assertLess(noise_score, clean_score * 0.35)
        self.assertGreater(noisy_score, noise_score * 2)
        self.assertGreater(noisy_score, clean_score * 0.3)

        cameras = [
            SimpleNamespace(image_name=name, original_image=image.repeat(3, 1, 1),
                            load_image=Mock())
            for name, image in (("noise", flat_noise), ("texture", texture))
        ]
        weights = train_abs.texture_weights_for_cameras(
            cameras, SimpleNamespace(load_all_images=True),
            SimpleNamespace(image_mask=False, margin=0),
        )
        self.assertLess(weights[id(cameras[0])], weights[id(cameras[1])])

    def test_texture_score_excludes_masked_pixels_from_smoothing(self):
        x = torch.arange(32, dtype=torch.float32)
        image = (0.5 + 0.2 * torch.sin(2 * torch.pi * x / 12)).repeat(32, 1)
        mask = torch.zeros_like(image, dtype=torch.bool)
        mask[4:28, 4:28] = True
        changed = image.clone()
        changed[~mask] = 100
        self.assertAlmostEqual(
            train_abs.texture_score(image, mask, "original"),
            train_abs.texture_score(changed, mask, "changed"),
            places=7,
        )

    def test_texture_weights_use_masked_gradients_and_percentile_ties(self):
        def camera(name, amplitude):
            image = torch.tensor([[0.0, amplitude], [0.0, amplitude]]).repeat(3, 1, 1)
            return SimpleNamespace(image_name=name, original_image=image, load_image=Mock(),
                                   unload_image=Mock())

        cameras = [camera("flat", 0), camera("medium_a", 0.4),
                   camera("medium_b", 0.4), camera("rich", 1.0)]
        dataset = SimpleNamespace(load_all_images=False)
        opt = SimpleNamespace(image_mask=False, margin=0)
        weights = train_abs.texture_weights_for_cameras(cameras, dataset, opt)
        self.assertAlmostEqual(weights[id(cameras[0])], 0.1)
        self.assertAlmostEqual(weights[id(cameras[1])], 0.55)
        self.assertAlmostEqual(weights[id(cameras[2])], 0.55)
        self.assertAlmostEqual(weights[id(cameras[3])], 1.0)
        for item in cameras:
            item.unload_image.assert_called_once_with()

        with patch.object(train_abs, "load_image_mask", return_value=torch.tensor(
                [[True, False], [True, False]])):
            opt.image_mask = True
            masked = train_abs.texture_weights_for_cameras(cameras, dataset, opt)
        self.assertEqual(list(masked.values()), [1.0] * 4)
        with patch.object(train_abs, "load_image_mask", return_value=torch.tensor(
                [[True, False], [False, False]])):
            with self.assertRaisesRegex(ValueError, "No valid adjacent pixels"):
                train_abs.texture_weights_for_cameras(cameras, dataset, opt)

    def test_texture_weights_are_included_in_block_signature(self):
        camera = SimpleNamespace(image_name="camera")
        args = SimpleNamespace(value=1)
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "stage1.pth")
            with open(path, "wb") as file:
                file.write(b"stage1")
            previous = train_abs.block_run_signature(path, [[camera]], args, args, args)
            first = train_abs.block_run_signature(
                path, [[camera]], args, args, args, {id(camera): 0.1},
            )
            second = train_abs.block_run_signature(
                path, [[camera]], args, args, args, {id(camera): 1.0},
            )
        self.assertNotEqual(previous, first)
        self.assertNotEqual(first, second)

    def test_texture_weight_scales_only_appearance_loss(self):
        image = torch.zeros(3, 4, 4)
        target = torch.ones(3, 4, 4)
        camera = SimpleNamespace(image_name="camera")
        opt = SimpleNamespace(margin=0, lambda_dssim=0.25, lambda_normal=2.0, lambda_scaling=3.0)
        package = {
            "depth": torch.ones(1, 4, 4), "normals": torch.ones(1, 4, 4, 3),
            "visibility_filter": torch.tensor([True, False]),
        }
        gaussians = SimpleNamespace(get_scaling=torch.tensor([[0.3, 0.2, 0.1], [1.0, 1.0, 1.0]]))
        with patch.object(train_abs, "l1_loss", return_value=torch.tensor(0.8)), \
                patch.object(train_abs, "ssim", return_value=torch.tensor(0.6)), \
                patch.object(train_abs, "depth_to_normal", return_value=(torch.ones(4, 4, 3), None)), \
                patch.object(train_abs, "normal_consistency_loss", return_value=torch.tensor(0.4)):
            appearance, metrics, _ = train_abs.appearance_losses(
                image, target, None, camera, opt, texture_weight=0.1,
            )
            normal, _ = train_abs.depth_normal_losses(package, camera, opt)
            scaling, _ = train_abs.scaling_losses(package, gaussians, opt)
        self.assertAlmostEqual(appearance.item(), 0.07, places=6)
        self.assertEqual(metrics["texture_weight"], 0.1)
        self.assertAlmostEqual(normal.item(), 0.8, places=6)
        self.assertAlmostEqual(scaling.item(), 0.12, places=6)

    def test_stage2_combines_weighted_appearance_normal_and_scaling(self):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([weight], lr=0.1)
        gaussians = SimpleNamespace(optimizer=optimizer, update_learning_rate=Mock())
        camera = SimpleNamespace(
            image_name="camera", original_image=torch.ones(3, 2, 2), load_image=Mock(),
        )
        opt = SimpleNamespace(
            num_render_views=1, use_light_refinement=False, densify=False,
            image_mask=False, random_background=False, abs_grad=False, verbose=False,
            lambda_normal=1.0, lambda_scaling=1.0, depth_normal_from_iter=1,
        )
        package = {"render": weight.expand(3, 2, 2), "normals": torch.ones(1),
                   "visibility_filter": torch.tensor([True])}
        with patch.object(train_abs, "_set_stage2_learning_rates"), \
                patch.object(train_abs, "render", return_value=package), \
                patch.object(train_abs, "appearance_losses",
                             side_effect=lambda image, *args, **kwargs: (
                                 image.mean() * kwargs["texture_weight"], {}, args[0]
                             )), \
                patch.object(train_abs, "depth_normal_losses",
                             side_effect=lambda *args: (weight * 2, {})) as normal, \
                patch.object(train_abs, "scaling_losses",
                             side_effect=lambda *args: (weight * 3, {})) as scaling, \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(), gaussians, [camera], SimpleNamespace(load_all_images=True),
                opt, SimpleNamespace(debug=False), torch.zeros(3), 1, "stage2", "l",
                None, Mock(), 100, 0, -1, block_index=0,
                texture_weights={id(camera): 0.1},
            )
        normal.assert_called_once()
        scaling.assert_called_once()
        self.assertAlmostEqual(weight.item(), 0.49, places=6)

    def test_spatial_merge_rejects_legacy_checkpoint(self):
        opt = SimpleNamespace(
            gt_depth=False, merge_voxel_size=0.1, optimizer_type="default", ins_feature_dim=16,
        )
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "old.pth")
            torch.save({"signature": "signature"}, path)
            with self.assertRaisesRegex(ValueError, "retrain the block"):
                train_abs.merge_block_gaussians(
                    [path], "signature", [[]], SimpleNamespace(sh_degree=0), opt,
                )

    def test_merge_voxel_size_does_not_change_block_signatures(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        self.assertEqual(group.extract(parser.parse_args([])).merge_voxel_size, 0.1)
        self.assertEqual(group.extract(parser.parse_args(["--merge_voxel_size", "0.2"])).merge_voxel_size, 0.2)
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "stage1.pth")
            with open(path, "wb") as file:
                file.write(b"stage1")
            dataset = SimpleNamespace(value=1)
            pipe = SimpleNamespace(debug=False)
            opt = SimpleNamespace(merge_voxel_size=0.1)
            before = train_abs.block_run_signature(path, [], dataset, opt, pipe)
            legacy_before = train_block.block_run_signature(path, [], dataset, opt, pipe)
            opt.merge_voxel_size = 0.2
            self.assertEqual(before, train_abs.block_run_signature(path, [], dataset, opt, pipe))
            self.assertEqual(legacy_before, train_block.block_run_signature(path, [], dataset, opt, pipe))
            with self.assertRaisesRegex(ValueError, "merge_voxel_size"):
                train_block.training(None, opt, None, [])

    def test_num_render_views_argument_and_legacy_block_rejection(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        self.assertEqual(group.extract(parser.parse_args([])).num_render_views, 1)
        self.assertEqual(group.extract(parser.parse_args(["--num_render_views", "5"])).num_render_views, 5)
        with self.assertRaisesRegex(ValueError, "num_render_views"):
            train_block.training(None, SimpleNamespace(num_render_views=5), None, [])
        with self.assertRaisesRegex(ValueError, "num_render_views"):
            train_abs.train_stage(
                None, None, [], None, SimpleNamespace(num_render_views=5), None, None,
                1, "stage2", "l", None, None, 100, 0, -1, block_index=0,
            )

    def test_single_view_trains_only_sampled_light_embedding(self):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        gaussians = SimpleNamespace(
            optimizer=torch.optim.SGD([weight], lr=0.1), update_learning_rate=Mock(),
        )
        cameras = [
            SimpleNamespace(image_name=f"{i}.png", original_image=torch.ones(3, 2, 2),
                            load_image=Mock(), unload_image=Mock())
            for i in range(3)
        ]
        embeddings = torch.nn.Embedding(3, 1)
        torch.nn.init.zeros_(embeddings.weight)
        light_optimizer = torch.optim.SGD(embeddings.parameters(), lr=0.1)
        opt = SimpleNamespace(
            num_render_views=1, use_light_refinement=True, image_mask=False,
            random_background=False, abs_grad=False, verbose=False, lambda_alpha=0.,
        )

        def refine(image, camera_index):
            return image + embeddings.weight[camera_index]

        with patch.object(train_abs, "_light_refinement_lr_schedule",
                          return_value=lambda iteration: 0.3), \
                patch.object(train_abs, "render",
                             side_effect=lambda *args, **kwargs: {
                                 "render": weight.expand(3, 2, 2), "alpha": torch.ones(1, 2, 2),
                             }) as render, \
                patch.object(train_abs.ViewpointSampler, "next", return_value=cameras[1]), \
                patch.object(train_abs, "appearance_losses",
                             side_effect=lambda image, *args, **kwargs: (
                                 kwargs["refined_image"].mean(), {}, args[0]
                             )), \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(), gaussians, cameras, SimpleNamespace(load_all_images=False),
                opt, SimpleNamespace(debug=False), torch.zeros(3), 1, "stage1", "l",
                None, Mock(), 100, 0, -1, light_refinement=refine,
                light_optimizer=light_optimizer,
                light_camera_indices={camera.image_name: i for i, camera in enumerate(cameras)},
                light_camera_names=[camera.image_name for camera in cameras],
            )

        render.assert_called_once()
        self.assertIs(render.call_args.args[0], cameras[1])
        torch.testing.assert_close(embeddings.weight.detach(), torch.tensor([[0.], [-0.3], [0.]]))
        cameras[1].unload_image.assert_called_once()
        cameras[0].unload_image.assert_not_called()
        cameras[2].unload_image.assert_not_called()

    def test_single_view_updates_only_sampled_depth_calibration(self):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        gaussians = SimpleNamespace(
            optimizer=torch.optim.SGD([weight], lr=0.1), update_learning_rate=Mock(),
        )
        cameras = [
            SimpleNamespace(
                image_name=f"{i}.png", original_image=torch.ones(3, 2, 2),
                gt_depth_scale=torch.nn.Parameter(torch.tensor(1.0)),
                gt_depth_shift=torch.nn.Parameter(torch.tensor(0.0)), load_image=Mock(),
            )
            for i in range(3)
        ]
        depth_optimizer = torch.optim.SGD(
            [parameter for camera in cameras
             for parameter in (camera.gt_depth_scale, camera.gt_depth_shift)], lr=0.3,
        )
        opt = SimpleNamespace(
            num_render_views=1, use_light_refinement=False, image_mask=False,
            random_background=False, abs_grad=False, verbose=False, lambda_gt_depth_normal=0,
            depth_normal_from_iter=2000, lambda_alpha=0.,
        )
        with patch.object(train_abs, "render",
                          side_effect=lambda *args, **kwargs: {
                              "render": weight.expand(3, 2, 2), "alpha": torch.ones(1, 2, 2),
                          }), \
                patch.object(train_abs.ViewpointSampler, "next", return_value=cameras[1]), \
                patch.object(train_abs, "appearance_losses",
                             side_effect=lambda image, *args, **kwargs: (image.mean(), {}, args[0])), \
                patch.object(train_abs, "load_gt_depth", return_value=torch.ones(1, 2, 2)), \
                patch.object(train_abs, "gt_depth_losses",
                             side_effect=lambda camera, *args, **kwargs: (
                                 camera.gt_depth_scale + camera.gt_depth_shift, {}
                             )) as depth_losses, \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(), gaussians, cameras, SimpleNamespace(load_all_images=True),
                opt, SimpleNamespace(debug=False), torch.zeros(3), 2001, "stage1", "l",
                depth_optimizer, Mock(), 100, 0, -1, first_iter=2000,
            )

        depth_losses.assert_called_once()
        for index, camera in enumerate(cameras):
            self.assertAlmostEqual(camera.gt_depth_scale.item(), 0.7 if index == 1 else 1., places=6)
            self.assertAlmostEqual(camera.gt_depth_shift.item(), -0.3 if index == 1 else 0., places=6)

    def test_single_view_updates_densification_once(self):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([weight], lr=0.1)
        gaussians = SimpleNamespace(optimizer=optimizer, update_learning_rate=Mock())
        cameras = [
            SimpleNamespace(image_name=f"{i}.png", original_image=torch.ones(3, 2, 2),
                            load_image=Mock())
            for i in range(3)
        ]
        opt = SimpleNamespace(
            num_render_views=1, densify=True, densification_interval=1,
            opacity_reset_interval=100, densify_until_iter=2, densify_from_iter=0,
            use_light_refinement=False, image_mask=False, random_background=False,
            abs_grad=False, verbose=False, lambda_normal=0, lambda_scaling=0, lambda_alpha=0.,
            lambda_wavelet_detail=0, wavelet_noise_multiplier=3, wavelet_noise_floor=0.01,
        )
        strategy = Mock()
        strategy.key_for_gradient = "means2d"
        strategy.absgrad = False
        recorded = []
        strategy.step_post_backward.side_effect = lambda p, o, s, step, info, packed: recorded.append(
            info["means2d"].grad.item()
        )
        seen = []

        def fake_render(camera, *args, **kwargs):
            seen.append(camera.image_name)
            coefficient = int(camera.image_name[0]) + 1
            means2d = torch.tensor(0.0, requires_grad=True)
            image = (weight + means2d).expand(3, 2, 2) * coefficient
            return {"render": image, "alpha": torch.ones(1, 2, 2), "info": {"means2d": means2d}}

        with patch.object(train_abs, "_set_stage2_learning_rates"), \
                patch.object(train_abs, "setup_densification",
                             return_value=(strategy, {}, {}, {})), \
                patch.object(train_abs, "sync_densification_parameters"), \
                patch.object(train_abs.ViewpointSampler, "next", return_value=cameras[1]), \
                patch.object(train_abs, "render", side_effect=fake_render), \
                patch.object(train_abs, "appearance_losses",
                             side_effect=lambda image, *args, **kwargs: (image.mean(), {}, args[0])), \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            gaussians.get_xyz = torch.ones(1, 3)
            train_abs.train_stage(
                SimpleNamespace(cameras_extent=1), gaussians, cameras,
                SimpleNamespace(load_all_images=True), opt, SimpleNamespace(debug=False),
                torch.zeros(3), 1, "stage2", "l", None, Mock(), 100, 0, -1,
                block_index=0,
            )

        self.assertEqual(seen, ["1.png"])
        self.assertAlmostEqual(weight.item(), 0.8)
        strategy.step_pre_backward.assert_called_once()
        strategy._update_state.assert_not_called()
        strategy.step_post_backward.assert_called_once()
        self.assertEqual(len(recorded), 1)
        self.assertAlmostEqual(recorded[0], 2.0, places=6)

    def test_abs_grad_argument(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        self.assertFalse(group.extract(parser.parse_args([])).abs_grad)
        self.assertTrue(group.extract(parser.parse_args(["--abs_grad", "True"])).abs_grad)

    def test_light_refinement_argument_can_be_disabled(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        defaults = group.extract(parser.parse_args([]))
        self.assertTrue(defaults.use_light_refinement)
        self.assertEqual(
            (
                defaults.light_refine_lr_init_1, defaults.light_refine_lr_final_1,
                defaults.light_refine_lr_init_2, defaults.light_refine_lr_final_2,
                defaults.light_refine_lr_init_3, defaults.light_refine_lr_final_3,
            ),
            (0.005, 0.0005, 0.0005, 0.00005, 0.00005, 0.0000005),
        )
        self.assertFalse(group.extract(parser.parse_args([
            "--use_light_refinement", "False",
        ])).use_light_refinement)

    def test_light_refinement_is_identity_initialized_and_preserves_image_shape(self):
        model = LightRefinement(num_cameras=2)
        rendered = torch.rand(3, 8, 8)

        refined = model(rendered, camera_index=1)

        self.assertEqual(refined.shape, rendered.shape)
        torch.testing.assert_close(refined, rendered)

    def test_light_refinement_changes_l1_input_but_not_ssim_input(self):
        rendered = torch.zeros(3, 4, 4)
        refined = torch.ones(3, 4, 4)
        target = torch.ones(3, 4, 4)
        l1_inputs = []
        ssim_inputs = []
        opt = SimpleNamespace(
            margin=0, lambda_dssim=0.2, lambda_normal=0, lambda_scaling=0,
        )

        def capture_l1(image, gt):
            l1_inputs.append((image, gt))
            return torch.tensor(0.4)

        def capture_ssim(image, gt, mask):
            ssim_inputs.append((image, gt, mask))
            return torch.tensor(0.75)

        with patch.object(train_abs, "l1_loss", side_effect=capture_l1), \
                patch.object(train_abs, "ssim", side_effect=capture_ssim):
            train_abs.appearance_losses(
                rendered, target, None, SimpleNamespace(image_name="camera"),
                opt, refined_image=refined,
            )

        self.assertIs(l1_inputs[0][0], refined)
        self.assertIs(l1_inputs[0][1], target)
        self.assertIs(ssim_inputs[0][0], rendered)
        self.assertIs(ssim_inputs[0][1], target)
        self.assertIsNone(ssim_inputs[0][2])

    def test_gt_depth_loss_scale_applies_to_depth_and_normal_weights(self):
        camera = SimpleNamespace(
            image_name="frame.png",
            gt_depth_scale=torch.tensor(1.0),
            gt_depth_shift=torch.tensor(0.0),
        )
        opt = SimpleNamespace(
            margin=0, lambda_gt_depth=2.0, lambda_gt_depth_normal=4.0,
        )
        depth = torch.ones(1, 4, 4)
        render_pkg = {"depth": depth, "normals": torch.ones(1, 4, 4, 3)}

        with patch.object(train_abs, "l1_loss", return_value=torch.tensor(2.0)), \
                patch.object(train_abs, "depth_to_normal",
                             return_value=(torch.ones(4, 4, 3), None)), \
                patch.object(train_abs, "normal_consistency_loss", return_value=torch.tensor(3.0)):
            total, _ = train_abs.gt_depth_losses(
                camera, depth, None, render_pkg, opt, loss_weight_scale=0.1,
            )

        torch.testing.assert_close(total, torch.tensor(1.6))

    def test_depth_calibration_lr_scale_preserves_stage1_and_reduces_later_stages(self):
        with tempfile.TemporaryDirectory() as output:
            camera = SimpleNamespace(
                image_name="frame.png",
                image_path=os.path.join(output, "images", "frame.png"),
                gt_depth_scale=torch.nn.Parameter(torch.tensor(1.0)),
                gt_depth_shift=torch.nn.Parameter(torch.tensor(0.0)),
            )
            dataset = SimpleNamespace(source_path=output, images="images")
            opt = SimpleNamespace(gt_depth_lr=0.05)

            _, stage1_optimizer = train_abs.depth_calibration_setup(
                [camera], dataset, opt, None,
            )
            _, stage2_optimizer = train_abs.depth_calibration_setup(
                [camera], dataset, opt, None, lr_scale=0.1,
            )
            _, stage3_optimizer = train_abs.depth_calibration_setup(
                [camera], dataset, opt, None, lr_scale=0.1,
            )

        self.assertAlmostEqual(stage1_optimizer.param_groups[0]["lr"], 0.05)
        self.assertAlmostEqual(stage2_optimizer.param_groups[0]["lr"], 0.005)
        self.assertAlmostEqual(stage3_optimizer.param_groups[0]["lr"], 0.005)

    def test_stage1_enables_depth_loss_only_after_iteration_2000(self):
        gaussians = SimpleNamespace(
            optimizer=Mock(), update_learning_rate=Mock(), oneupSHdegree=Mock(),
        )
        camera = SimpleNamespace(
            image_name="frame.png",
            original_image=torch.ones(3, 4, 4),
            gt_depth_scale=torch.nn.Parameter(torch.tensor(1.0)),
            gt_depth_shift=torch.nn.Parameter(torch.tensor(0.0)),
            load_image=Mock(),
        )
        depth_optimizer = Mock()
        opt = SimpleNamespace(
            use_light_refinement=False, image_mask=False, random_background=False,
            abs_grad=False, verbose=False, margin=0, lambda_dssim=0.2,
            lambda_normal=0, lambda_scaling=0, lambda_gt_depth=0.1,
            lambda_gt_depth_normal=0.1,
        )
        render_normals = []

        def fake_render(*args, **kwargs):
            render_normals.append(kwargs["render_normals"])
            return {
                "render": torch.ones(3, 4, 4, requires_grad=True),
                "depth": torch.ones(1, 4, 4),
                "normals": torch.ones(1, 4, 4, 3),
            }

        with patch.object(train_abs, "render", side_effect=fake_render), \
                patch.object(train_abs, "appearance_losses",
                             side_effect=lambda image, *args, **kwargs: (image.mean(), {}, args[0])), \
                patch.object(train_abs, "load_gt_depth", return_value=torch.ones(1, 4, 4)) as load_depth, \
                patch.object(train_abs, "gt_depth_losses",
                             return_value=(torch.tensor(0.0, requires_grad=True), {})) as depth_losses, \
                patch.object(train_abs, "training_report"), \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(), gaussians, [camera],
                SimpleNamespace(load_all_images=True), opt, SimpleNamespace(debug=False),
                torch.zeros(3), 2001, "stage1", "l", depth_optimizer, Mock(), 100,
                0, -1, first_iter=1999,
            )

        self.assertEqual(load_depth.call_count, 1)
        self.assertEqual(depth_losses.call_count, 1)
        self.assertEqual(depth_losses.call_args.kwargs["loss_weight_scale"], 0.1)
        self.assertEqual(render_normals, [False, True])
        depth_optimizer.step.assert_called_once_with()
        depth_optimizer.zero_grad.assert_called_once_with(set_to_none=True)

    def test_light_refinement_lr_uses_stage_args_and_block_resets(self):
        opt = SimpleNamespace(
            light_refine_lr_init_1=0.005, light_refine_lr_final_1=0.0005,
            light_refine_lr_init_2=0.0005, light_refine_lr_final_2=0.00005,
            light_refine_lr_init_3=0.00005, light_refine_lr_final_3=0.0000005,
        )
        stage1_lr = train_abs._light_refinement_lr_schedule("stage1", 10, opt)
        block1_lr = train_abs._light_refinement_lr_schedule("stage2", 5, opt)
        block2_lr = train_abs._light_refinement_lr_schedule("stage2", 5, opt)
        stage3_lr = train_abs._light_refinement_lr_schedule("stage3", 10, opt)

        self.assertAlmostEqual(stage1_lr(0), 0.005)
        self.assertAlmostEqual(stage1_lr(10), 0.0005)
        self.assertAlmostEqual(block1_lr(0), 0.0005)
        self.assertAlmostEqual(block1_lr(5), 0.00005)
        self.assertAlmostEqual(block1_lr(0), block2_lr(0))
        self.assertAlmostEqual(stage3_lr(0), 0.00005)
        self.assertAlmostEqual(stage3_lr(10), 0.0000005)

    def test_stage3_trains_light_model_at_reduced_lr_without_changing_gaussian_lrs(self):
        names = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")
        rates = dict(zip(names, (0.01, 0.02, 0.03, 0.04, 0.05, 0.06)))
        optimizer = torch.optim.Adam([
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": rates[name], "name": name}
            for name in names
        ])
        gaussians = SimpleNamespace(optimizer=optimizer, update_learning_rate=Mock())
        camera = SimpleNamespace(
            image_name="frame.png", original_image=torch.ones(3, 4, 4),
            load_image=Mock(),
        )
        dataset = SimpleNamespace(load_all_images=True)
        opt = SimpleNamespace(
            use_light_refinement=True, densify=False, image_mask=False, random_background=False,
            abs_grad=False, verbose=False, margin=0, lambda_dssim=0.2,
            lambda_normal=0, lambda_scaling=0, num_blocks=1, iterations=1,
            lambda_wavelet_detail=0, wavelet_noise_multiplier=3, wavelet_noise_floor=0.01,
            light_refine_lr_init_1=0.005, light_refine_lr_final_1=0.0005,
            light_refine_lr_init_2=0.0005, light_refine_lr_final_2=0.00005,
            light_refine_lr_init_3=0.00005, light_refine_lr_final_3=0.0000005,
        )
        light_refinement = LightRefinement(1)
        light_optimizer = torch.optim.Adam(light_refinement.parameters(), lr=0.005)
        pipe = SimpleNamespace(debug=False)
        rendered = torch.full((3, 4, 4), 0.4)

        def capture_appearance(*args, **kwargs):
            self.assertEqual(len(args), 5)
            return kwargs["refined_image"].mean(), {}, args[1]

        with patch.object(train_abs, "render", return_value={"render": rendered}), \
                patch.object(train_abs, "appearance_losses", side_effect=capture_appearance), \
                patch.object(train_abs, "prune_stage3_gaussians"), \
                patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(), gaussians, [camera], dataset, opt, pipe, torch.zeros(3), 1,
                "stage3", "l", None, Mock(), 100, 0, -1,
                light_refinement=light_refinement, light_optimizer=light_optimizer,
                light_camera_indices={"frame.png": 0}, light_camera_names=["frame.png"],
            )

        actual_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        self.assertEqual(actual_rates, rates)
        self.assertAlmostEqual(light_optimizer.param_groups[0]["lr"], 0.0000005)
        self.assertGreater(light_refinement.cnn[-1].weight.abs().sum().item(), 0)

    def test_stage1_trains_and_checkpoints_light_refinement(self):
        rendered = torch.full((3, 4, 4), 0.4)
        parameter = torch.nn.Parameter(torch.zeros(1))
        gaussians = SimpleNamespace(
            optimizer=torch.optim.Adam([parameter]),
            update_learning_rate=Mock(),
            capture_feature=Mock(return_value={}),
        )
        camera = SimpleNamespace(
            image_name="frame.png", original_image=torch.ones(3, 4, 4),
            load_image=Mock(),
        )
        opt = SimpleNamespace(
            use_light_refinement=True, image_mask=False, random_background=False, verbose=False,
            margin=0, lambda_dssim=0.2, lambda_normal=0, lambda_scaling=0,
            light_refine_lr_init_1=0.005, light_refine_lr_final_1=0.0005,
            light_refine_lr_init_2=0.0005, light_refine_lr_final_2=0.00005,
            light_refine_lr_init_3=0.00005, light_refine_lr_final_3=0.0000005,
        )
        light_refinement = LightRefinement(1)
        light_optimizer = torch.optim.Adam(light_refinement.parameters(), lr=0.005)

        with tempfile.TemporaryDirectory() as output:
            scene = SimpleNamespace(model_path=output, save=Mock())
            def capture_appearance(*args, **kwargs):
                self.assertEqual(len(args), 5)
                return kwargs["refined_image"].mean(), {}, args[1]

            with patch.object(train_abs, "render", return_value={"render": rendered}), \
                    patch.object(train_abs, "appearance_losses", side_effect=capture_appearance), \
                    patch.object(train_abs, "tqdm", return_value=Mock()):
                train_abs.train_stage(
                    scene, gaussians, [camera], SimpleNamespace(load_all_images=True), opt,
                    SimpleNamespace(debug=False), torch.zeros(3), 1, "stage1", "l", None,
                    Mock(), 100, 0, -1, saving_iterations={1},
                    light_refinement=light_refinement, light_optimizer=light_optimizer,
                    light_camera_indices={"frame.png": 0}, light_camera_names=["frame.png"],
                )

            checkpoint = torch.load(
                os.path.join(output, "ckpt1", "light_refinement.pth"),
                map_location="cpu", weights_only=True,
            )
            self.assertEqual(checkpoint["camera_names"], ["frame.png"])
            self.assertAlmostEqual(light_optimizer.param_groups[0]["lr"], 0.0005)
            restored = LightRefinement(1)
            restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.005)
            train_abs.load_light_refinement_checkpoint(
                output + "/ckpt1", restored, restored_optimizer, ["frame.png"],
            )
            for key, value in light_refinement.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value)

    def test_block_checkpoint_round_trips_light_refinement_state(self):
        block = SimpleNamespace(
            active_sh_degree=0, spatial_lr_scale=1.0, save_ply=Mock(),
            **{name: torch.nn.Parameter(torch.zeros(1)) for name in train_abs.GAUSSIAN_ATTRIBUTES},
        )
        light_refinement = LightRefinement(2)
        light_optimizer = torch.optim.Adam(light_refinement.parameters(), lr=0.005)
        light_refinement(torch.rand(3, 4, 4), 1).sum().backward()
        light_optimizer.step()

        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block.pth")
            train_abs.save_block(
                path, block, "signature", [], False, light_refinement, light_optimizer,
                ["camera_0", "camera_1"],
                region={"basis": torch.eye(3)[:, :2],
                        "lower": torch.full((2,), -float("inf")),
                        "upper": torch.full((2,), float("inf"))},
            )
            state = train_abs.load_block(path, "signature", [], False)

        restored = LightRefinement(2)
        restored.load_state_dict(state["light_refinement"]["state_dict"])
        self.assertEqual(state["light_refinement"]["camera_names"], ["camera_0", "camera_1"])
        restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.005)
        restored_optimizer.load_state_dict(state["light_optimizer"])
        restored_optimizer_state = restored_optimizer.state_dict()
        self.assertEqual(restored_optimizer_state["state"].keys(), state["light_optimizer"]["state"].keys())
        for parameter_id, parameter_state in restored_optimizer_state["state"].items():
            for name, value in parameter_state.items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, state["light_optimizer"]["state"][parameter_id][name])
                else:
                    self.assertEqual(value, state["light_optimizer"]["state"][parameter_id][name])
        for key, value in light_refinement.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)

    def test_stage2_learning_rates_are_reduced_without_changing_position_rate(self):
        names = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")
        parameters = [torch.nn.Parameter(torch.zeros(1)) for _ in names]
        rates = {
            "xyz": 0.0000016,
            "f_dc": 0.0025,
            "f_rest": 0.0025 / 20.0,
            "opacity": 0.005,
            "scaling": 0.001,
            "rotation": 0.0005,
        }
        optimizer = torch.optim.Adam([
            {"params": [parameter], "lr": rates[name], "name": name}
            for name, parameter in zip(names, parameters)
        ])
        gaussians = SimpleNamespace(optimizer=optimizer)
        opt = SimpleNamespace(
            feature_lr=0.0025, opacity_lr=0.005, scaling_lr=0.001, rotation_lr=0.0005,
        )

        train_abs._set_stage2_learning_rates(gaussians, opt)

        actual_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        self.assertEqual(actual_rates["xyz"], rates["xyz"])
        for name in ("f_dc", "f_rest", "opacity", "scaling", "rotation"):
            self.assertAlmostEqual(actual_rates[name], rates[name] / 10.0)

    def test_legacy_block_signature_ignores_abs_grad(self):
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "stage1.pth")
            with open(path, "wb") as file:
                file.write(b"stage1")
            args = SimpleNamespace(value=1)
            before = train_block.block_run_signature(path, [], args, args, args)
            args_with_abs_grad = SimpleNamespace(value=1, abs_grad=False)
            after = train_block.block_run_signature(path, [], args, args_with_abs_grad, args)
            self.assertEqual(before, after)
            args_with_light_refinement = SimpleNamespace(value=1, use_light_refinement=False)
            unchanged = train_block.block_run_signature(
                path, [], args, args_with_light_refinement, args,
            )
            self.assertEqual(before, unchanged)
            args_with_light_refinement = SimpleNamespace(value=1, use_light_refinement=True)
            light_enabled = train_abs.block_run_signature(
                path, [], args, args_with_light_refinement, args,
            )
            self.assertNotEqual(before, light_enabled)
            with self.assertRaisesRegex(ValueError, "supported by train_abs.py"):
                train_block.training(None, SimpleNamespace(use_light_refinement=True), None, [])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_single_view_refines_with_real_gsplat(self):
        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--use_light_refinement", "False",
            "--densify", "True", "--abs_grad", "True", "--verbose", "False",
            "--densify_from_iter", "0", "--densify_until_iter", "3",
            "--densification_interval", "1", "--densify_grad_threshold", "-1",
            "--lambda_normal", "0", "--lambda_scaling", "0",
        ]))
        opt.margin = 0
        model = train_abs.GaussianModel(0, "default", opt)
        model._xyz = torch.nn.Parameter(torch.tensor([[0., 0., 3.]], device="cuda"))
        model._features_dc = torch.nn.Parameter(torch.zeros(1, 1, 3, device="cuda"))
        model._features_rest = torch.nn.Parameter(torch.zeros(1, 0, 3, device="cuda"))
        model._scaling = torch.nn.Parameter(torch.full((1, 3), -3., device="cuda"))
        model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]], device="cuda"))
        model._opacity = torch.nn.Parameter(torch.zeros(1, 1, device="cuda"))
        model.spatial_lr_scale = 1
        model.max_radii2D = torch.zeros(1, device="cuda")
        model.training_setup(opt)
        cameras = [
            SimpleNamespace(
                image_name=f"{i}.png", image_width=32, image_height=32,
                FoVx=1., FoVy=1., world_view_transform=torch.eye(4, device="cuda"),
                original_image=torch.full((3, 32, 32), 0.5, device="cuda"),
                load_image=Mock(),
            )
            for i in range(2)
        ]
        with patch.object(train_abs, "tqdm", return_value=Mock()):
            train_abs.train_stage(
                SimpleNamespace(cameras_extent=10), model, cameras,
                SimpleNamespace(load_all_images=True), opt, SimpleNamespace(debug=False),
                torch.zeros(3, device="cuda"), 1, "stage2", "l", None, Mock(), 100,
                0, -1, block_index=0,
            )

        self.assertGreater(model.get_xyz.shape[0], 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_strategy_refines_real_rasterization_and_preserves_optimizer(self):
        cases = ((False, -3., True), (True, -3., True),
                 (True, -1.5, True), (True, -3., False))
        for abs_grad, scaling, densify in cases:
            with self.subTest(abs_grad=abs_grad, scaling=scaling, densify=densify):
                parser = ArgumentParser()
                opt = OptimizationParams(parser).extract(parser.parse_args([
                    "--abs_grad", str(abs_grad),
                    "--densify", str(densify),
                    "--densify_from_iter", "0",
                    "--densify_until_iter", "3",
                    "--densification_interval", "1",
                    "--opacity_reset_interval", "2",
                    "--densify_grad_threshold", "-1",
                    "--lambda_normal", "0",
                    "--lambda_scaling", "0",
                    "--verbose", "False",
                ]))
                opt.use_light_refinement = False
                opt.margin = 0
                model = train_abs.GaussianModel(0, "default", opt)
                model._xyz = torch.nn.Parameter(torch.tensor(
                    [[-0.2, 0., 3.], [0.2, 0., 3.], [0., 0.2, 3.]], device="cuda"))
                model._features_dc = torch.nn.Parameter(torch.zeros(3, 1, 3, device="cuda"))
                model._features_rest = torch.nn.Parameter(torch.zeros(3, 0, 3, device="cuda"))
                model._scaling = torch.nn.Parameter(torch.full((3, 3), scaling, device="cuda"))
                model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]] * 3, device="cuda"))
                model._opacity = torch.nn.Parameter(torch.tensor([[0.], [0.], [-4.]], device="cuda"))
                model.spatial_lr_scale = 1
                model.max_radii2D = torch.zeros(3, device="cuda")
                model.training_setup(opt)
                camera = SimpleNamespace(
                    image_name="000_cam0.png", image_path="unused", image_width=32, image_height=32,
                    FoVx=1., FoVy=1., world_view_transform=torch.eye(4, device="cuda"),
                    original_image=torch.full((3, 32, 32), 0.5, device="cuda"),
                    load_image=Mock(),
                )
                scene = SimpleNamespace(cameras_extent=10, gaussians=model)
                dataset = SimpleNamespace(load_all_images=True)
                recorded = []
                original_render = train_abs.render

                def render(*args, **kwargs):
                    result = original_render(*args, **kwargs)
                    recorded.append((kwargs["absgrad"], result["info"]["means2d"]))
                    return result

                with patch.object(train_abs, "render", side_effect=render):
                    train_abs.train_stage(
                        scene, model, [camera], dataset, opt, SimpleNamespace(debug=False),
                        torch.zeros(3, device="cuda"), 2, "stage2", "l", None,
                        Mock(), 100, 0, None, block_index=0,
                    )

                use_abs_grad = abs_grad and densify
                self.assertEqual([flag for flag, _ in recorded], [use_abs_grad, use_abs_grad])
                for _, means2d in recorded:
                    self.assertIsNotNone(means2d.grad)
                    self.assertEqual(hasattr(means2d, "absgrad"), use_abs_grad)
                if densify:
                    self.assertGreater(model.get_xyz.shape[0], 3)
                else:
                    self.assertEqual(model.get_xyz.shape[0], 3)
                actual_count = model.get_xyz.shape[0]
                if densify:
                    self.assertTrue(torch.all(model.get_opacity <= 0.100001))
                for key, (attribute, group_name) in train_abs.STRATEGY_PARAMETERS.items():
                    parameter = getattr(model, attribute)
                    group = next(group for group in model.optimizer.param_groups if group["name"] == group_name)
                    self.assertIs(group["params"][0], parameter, key)
                    self.assertEqual(parameter.shape[0], actual_count, key)
                    if "exp_avg" in model.optimizer.state[parameter]:
                        self.assertEqual(model.optimizer.state[parameter]["exp_avg"].shape, parameter.shape)
                self.assertEqual(model.max_radii2D.shape, (actual_count,))
                model.update_learning_rate(3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat rasterization")
    def test_refined_blocks_are_saved_merged_and_resumed(self):
        from scene.cameras import Camera as SceneCamera

        class Camera(SceneCamera):
            def __init__(self):
                super().__init__(
                    (32, 32), 0, torch.eye(3).numpy(), torch.zeros(3).numpy(),
                    1., 1., None, None, None, "000_cam0.png", 0,
                    image_path="unused", image_width=32, image_height=32,
                )
                self.original_image = torch.full((3, 32, 32), 0.5, device="cuda")

            def load_image(self):
                pass

            def load_target_feature(self, path, height, width, level):
                return (torch.ones(16, height, width, device="cuda"),
                        torch.ones(height, width, dtype=torch.bool, device="cuda"),
                        torch.zeros(height, width, device="cuda"))

        class Scene:
            def __init__(self, dataset, model, camera_resolutions=None):
                self.model_path = dataset.model_path
                self.gaussians = model
                self.cameras_extent = 10
                self.cameras = [Camera()]
                model._xyz = torch.nn.Parameter(torch.tensor([[0., 0., 3.]], device="cuda"))
                model._features_dc = torch.nn.Parameter(torch.zeros(1, 1, 3, device="cuda"))
                model._features_rest = torch.nn.Parameter(torch.zeros(1, 0, 3, device="cuda"))
                model._scaling = torch.nn.Parameter(torch.full((1, 3), -3., device="cuda"))
                model._rotation = torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.]], device="cuda"))
                model._opacity = torch.nn.Parameter(torch.zeros(1, 1, device="cuda"))
                model.max_radii2D = torch.zeros(1, device="cuda")
                model.spatial_lr_scale = 1

            def getTrainCameras(self, resolution=1.0):
                return self.cameras

            def save(self, iteration):
                pass

        parser = ArgumentParser()
        opt = OptimizationParams(parser).extract(parser.parse_args([
            "--iterations", "1", "--num_blocks", "1", "--block_iterations", "2",
            "--block_strategy", "divide",
            "--finetune_iterations", "1", "--abs_grad", "True", "--use_mlp", "False",
            "--verbose", "False", "--lambda_normal", "0", "--lambda_scaling", "0",
            "--densify_from_iter", "0", "--densify_until_iter", "3",
            "--densification_interval", "1", "--densify_grad_threshold", "-1",
        ]))
        opt.gt_depth = False
        opt.use_light_refinement = False
        opt.margin = 0
        with tempfile.TemporaryDirectory() as output:
            dataset = SimpleNamespace(sh_degree=0, model_path=output, white_background=False,
                                      load_all_images=True, lf_path=output, source_path=output)
            with patch.object(train_abs, "Scene", Scene):
                train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                block_path = os.path.join(output, "stage2_blocks", "block_0001.pth")
                saved = torch.load(block_path, weights_only=True)
                self.assertEqual(saved["gaussians"]["_xyz"].shape[0], 4)
                self.assertEqual(saved["merge_format"], "spatial_region_v1")
                self.assertIn("camera_poses", saved)
                self.assertEqual(saved["camera_poses"]["camera_names"], ["000_cam0.png"])
                block_hash = train_abs.file_sha256(block_path)
                with patch.object(train_abs, "block_visibility", side_effect=AssertionError("retrained")):
                    train_abs.training(dataset, opt, SimpleNamespace(debug=False), [], tb_writer=Mock())
                self.assertEqual(train_abs.file_sha256(block_path), block_hash)
                final = torch.load(os.path.join(output, "l", "ckpt1", "gaussians.pth"), weights_only=False)
                self.assertEqual(final[0][1].shape[0], 4)
                final_poses = torch.load(
                    os.path.join(output, "l", "ckpt1", "camera_poses.pth"), weights_only=True,
                )
                torch.testing.assert_close(
                    final_poses["world_to_camera"][0],
                    saved["camera_poses"]["world_to_camera"][0],
                )


if __name__ == "__main__":
    unittest.main()
