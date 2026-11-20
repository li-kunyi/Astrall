import unittest
import os
import tempfile
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import train_abs
import train_block
from arguments.args_block import OptimizationParams
from utils.loss_utils import masked_wavelet_detail_loss


class WaveletDetailTests(unittest.TestCase):
    def test_preserves_structured_detail_but_suppresses_noise(self):
        x = torch.arange(128, dtype=torch.float32)
        texture = (0.5 + 0.2 * torch.sin(2 * torch.pi * x / 8)).repeat(3, 128, 1)
        noise = torch.randn(3, 128, 128, generator=torch.Generator().manual_seed(4)) * 0.08
        flat = torch.full_like(texture, 0.5)
        noise_loss = masked_wavelet_detail_loss(flat, flat + noise)
        texture_loss = masked_wavelet_detail_loss(flat, texture)
        noisy_texture_loss = masked_wavelet_detail_loss(flat, texture + noise)
        self.assertLess(noise_loss.item(), texture_loss.item() * 0.05)
        self.assertGreater(noisy_texture_loss.item(), noise_loss.item() * 5)
        self.assertGreater(noisy_texture_loss.item(), texture_loss.item() * 0.05)

    def test_detects_both_detail_scales_without_low_frequency(self):
        flat = torch.full((3, 8, 8), 0.5)
        high = flat + torch.tensor([0.1, -0.1] * 4)[None, None, :]
        medium = flat + torch.tensor([0.1, 0.1, -0.1, -0.1] * 2)[None, None, :]
        self.assertGreater(masked_wavelet_detail_loss(flat, high).item(), 0)
        self.assertGreater(masked_wavelet_detail_loss(flat, medium).item(), 0)
        torch.testing.assert_close(
            masked_wavelet_detail_loss(flat, medium),
            masked_wavelet_detail_loss(flat + 0.2, medium + 0.2),
        )

    def test_mask_excludes_boundary_pixels_and_odd_padding(self):
        target = torch.full((3, 9, 9), 0.5)
        target[:, :8, :8] += torch.tensor([0.1, -0.1] * 4)[None, None, :]
        output = torch.full_like(target, 0.5, requires_grad=True)
        mask = torch.zeros(9, 9, dtype=torch.bool)
        mask[:5, :5] = True
        changed_target = target.clone()
        changed_target[:, ~mask] = 100
        changed_output = output.detach().clone()
        changed_output[:, ~mask] = -100
        loss = masked_wavelet_detail_loss(output, target, mask)
        self.assertGreater(loss.item(), 0)
        torch.testing.assert_close(loss, masked_wavelet_detail_loss(changed_output, changed_target, mask))
        loss.backward()
        self.assertEqual(torch.count_nonzero(output.grad[:, ~mask]).item(), 0)

    def test_low_frequency_and_empty_coefficient_masks(self):
        target = torch.full((3, 8, 8), 0.5)
        output = torch.full_like(target, 0.8, requires_grad=True)
        self.assertEqual(masked_wavelet_detail_loss(output, target).item(), 0)
        mask = torch.zeros(8, 8, dtype=torch.bool)
        mask[0, 0] = True
        loss = masked_wavelet_detail_loss(output, target, mask)
        loss.backward()
        self.assertEqual(output.grad.abs().sum().item(), 0)

    def test_stage_ramp_and_raw_images(self):
        for stage in ("stage1", "stage2", "stage3"):
            with self.subTest(stage=stage):
                parameter = torch.nn.Parameter(torch.tensor(0.5))
                gradients = []
                optimizer = torch.optim.SGD([parameter], lr=0)
                optimizer.step = Mock(side_effect=lambda: gradients.append(parameter.grad.item()))
                gaussians = SimpleNamespace(
                    optimizer=optimizer, update_learning_rate=Mock(),
                    get_xyz=torch.zeros(1, 3),
                )
                camera = SimpleNamespace(
                    image_name="camera", original_image=torch.full((3, 8, 8), 0.8),
                    load_image=Mock(),
                )
                mask = torch.ones(8, 8, dtype=torch.bool)
                opt = SimpleNamespace(
                    num_render_views=1, use_light_refinement=True, densify=False,
                    image_mask=True, random_background=False, abs_grad=False, verbose=False,
                    margin=1, lambda_wavelet_detail=0.2,
                    wavelet_noise_multiplier=3.0, wavelet_noise_floor=0.01,
                )
                light_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.tensor(0.0))], lr=0)
                with patch.object(train_abs, "_set_stage2_learning_rates"), \
                        patch.object(train_abs, "_light_refinement_lr_schedule", return_value=lambda _: 0), \
                        patch.object(train_abs, "prune_stage3_gaussians"), \
                        patch.object(train_abs, "load_image_mask", return_value=mask), \
                        patch.object(train_abs, "render", side_effect=lambda *a, **k: {
                            "render": parameter.expand(3, 8, 8),
                        }), \
                        patch.object(train_abs, "appearance_losses",
                                     side_effect=lambda image, *a, **k: (image.sum() * 0, {}, a[0])), \
                        patch.object(train_abs, "masked_wavelet_detail_loss",
                                     side_effect=lambda image, *a, **k: image.mean()) as detail, \
                        patch.object(train_abs, "tqdm", return_value=Mock()):
                    train_abs.train_stage(
                        SimpleNamespace(), gaussians, [camera], SimpleNamespace(load_all_images=True),
                        opt, SimpleNamespace(debug=False), torch.zeros(3), 2, stage, "l",
                        None, Mock(), 100, 0, -1, block_index=0 if stage == "stage2" else None,
                        light_refinement=lambda image, _: image + 1,
                        light_optimizer=light_optimizer, light_camera_indices={"camera": 0},
                        light_camera_names=["camera"],
                    )
                if stage == "stage1":
                    self.assertEqual(detail.call_count, 0)
                    self.assertEqual(gradients, [0, 0])
                else:
                    self.assertEqual(detail.call_count, 2)
                    self.assertAlmostEqual(gradients[0], 0.1, places=6)
                    self.assertAlmostEqual(gradients[1], 0.2, places=6)
                    image, gt, cropped_mask = detail.call_args.args
                    torch.testing.assert_close(image, torch.full((3, 6, 6), 0.5))
                    torch.testing.assert_close(gt, torch.full((3, 6, 6), 0.8))
                    torch.testing.assert_close(cropped_mask, mask[1:-1, 1:-1])

    def test_arguments_and_legacy_block_behavior(self):
        parser = ArgumentParser()
        group = OptimizationParams(parser)
        opt = group.extract(parser.parse_args([
            "--lambda_wavelet_detail", "0.1", "--wavelet_noise_multiplier", "2",
            "--wavelet_noise_floor", "0.02",
        ]))
        self.assertEqual((opt.lambda_wavelet_detail, opt.wavelet_noise_multiplier, opt.wavelet_noise_floor),
                         (0.1, 2.0, 0.02))
        with self.assertRaisesRegex(ValueError, "supported by train_abs.py"):
            train_block.training(None, opt, None, [])
        for field in ("lambda_wavelet_detail", "wavelet_noise_multiplier", "wavelet_noise_floor"):
            opt = group.extract(parser.parse_args([]))
            setattr(opt, field, float("nan"))
            with self.assertRaisesRegex(ValueError, field):
                train_abs.validate_wavelet_detail_options(opt)

    def test_legacy_block_signature_ignores_wavelet_options(self):
        opt = OptimizationParams(ArgumentParser())
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "stage1.pth")
            with open(path, "wb") as file:
                file.write(b"checkpoint")
            args = SimpleNamespace(value=1)
            before = train_block.block_run_signature(path, [], args, opt, args)
            abs_before = train_abs.block_run_signature(path, [], args, opt, args)
            opt.lambda_wavelet_detail = 0.1
            opt.wavelet_noise_multiplier = 2
            opt.wavelet_noise_floor = 0.02
            self.assertEqual(before, train_block.block_run_signature(path, [], args, opt, args))
            self.assertNotEqual(abs_before, train_abs.block_run_signature(path, [], args, opt, args))


if __name__ == "__main__":
    unittest.main()
