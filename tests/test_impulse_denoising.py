import unittest
from argparse import ArgumentParser
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import train_abs
import train_multi_res
from arguments import args_block, args_multi_res


class ImpulseDenoisingTests(unittest.TestCase):
    def test_filter_does_not_mutate_input(self):
        clean = torch.full((3, 32, 32), 0.4)
        noisy = clean.clone()
        noisy[:, 5, 5] = 0.
        noisy[:, 10, 10] = 1.
        noisy[:, 15, 15] = torch.tensor([1., 0., 0.7])
        noisy[0, 20, 20] = 1.
        original = noisy.clone()
        result = train_abs.remove_impulse_noise(noisy)
        self.assertEqual(result.shape, noisy.shape)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(noisy, original, rtol=0, atol=0)

    def test_edges_lines_checkerboard_and_gradient_are_preserved(self):
        images = []
        edge = torch.zeros(3, 32, 32)
        edge[:, :, 16:] = 1.
        images.append(edge)
        lines = torch.zeros(3, 32, 32)
        lines[:, :, 15] = 1.
        images.append(lines)
        checker = ((torch.arange(32)[:, None] + torch.arange(32)[None, :]) % 2).float()
        images.append(checker.expand(3, -1, -1))
        for image in images:
            with self.subTest(image_shape=image.shape):
                result = train_abs.remove_impulse_noise(image)
                torch.testing.assert_close(result[:, 4:-4, 4:-4], image[:, 4:-4, 4:-4],
                                           rtol=0, atol=1e-6)
                torch.testing.assert_close(result, image, rtol=0, atol=0.03)
        ramp = torch.arange(32).float().div(31).view(1, 1, 32).expand(3, 32, 32)
        filtered = train_abs.remove_impulse_noise(ramp)
        self.assertTrue((filtered[:, :, 1:] >= filtered[:, :, :-1]).all())
        self.assertLess((filtered - ramp).abs().max().item(), 0.15)

    def test_exact_49_by_49_reference(self):
        torch.manual_seed(34)
        image = torch.rand(3, 6, 8)
        expected = image
        offsets = torch.arange(-24, 25, dtype=image.dtype)
        spatial = torch.exp(-(offsets[:, None].square() + offsets[None, :].square()) /
                            (2 * 12.0 ** 2)).reshape(2401, 1, 1)
        for _ in range(2):
            padded = torch.nn.functional.pad(expected.unsqueeze(0), (24, 24, 24, 24), mode="replicate")
            neighbors = torch.nn.functional.unfold(padded, (49, 49)).reshape(3, 2401, 6, 8).permute(1, 0, 2, 3)
            difference = neighbors - expected.unsqueeze(0)
            weights = spatial * torch.exp(-difference.square().mean(dim=1) / (2 * 0.15 ** 2))
            expected = expected + (weights.unsqueeze(1) * difference).sum(0) / weights.sum(0).unsqueeze(0)
        torch.testing.assert_close(train_abs.remove_impulse_noise(image), expected, rtol=1e-5, atol=1e-6)

    def test_distant_pixels_in_window_contribute(self):
        image = torch.full((3, 64, 64), 0.4)
        changed = image.clone()
        changed[:, 32, 56] = 0.5
        result = train_abs.remove_impulse_noise(changed)
        self.assertGreater((result[:, 32, 32] - 0.4).min().item(), 1e-6)

    def test_high_iso_noise_reduction_and_edge_detail(self):
        torch.manual_seed(17)
        flat = torch.tensor([0.3, 0.5, 0.7]).view(3, 1, 1).expand(3, 128, 128)
        for sigma in (0.03, 0.05, 0.08, 0.12):
            with self.subTest(sigma=sigma):
                noisy = (flat + sigma * torch.randn_like(flat)).clamp(0, 1)
                denoised = train_abs.remove_impulse_noise(noisy)
                before = (noisy - flat).square().mean()
                after = (denoised - flat).square().mean()
                self.assertLess(after.item(), before.item() * 0.3)

        edge = torch.full((3, 128, 128), 0.2)
        edge[:, :, 64:] = 0.8
        edge[:, :, 32] = 0.8
        noisy = (edge + 0.05 * torch.randn_like(edge)).clamp(0, 1)
        denoised = train_abs.remove_impulse_noise(noisy)
        self.assertLess((denoised - edge).square().mean().item(),
                        (noisy - edge).square().mean().item() * 0.6)
        self.assertGreater((denoised[:, :, 64:66].mean() -
                            denoised[:, :, 62:64].mean()).item(), 0.55)
        self.assertGreater(denoised[:, :, 32].mean().item(), 0.75)
        self.assertLess(denoised[:, :, 31].mean().item(), 0.25)

    def test_reduces_noise_more_than_previous_filter(self):
        generator = torch.Generator().manual_seed(7)
        clean = torch.full((3, 64, 64), 0.5)
        offsets = torch.arange(-2, 3, dtype=clean.dtype)
        spatial = torch.exp(-(offsets[:, None].square() + offsets[None, :].square()) /
                            (2 * 1.4 ** 2)).reshape(25, 1, 1)
        for sigma in (0.08, 0.12, 0.18):
            with self.subTest(sigma=sigma):
                noisy = (clean + sigma * torch.randn(clean.shape, generator=generator)).clamp(0, 1)
                padded = torch.nn.functional.pad(noisy.unsqueeze(0), (2, 2, 2, 2), mode="replicate")[0]
                neighbors = torch.stack([padded[:, y:y + 64, x:x + 64]
                                         for y in range(5) for x in range(5)])
                difference = neighbors - noisy.unsqueeze(0)
                weights = spatial * torch.exp(-difference.square().mean(dim=1) / (2 * 0.15 ** 2))
                previous = noisy + (weights.unsqueeze(1) * difference).sum(0) / weights.sum(0).unsqueeze(0)
                current = train_abs.remove_impulse_noise(noisy)
                self.assertLess((current - clean).square().mean().item(),
                                (previous - clean).square().mean().item() * 0.5)

    def test_denoising_ignores_mask_but_loss_still_uses_it(self):
        image = torch.full((3, 7, 7), 0.4)
        gt = image.clone()
        gt[:, 1, 1] = 0.45
        gt[:, 3, 3] = 0.35
        mask = torch.zeros(7, 7, dtype=torch.bool)
        mask[3, 3] = True
        opt = SimpleNamespace(margin=0, lambda_dssim=0.2, denoise_gt_image=True)
        camera = SimpleNamespace(image_name="test")
        _, metrics, filtered = train_abs.appearance_losses(image, gt, mask, camera, opt)
        torch.testing.assert_close(filtered, train_abs.remove_impulse_noise(gt))
        self.assertNotEqual(filtered[:, 1, 1].tolist(), gt[:, 1, 1].tolist())
        self.assertLess(metrics["l1_loss"].item(), 0.05)
        opt.denoise_gt_image = False
        _, metrics, unfiltered = train_abs.appearance_losses(image, gt, mask, camera, opt)
        self.assertIs(unfiltered, gt)
        self.assertAlmostEqual(metrics["l1_loss"].item(), 0.05, places=6)

    def test_tile_boundaries(self):
        image = torch.full((3, 517, 517), 0.4)
        image[:, 512, 512] = 0.45
        image[:, 513, 400] = 0.35
        result = train_abs.remove_impulse_noise(image)
        self.assertLess(abs(result[0, 512, 512].item() - 0.4), 0.02)
        self.assertLess(abs(result[0, 513, 400].item() - 0.4), 0.02)

        torch.manual_seed(8)
        noisy = torch.rand(3, 310, 310)
        result = train_abs.remove_impulse_noise(noisy)
        for y, x in ((255, 255), (256, 256), (255, 256), (256, 255)):
            local = train_abs.remove_impulse_noise(noisy[:, y - 48:y + 49, x - 48:x + 49])
            torch.testing.assert_close(result[:, y, x], local[:, 48, 48], rtol=0, atol=1e-6)

    def test_loss_uses_filtered_target_in_both_terms_and_option_disables_it(self):
        gt = torch.full((3, 9, 9), 0.4)
        gt[:, 4, 4] = torch.tensor([0.45, 0.35, 0.45])
        expected = train_abs.remove_impulse_noise(gt)
        image = torch.zeros_like(gt, requires_grad=True)
        refined = torch.full_like(gt, 0.2, requires_grad=True)
        mask = torch.ones(9, 9, dtype=torch.bool)
        camera = SimpleNamespace(image_name="test")
        for enabled in (True, False):
            opt = SimpleNamespace(margin=1, lambda_dssim=0.2, denoise_gt_image=enabled)
            targets = []

            def l1(output, target):
                targets.append(target.detach().clone())
                return (output - target).abs().mean()

            def ssim(output, target, mask):
                targets.append(target.detach().clone())
                return (output - target).square().mean()

            with patch.object(train_abs, "l1_loss", side_effect=l1), \
                    patch.object(train_abs, "ssim", side_effect=ssim):
                loss, _, filtered = train_abs.appearance_losses(image, gt, mask, camera, opt, refined)
            reference = (expected if enabled else gt)[:, 1:-1, 1:-1]
            torch.testing.assert_close(filtered, expected if enabled else gt)
            torch.testing.assert_close(targets[0], reference[:, mask[1:-1, 1:-1]])
            torch.testing.assert_close(targets[1], reference)
            loss.backward()
        self.assertIsNotNone(image.grad)
        self.assertIsNotNone(refined.grad)
        torch.testing.assert_close(gt[:, 4, 4], torch.tensor([0.45, 0.35, 0.45]))

    def test_arguments_and_small_images(self):
        for module in (args_block, args_multi_res):
            parser = ArgumentParser()
            group = module.OptimizationParams(parser)
            self.assertTrue(group.extract(parser.parse_args([])).denoise_gt_image)
            self.assertFalse(group.extract(parser.parse_args(
                ["--denoise_gt_image", "False"])).denoise_gt_image)
        small = torch.ones(3, 2, 2)
        torch.testing.assert_close(train_abs.remove_impulse_noise(small), small)
        self.assertEqual(train_abs.remove_impulse_noise(torch.empty(3, 0, 2)).shape, (3, 0, 2))
        with self.assertRaisesRegex(ValueError, "3-channel CHW"):
            train_abs.remove_impulse_noise(torch.ones(2, 2))

    def test_default_and_invalid_cropped_mask(self):
        image = torch.full((3, 7, 7), 0.4)
        gt = image.clone()
        gt[:, 1, 3] = 0.45
        opt = SimpleNamespace(margin=1, lambda_dssim=0.2)
        camera = SimpleNamespace(image_name="empty-mask")
        _, metrics, filtered = train_abs.appearance_losses(image, gt, None, camera, opt)
        self.assertGreater(metrics["l1_loss"].item(), 0.)
        torch.testing.assert_close(filtered, train_abs.remove_impulse_noise(gt))
        opt.denoise_gt_image = False
        _, metrics, filtered = train_abs.appearance_losses(image, gt, None, camera, opt)
        self.assertIs(filtered, gt)
        self.assertGreater(metrics["l1_loss"].item(), 0.)
        with self.assertRaisesRegex(ValueError, "Mask has no valid pixels"):
            train_abs.appearance_losses(image, gt, torch.zeros(7, 7, dtype=torch.bool), camera, opt)

    def test_training_visualization_receives_loss_target(self):
        for trainer in (train_abs, train_multi_res):
            for enabled in (True, False):
                with self.subTest(trainer=trainer.__name__, enabled=enabled):
                    gt = torch.full((3, 7, 7), 0.4)
                    gt[:, 2, 2] = 0.45
                    gt[:, 3, 3] = 1.
                    original = gt.clone()
                    camera = SimpleNamespace(image_name="test", original_image=gt)
                    weight = torch.nn.Parameter(torch.tensor(0.2))
                    gaussians = SimpleNamespace(
                        optimizer=torch.optim.SGD([weight], lr=0.01),
                        update_learning_rate=Mock(),
                    )
                    opt = SimpleNamespace(
                        margin=0, lambda_dssim=0.2, denoise_gt_image=enabled,
                        iterations=100, random_background=False, image_mask=False,
                        densify=False, abs_grad=False, verbose=True, lambda_alpha=0.,
                        depth_normal_from_iter=101, lambda_gt_depth_normal=0,
                    )
                    sampler = Mock()
                    sampler.next.return_value = camera
                    sampler.next_window.return_value = (camera, [camera])
                    def render(*args, **kwargs):
                        return {
                            "render": weight.expand(3, 7, 7),
                            "alpha": torch.ones(1, 7, 7),
                            "depth_normals": torch.zeros(7, 7, 3),
                        }

                    with patch.object(trainer, "ViewpointSampler", return_value=sampler), \
                            patch.object(trainer, "render", side_effect=render), \
                            patch.object(trainer, "tqdm", return_value=Mock()), \
                            patch.object(trainer, "visualizer_rgb") as visualize:
                        scene = SimpleNamespace(model_path="unused")
                        dataset = SimpleNamespace(load_all_images=True)
                        if trainer is train_abs:
                            trainer.train_stage(
                                scene, gaussians, [camera], dataset, opt, SimpleNamespace(),
                                torch.zeros(3), 100, "stage1", "l", None, Mock(),
                                100, 0, -1, first_iter=99,
                            )
                        else:
                            trainer.train_resolution(
                                scene, gaussians, [camera], dataset, opt, SimpleNamespace(),
                                torch.zeros(3), 8, 99, None, None, None, None, None,
                                None, None, (), Mock(), -1,
                            )
                    visual_gt = visualize.call_args.args[0]["gt_image"]
                    expected = train_abs.remove_impulse_noise(gt) if enabled else gt
                    torch.testing.assert_close(visual_gt, expected)
                    if enabled:
                        self.assertFalse(torch.equal(visual_gt, gt))
                    torch.testing.assert_close(gt, original, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_loss_backward(self):
        gt = torch.full((3, 32, 32), 0.4, device="cuda")
        gt[:, 10, 10] = 0.45
        image = torch.full_like(gt, 0.2, requires_grad=True)
        opt = SimpleNamespace(margin=0, lambda_dssim=0.2, denoise_gt_image=True)
        loss, _, filtered = train_abs.appearance_losses(
            image, gt, torch.ones(32, 32, dtype=torch.bool, device="cuda"),
            SimpleNamespace(image_name="cuda"), opt,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(image.grad).all().item())
        self.assertLess(abs(filtered[0, 10, 10].item() - 0.4), 0.02)
        torch.testing.assert_close(filtered.cpu(), train_abs.remove_impulse_noise(gt.cpu()))


if __name__ == "__main__":
    unittest.main()
