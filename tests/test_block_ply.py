import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from plyfile import PlyData

import train_abs
from scene.gaussian_model import GaussianModel


class BlockPlyTests(unittest.TestCase):
    @staticmethod
    def region():
        return {
            "basis": torch.eye(3, dtype=torch.float64)[:, :2],
            "lower": torch.full((2,), -float("inf"), dtype=torch.float64),
            "upper": torch.full((2,), float("inf"), dtype=torch.float64),
        }

    def make_block(self):
        torch.manual_seed(42)
        block = GaussianModel(1)
        block.active_sh_degree = 1
        block.spatial_lr_scale = 1.
        block._xyz = torch.randn(4, 3)
        block._features_dc = torch.randn(4, 1, 3)
        block._features_rest = torch.randn(4, 3, 3)
        block._opacity = torch.randn(4, 1)
        block._scaling = torch.randn(4, 3)
        block._rotation = torch.randn(4, 4)
        return block

    def test_ply_matches_saved_block_attributes(self):
        block = self.make_block()
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block_0001.pth")
            train_abs.save_block(path, block, "signature", [], False, region=self.region())
            saved = train_abs.load_block(path, "signature", [], False)["gaussians"]
            vertices = PlyData.read(os.path.join(output, "block_0001.ply"))["vertex"]
            self.assertEqual(len(vertices), 4)
            for prefix, tensor in (
                ("f_dc_", saved["_features_dc"].transpose(1, 2).flatten(1)),
                ("f_rest_", saved["_features_rest"].transpose(1, 2).flatten(1)),
                ("scale_", saved["_scaling"]),
                ("rot_", saved["_rotation"]),
            ):
                for index in range(tensor.shape[1]):
                    np.testing.assert_allclose(vertices[f"{prefix}{index}"], tensor[:, index].numpy())
            for index, name in enumerate(("x", "y", "z")):
                np.testing.assert_allclose(vertices[name], saved["_xyz"][:, index].numpy())
            np.testing.assert_allclose(vertices["opacity"], saved["_opacity"][:, 0].numpy())

    def test_failed_ply_export_does_not_mark_block_complete(self):
        block = self.make_block()
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block_0001.pth")
            with patch.object(block, "save_ply", side_effect=OSError("export failed")):
                with self.assertRaisesRegex(OSError, "export failed"):
                    train_abs.save_block(path, block, "signature", [], False, region=self.region())
            self.assertEqual(os.listdir(output), [])

    @unittest.skipUnless(torch.cuda.is_available(), "GaussianModel.load_ply requires CUDA")
    def test_saved_ply_loads_as_gaussian_model(self):
        block = self.make_block()
        with tempfile.TemporaryDirectory() as output:
            path = os.path.join(output, "block.pth")
            train_abs.save_block(path, block, "signature", [], False, region=self.region())
            restored = GaussianModel(1)
            restored.load_ply(os.path.join(output, "block.ply"))
            for name in train_abs.GAUSSIAN_ATTRIBUTES:
                torch.testing.assert_close(getattr(restored, name).cpu(), getattr(block, name))


if __name__ == "__main__":
    unittest.main()
