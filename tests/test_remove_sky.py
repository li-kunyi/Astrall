import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from scripts.remove_sky import filter_checkpoint, remove_sky
from utils.sky_utils import load_sky_bounds, save_sky_bounds


def make_checkpoint():
    count = 4
    xyz = torch.nn.Parameter(torch.tensor([[0., 0., 0.], [1., 0., 0.],
                                           [1.01, 0., 0.], [2., 0., 0.]]))
    dc = torch.nn.Parameter(torch.arange(count * 3, dtype=torch.float32).reshape(count, 1, 3))
    rest = torch.nn.Parameter(torch.empty(count, 0, 3))
    scaling = torch.nn.Parameter(torch.ones(count, 3))
    rotation = torch.nn.Parameter(torch.ones(count, 4))
    opacity = torch.nn.Parameter(torch.zeros(count, 1))
    groups = [("xyz", xyz), ("f_dc", dc), ("f_rest", rest), ("scaling", scaling),
              ("rotation", rotation), ("opacity", opacity)]
    optimizer = torch.optim.Adam([{"name": name, "params": [value]} for name, value in groups])
    sum(value.sum() for _, value in groups).backward()
    optimizer.step()
    with torch.no_grad():
        xyz.copy_(torch.tensor([[0., 0., 0.], [1., 0., 0.], [1.01, 0., 0.], [2., 0., 0.]]))
    return (
        0, xyz, dc, rest, scaling, rotation, opacity,
        torch.arange(count * 3).reshape(count, 3).float(), None,
        torch.arange(count).reshape(count, 1).float(),
        torch.arange(count * 2).reshape(count, 2).float(),
        torch.arange(count).float(), torch.zeros(count, 1), torch.ones(count, 1),
        optimizer.state_dict(), 1.,
    )


class RemoveSkyTests(unittest.TestCase):
    def test_export_preserves_original_and_filters_all_aligned_state(self):
        bounds = {"center": [0., 0., 0.], "radius": 1.}
        params = make_checkpoint()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            torch.save((params, 123), source / "gaussians.pth")
            save_sky_bounds(source, bounds)
            (source / "mlp.pth").write_bytes(b"mlp")
            (source / "lang_feat.pth").write_bytes(b"separate features")
            before = hashlib.sha256((source / "gaussians.pth").read_bytes()).digest()
            output = root / "cleaned"
            with self.assertWarnsRegex(UserWarning, "not filtered or copied"):
                self.assertEqual(remove_sky(source, output), 2)
            self.assertFalse((output / "lang_feat.pth").exists())
            self.assertEqual(hashlib.sha256((source / "gaussians.pth").read_bytes()).digest(), before)
            self.assertEqual((output / "mlp.pth").read_bytes(), b"mlp")
            self.assertEqual(load_sky_bounds(output, True), bounds)
            result, iteration = torch.load(output / "gaussians.pth", weights_only=False)
            self.assertEqual(iteration, 123)
            for index in range(1, 14):
                if params[index] is not None:
                    torch.testing.assert_close(result[index], params[index][:2])
            vertices = PlyData.read(output / "point_cloud.ply")["vertex"]
            np.testing.assert_allclose(vertices["x"], [0., 1.])
            for group in result[14]["param_groups"]:
                param_id = group["params"][0]
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        result[14]["state"][param_id][key], params[14]["state"][param_id][key][:2],
                    )

            index_by_name = {"xyz": 1, "f_dc": 2, "f_rest": 3,
                             "scaling": 4, "rotation": 5, "opacity": 6}
            groups = [{"name": group["name"], "params": [result[index_by_name[group["name"]]]]}
                      for group in result[14]["param_groups"]]
            optimizer = torch.optim.Adam(groups)
            optimizer.load_state_dict(result[14])
            sum(group["params"][0].sum() for group in optimizer.param_groups).backward()
            optimizer.step()

            with self.assertRaises(FileExistsError):
                remove_sky(source, output)

    def test_rejects_bad_bounds_points_and_optimizer_without_output(self):
        params = make_checkpoint()
        bounds = {"center": [0., 0., 0.], "radius": 1.}
        with self.assertRaisesRegex(ValueError, "remove all"):
            filter_checkpoint(params, {"center": [10., 0., 0.], "radius": 1.})
        bad = list(params)
        bad[1] = torch.full((4, 3), float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            filter_checkpoint(bad, bounds)
        bad = list(params)
        bad[10] = torch.ones(3, 2)
        with self.assertRaisesRegex(ValueError, "index 10"):
            filter_checkpoint(bad, bounds)
        bad = make_checkpoint()
        group_id = bad[14]["param_groups"][0]["params"][0]
        bad[14]["state"][group_id]["exp_avg"] = torch.zeros(3, 3)
        with self.assertRaisesRegex(ValueError, "optimizer state shape"):
            filter_checkpoint(bad, bounds)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save((params, 1), root / "gaussians.pth")
            output = root / "cleaned"
            with self.assertRaises(FileNotFoundError):
                remove_sky(root, output)
            self.assertFalse(output.exists())
            save_sky_bounds(root, None)
            with self.assertRaisesRegex(ValueError, "does not contain"):
                remove_sky(root, output)
            self.assertFalse(output.exists())

    def test_cli_uses_explicit_boundary_and_filters_combined_features(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pth"
            bounds_dir = root / "bounds"
            bounds_dir.mkdir()
            save_sky_bounds(bounds_dir, {"center": [0., 0., 0.], "radius": 1.})
            features = torch.arange(20).reshape(4, 5).float()
            torch.save((make_checkpoint() + (features,), 7), source)
            output = root / "output"
            result = subprocess.run(
                [sys.executable, "scripts/remove_sky.py", "--input", str(source),
                 "--bounds", str(bounds_dir / "sky_bounds.json"), "--output", str(output)],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            self.assertIn("Removed 2 Gaussians", result.stdout)
            saved, iteration = torch.load(output / "gaussians.pth", weights_only=False)
            self.assertEqual(iteration, 7)
            torch.testing.assert_close(saved[16], features[:2])


if __name__ == "__main__":
    unittest.main()
