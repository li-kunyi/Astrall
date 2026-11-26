import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from correct_lx_point_cloud import (
    CORRECTED_POINT,
    LX_HEADER,
    build_parser,
    correct_lx_to_ply,
)


class CorrectLXPointCloudTests(unittest.TestCase):
    def _write_lx(self, path, pose, points, unknown0=2):
        with path.open("wb") as stream:
            stream.write(
                LX_HEADER.pack(
                    unknown0,
                    *pose,
                    0,
                    1.0,
                    0,
                    len(points),
                )
            )
            for point in points:
                stream.write(struct.pack("<fffI", *point))
            stream.write(b"\x10\x20\x30\x40")

    def _read_corrected_points(self, path):
        with path.open("rb") as stream:
            while stream.readline() != b"end_header\n":
                pass
            return np.fromfile(stream, dtype=CORRECTED_POINT)

    def test_applies_lx_pose_as_documented_and_preserves_frame_and_color(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lx_path = root / "scan.lx"
            ply_path = root / "corrected.ply"
            quaternion_z_90 = 2 ** -0.5
            self._write_lx(
                lx_path,
                (1.0, 2.0, 3.0, 0.0, 0.0, quaternion_z_90, quaternion_z_90),
                [(1.0, 0.0, 0.0, 0x00112233)],
            )

            written = correct_lx_to_ply(lx_path, ply_path)

            points = self._read_corrected_points(ply_path)
            self.assertEqual(written, 1)
            self.assertEqual(len(points), 1)
            np.testing.assert_allclose(
                [points[0]["x"], points[0]["y"], points[0]["z"]],
                [1.0, 3.0, 3.0],
                atol=1e-6,
            )
            self.assertEqual(
                (int(points[0]["red"]), int(points[0]["green"]), int(points[0]["blue"])),
                (51, 34, 17),
            )
            self.assertEqual(int(points[0]["frame_index"]), 0)
            header = ply_path.read_bytes().split(b"end_header\n", 1)[0]
            self.assertIn(b"comment coordinates global\n", header)
            self.assertIn(b"comment lx_pose_direction local-to-global\n", header)

    def test_uses_only_lx_pose_with_documented_forward_transform(self):
        args = build_parser().parse_args(["scan.lx", "corrected.ply"])
        self.assertFalse(hasattr(args, "pose_direction"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lx_path = root / "scan.lx"
            ply_path = root / "corrected.ply"
            self._write_lx(
                lx_path,
                (1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
                [(2.0, 4.0, 6.0, 0x00010203)],
                unknown0=0,
            )

            correct_lx_to_ply(lx_path, ply_path)

            points = self._read_corrected_points(ply_path)
            np.testing.assert_allclose(
                [points[0]["x"], points[0]["y"], points[0]["z"]],
                [3.0, 6.0, 9.0],
                atol=1e-6,
            )
            header = ply_path.read_bytes().split(b"end_header\n", 1)[0]
            self.assertIn(b"comment lx_pose_direction local-to-global\n", header)


if __name__ == "__main__":
    unittest.main()
