"""Build a fresh map without any downloaded dataset, learned weights or input poses."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fast_sfm"))
sys.path.insert(0, str(ROOT / "third_party/InstantGS"))


class ReconstructionTest(unittest.TestCase):
    def test_raw_rgb_to_splat(self):
        from test_resident import synthetic_scene
        from utils.ply_utils import read_ply

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input"
            source.mkdir()
            frames, K = synthetic_scene()
            # Index zero is a deliberately unreadable holdout. Any attempt to
            # decode it while estimating poses or training will fail this test.
            (source / "000.jpg").write_bytes(b"held out")
            for i, gray in enumerate(frames, 1):
                Image.fromarray(gray).convert("RGB").save(source / f"{i:03d}.png")
            out = Path(directory) / "reconstruction"
            command = [
                sys.executable,
                str(ROOT / "reconstruct.py"),
                str(source),
                "--out",
                str(out),
                "--holdout",
                "9",
                "--limit",
                "1025",
                "--intrinsics",
                str(K[0, 0]),
                str(K[1, 1]),
                str(K[0, 2]),
                str(K[1, 2]),
            ]
            subprocess.run(command, check=True)
            result = json.loads((out / "result.json").read_text())
            trial = result["trials"][0]
            self.assertEqual(trial["sfm"]["registered"], len(frames))
            project = out / result["project"]
            self.assertFalse((project / "images/000.jpg").exists())
            self.assertEqual(len(list((project / "images").iterdir())), len(frames))
            for file in ["images.bin", "cameras.bin", "points3D.bin"]:
                self.assertGreater((project / "sparse/0" / file).stat().st_size, 0)
            vertices = read_ply(out / "scene.ply")["vertex"]
            self.assertEqual(len(vertices), trial["gaussians"])
            self.assertGreater(len(vertices), 0)
            self.assertEqual(vertices.dtype.itemsize, 62 * 4)
            self.assertTrue(np.isfinite(vertices.view("<f4")).all())
            snapshot = out / "snapshot.png"
            subprocess.run(
                [sys.executable, str(ROOT / "view.py"), str(out), "--snapshot", str(snapshot)],
                check=True,
            )
            with Image.open(snapshot) as img:
                self.assertGreater(float(np.asarray(img).std()), 1.0)
            # Existing results must not be overwritten.
            second = subprocess.run(command, check=False, capture_output=True)
            self.assertEqual(second.returncode, 2)
            self.assertIn(b"empty output directory", second.stderr)
