"""Optional evaluation tests need only NumPy and SciPy."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("scipy"), "install scipy to check pose alignment")
class EvaluationTest(unittest.TestCase):
    def test_straight_train_path_and_unseen_camera(self):
        from scipy.spatial.transform import Rotation

        from evaluate import fit_similarity

        ref = np.tile(np.eye(4), (4, 1, 1))
        ref[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [1.5, 3, -1]]
        ref[-1, :3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
        # Twisting about a straight trajectory cannot be recovered from its centers alone.
        rotation = Rotation.from_euler("x", 0.9).as_matrix()
        est = ref.copy()
        est[:, :3, :3] = rotation @ ref[:, :3, :3]
        est[:, :3, 3] = 3 * ref[:, :3, 3] @ rotation.T + [9, -5, 2]
        project, stats, _ = fit_similarity(ref[:-1], est[:-1])
        np.testing.assert_allclose(project(ref[-1:]), est[-1:], atol=1e-10)
        self.assertLess(stats["center_rmse_pct"], 1e-10)
        self.assertLess(stats["median_rotation_deg"], 1e-10)

    def test_explicit_and_regular_holdouts(self):
        from evaluate import split_names

        files = list("abcdef")
        self.assertEqual(split_names(files, 3, None), (list("bcef"), list("ad")))
        with self.assertRaises(ValueError):
            split_names(files, 0, None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(json.dumps({"train": files[:4], "test": files[4:]}))
            self.assertEqual(split_names(files, 0, path), (files[:4], files[4:]))
            path.write_text(json.dumps({"train": files[:4], "test": files[3:]}))
            with self.assertRaises(ValueError):
                split_names(files, 0, path)
