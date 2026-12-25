"""CUDA Graph replay, negative case, and reciprocal track pruning for the global solver."""

import cv2
import numpy as np
import torch
from resident import MIN_SUPPORT, SfM, filter_support


def test_support():
    # After dropping camera 4, camera 3 loses its last required observation.
    # The first three cameras form an independent, well-supported group.
    obs = []
    for j in range(MIN_SUPPORT):
        obs.extend((i, j, 0, 0) for i in [0, 1, 2])
    for j in range(MIN_SUPPORT):
        obs.extend((i, j + MIN_SUPPORT, 0, 0) for i in [3, 4 if not j else 2])
    X, o, c = filter_support(np.zeros((MIN_SUPPORT * 2, 3)), np.array(obs, dtype=float), 5)
    assert len(X) == MIN_SUPPORT and len(o) == 3 * MIN_SUPPORT
    np.testing.assert_array_equal(c, [MIN_SUPPORT] * 3 + [0, 0])


def synthetic_scene():
    """Translate a camera past textured horizontal layers at different depths."""
    rng = np.random.default_rng(32)
    w, h = 513, 381
    shifts = [(0, 0), (1, 1), (2, 1), (3, 0), (3, -1), (1, -2), (-1, -1), (-2, 1)]
    disparities = [5, 8, 4, 7]
    patch = rng.integers(0, 256, (h + 100, w + 100), dtype=np.uint8)
    patch = cv2.GaussianBlur(patch, (3, 3), 0.75)
    gray = np.empty((len(shifts), h, w), dtype=np.uint8)
    for j, (x, y) in enumerate(shifts):
        for stripe, disparity in enumerate(disparities):
            i, k = stripe * h // len(disparities), (stripe + 1) * h // len(disparities)
            u, v = 50 + x * disparity, 50 + y * disparity
            gray[j, i:k] = patch[v + i : v + k, u : u + w]
    K = np.array([[450.0, 0.0, w / 2], [0.0, 450.0, h / 2], [0.0, 0.0, 1.0]])
    return gray, K


def test_graph():
    with torch.cuda.stream(torch.cuda.Stream()):
        g, K = synthetic_scene()
        # Exercise non-aligned descriptor counts and non-tiled image dimensions.
        work = SfM(len(g), (g.shape[2], g.shape[1]), 1025)
        work.gray.copy_(torch.from_numpy(g))
        work.K.copy_(torch.from_numpy(K))
        work.compute()
        P, _, _, a = work.result()
        graph = work.capture()
        graph.replay()
        Q, _, _, b = work.result()
        print(
            "direct / replay",
            [(item["registered"], item["points"], item["observations"]) for item in [a, b]],
        )
        assert a["registered"] == b["registered"] == len(g)
        assert a["matches"] == b["matches"]
        # Floating-point reductions and parallel track formation can change a few inliers.
        assert abs(a["observations"] - b["observations"]) < 0.005 * a["observations"]
        np.testing.assert_allclose(P, Q, atol=0.002, rtol=0.002)
        work.gray.zero_()
        graph.replay()
        try:
            work.result()
        except RuntimeError as exc:
            assert "triangulation" in str(exc), exc
        else:
            raise AssertionError("Blank input produced a model")
        work.gray.copy_(torch.from_numpy(g))
        graph.replay()
        assert work.result()[-1]["registered"] == len(g)


if __name__ == "__main__":
    test_support()
    test_graph()
    print("PASS")
