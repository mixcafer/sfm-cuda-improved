"""Two-view estimation with outliers and SIFT stream parity."""

import ctypes as c
from pathlib import Path

import numpy as np
import torch

lib = c.CDLL(str(Path(__file__).with_name("libgpu_pairs.so")))
kernel = lib.gpu_pairs
kernel.argtypes = [c.c_int] * 3 + [c.c_void_p] * 7
kernel.restype = c.c_int


def run(xy, m, K, repeats=5):
    n, P = xy.shape[:2]
    i, j = m[:, :2].astype(np.int64).T
    L = n * (n - 1) // 2
    idx = i * (2 * n - 1 - i) // 2 + j - i - 1
    assert (i < j).all() and (np.diff(idx) >= 0).all()
    counts = np.bincount(idx, minlength=L)
    assert counts.max() <= P
    cuts = np.r_[0, counts.cumsum()].astype(np.int32)
    device = [
        torch.from_numpy(np.ascontiguousarray(x)).cuda()
        for x in (xy.astype(np.float32), m.astype(np.float32), cuts, K.astype(np.float64))
    ]
    edges = torch.empty((L, 14), dtype=torch.float64, device="cuda")
    mask = torch.empty(len(m), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream()
    args = (n, P, L, *[x.data_ptr() for x in (*device, edges, mask)], stream.cuda_stream)
    assert kernel(*args) == 0
    stream.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        assert kernel(*args) == 0
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / repeats
    mask = mask.cpu().numpy()
    edge = edges.cpu().numpy()
    assert np.isfinite(edge).all()
    assert (mask < 2).all()
    assert np.array_equal(edge[:, 13], np.bincount(idx, weights=mask, minlength=L))
    valid = edge[:, 13] > 0
    print(
        "images",
        n,
        "pairs",
        len(edge),
        "input pairs >=18",
        (counts >= 18).sum(),
        "valid",
        valid.sum(),
        "inliers",
        mask.sum(),
        "ms",
        ms,
        flush=True,
    )
    q = edge[valid]
    R = q[:, :9].reshape(-1, 3, 3)
    assert np.abs(np.linalg.det(R) - 1).max() < 1.0e-4
    assert np.abs(np.linalg.norm(q[:, 9:12], axis=1) - 1).max() < 1.0e-4
    assert (q[:, 12] > 0).all()
    ai, bi = np.triu_indices(n, k=1)
    return (
        ai[valid],
        bi[valid],
        R,
        q[:, 9:12],
        q[:, 12],
        q[:, 13].astype(int),
        cuts[:-1][valid],
        cuts[1:][valid],
    )


def synthetic():
    rng = np.random.default_rng(3)
    P = 730
    X = rng.uniform([-1.0, -0.8, 2.0], [1.0, 0.8, 5.0], size=(P, 3))
    axis = np.array([0.02, 0.15, 0.01])
    angle = np.linalg.norm(axis)
    x, y, z = axis / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    R = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
    t = np.array([-0.31, 0.04, 0.02])
    K = np.array([[570.0, 0, 384], [0, 570, 256], [0, 0, 1.0]])
    y = np.stack([X, X @ R.T + t]) @ K.T
    xy = y[:, :, :2] / y[:, :, 2:]
    xy += rng.normal(0, 0.24, xy.shape)
    xy[1, ::5] = rng.uniform([50, 50], [700, 460], size=xy[1, ::5].shape)
    ids = np.arange(P)
    m = np.column_stack([ids * 0, ids * 0 + 1, ids, ids, np.ones(P)])
    _, _, r, d, b, cnt, *_ = run(xy, m, K)
    ang = np.rad2deg(np.arccos(np.clip((np.trace(r[0] @ R.T) - 1) / 2, -1, 1)))
    print(
        "angular error",
        ang,
        "translation cosine",
        d[0] @ t / np.linalg.norm(t),
        "median inverse depth",
        b[0],
        "expected",
        np.median(np.linalg.norm(t) / X[:, 2]),
    )
    assert ang < 1 and d[0] @ t / np.linalg.norm(t) > 0.98 and cnt[0] > 500


def test_sift_stream():
    import sift_cuda

    g = np.random.default_rng(14).integers(0, 256, (3, 256, 384), dtype=np.uint8)
    g[0] = 0
    xy, d = sift_cuda.extract(g, limit=512, first_octave=-1)
    fn = sift_cuda._lib.sift_device
    fn.argtypes = sift_cuda._kernel.argtypes + [c.c_void_p]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gray = torch.from_numpy(g).cuda()
        points = torch.empty(xy.shape, dtype=torch.float32, device="cuda")
        desc = torch.empty(d.shape, dtype=torch.uint8, device="cuda")
        args = (
            gray.data_ptr(),
            *g.shape,
            512,
            -1,
            1,
            0.018,
            10.0,
            points.data_ptr(),
            desc.data_ptr(),
            stream.cuda_stream,
        )
        assert fn(*args) == 0
    stream.synchronize()
    np.testing.assert_array_equal(points.cpu().numpy(), xy)
    np.testing.assert_array_equal(desc.cpu().numpy(), d)
    print("SIFT custom stream equals host output")


if __name__ == "__main__":
    synthetic()
    test_sift_stream()
