"""Synthetic triangulation, track consistency, and CUDA Graph tests."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np
import torch

lib = ct.CDLL(str(Path(__file__).with_name("libgpu_tracks.so")))
fn = lib.gpu_tracks
fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 8 + [ct.c_float, ct.c_int, ct.c_void_p]
fn.restype = ct.c_int
with_ids = lib.gpu_tracks_with_ids
with_ids.argtypes = fn.argtypes + [ct.c_void_p]
with_ids.restype = ct.c_int


def run(xy, matches, mask, poses, K, tol=2.0, need=2, repeats=4, graph=False):
    n, p = xy.shape[:2]
    args = [
        torch.as_tensor(np.ascontiguousarray(a), device="cuda", dtype=d)
        for a, d in zip(
            (xy, matches, mask, poses, K),
            (torch.float32, torch.float32, torch.uint8, torch.float64, torch.float64),
        )
    ]
    points = torch.empty((n * p, 3), dtype=torch.float64, device="cuda")
    obs = torch.empty((n * p, 4), dtype=torch.float64, device="cuda")
    counts = torch.empty(2, dtype=torch.int32, device="cuda")
    keypoints = torch.full((n * p,), -1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.current_stream()
    ptrs = [a.data_ptr() for a in (*args, points, obs, counts)]

    def launch(save_ids=True):
        args = n, p, len(matches), *ptrs, tol, need
        code = (
            with_ids(*args, keypoints.data_ptr(), stream.cuda_stream)
            if save_ids
            else fn(*args, stream.cuda_stream)
        )
        if code:
            raise RuntimeError("GPU track linking failed with CUDA error " + str(code))

    launch(False)
    stream.synchronize()
    a, b = counts.tolist()
    assert 0 <= a <= b <= n * p
    xyz, rows = points[:a].cpu().numpy(), obs[:b].cpu().numpy()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    replay = launch
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=stream):
            launch()
        replay = captured.replay
        replay()
    start.record(stream)
    for _ in range(repeats):
        replay()
    end.record(stream)
    end.synchronize()
    elapsed = start.elapsed_time(end) / repeats
    assert counts.tolist() == [a, b]
    np.testing.assert_array_equal(xyz, points[:a].cpu().numpy())
    np.testing.assert_array_equal(rows, obs[:b].cpu().numpy())
    if not b:
        return xyz, rows
    assert np.isfinite(xyz).all() and np.isfinite(rows).all()
    cam, ids = rows[:, :2].astype(np.int64).T
    keys = keypoints[:b].cpu().numpy()
    assert keys.min() >= 0 and keys.max() < p
    np.testing.assert_array_equal(xy[cam, keys].astype("f"), rows[:, 2:])
    assert ids[0] == 0 and ids[-1] == a - 1 and np.all(np.diff(ids) >= 0)
    assert np.bincount(ids, minlength=a).min() >= need
    assert len(np.unique(cam + n * ids)) == b
    uvw = (np.einsum("ijk,ik->ij", poses[cam, :, :3], xyz[ids]) + poses[cam, :, 3]) @ K.T
    assert uvw[:, 2].min() > 0
    err = np.linalg.norm(uvw[:, :2] / uvw[:, 2:] - rows[:, 2:], axis=1)
    assert err.max() <= tol + 1.0e-7
    print(
        f"GPU {a} points, {b} observations, mean {err.mean():.4f} px, {elapsed:.3f} ms", flush=True
    )
    return xyz, rows


def synthetic(graph=False):
    rng = np.random.default_rng(74)
    n, p = 86, 128
    poses = np.tile(np.eye(4)[:3], (n, 1, 1))
    poses[:, 0, 3] = np.linspace(-0.6, 0.6, n)
    K = np.array([[550.0, 0.0, 320.0], [0.0, 570.0, 240.0], [0.0, 0.0, 1.0]])
    xyz = rng.uniform([-0.7, -0.6, 2.0], [0.7, 0.6, 5.0], size=(p, 3))
    uvw = (xyz[None] + poses[:, None, :, 3]) @ K.T
    xy = (uvw[:, :, :2] / uvw[:, :, 2:]).astype("f")
    edges = [[0, i, j, j, 1.0] for i in range(1, n) for j in range(p)]
    edges += [[1, 2, j, (j + 1) % p, 0.1] for j in range(p)]
    matches = np.array(edges + [[np.nan] * 5] * 128, dtype="f")
    mask = np.isfinite(matches[:, 0])
    poses[-1] = np.nan
    xy[4, :, 0] += 50.0
    x, o = run(xy, matches, mask, poses, K, 1.0, 3, graph=graph)
    assert len(x) == p and len(o) == p * (n - 2)
    np.testing.assert_allclose(x[np.argsort(x[:, 0])], xyz[np.argsort(xyz[:, 0])], atol=2.0e-5)
    assert not len(run(xy, matches, np.zeros_like(mask), poses, K, graph=graph)[0])
    assert not len(run(xy, matches[:0], mask[:0], poses, K, graph=graph)[0])
    # Two-camera mini-case where the long-track scratch array has size zero.
    xx, oo = run(xy[[0, -2], :3], matches[:3], mask[:3], poses[[0, -2]], K, graph=graph)
    assert len(xx) == 3 and len(oo) == 6


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", action="store_true")
    opt = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        synthetic(opt.graph)
