"""Calibrated, GPU-resident, batched SIFT SfM. No host reads within the solve."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import ctypes as c
import json
import struct
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

if __package__:
    from .photo_data import ROOT, export, prepare, scene_paths
else:
    from photo_data import ROOT, export, prepare, scene_paths

# Pixel threshold, minimum track length, LM iterations, Huber scale.
ROUNDS = [
    (80.0, 3, 32, 5.0),
    (16.0, 3, 20, 2.5),
    (6.0, 3, 16, 1.5),
    (4.0, 2, 23, 0.7),
    (2.0, 2, 0, 0.0),
]
MIN_SUPPORT = 15


def load(name, entry, signature):
    library = ROOT / ("lib" + name + ".so")
    if not library.is_file():
        raise RuntimeError(f"Missing {library.name}. Build the CUDA libraries with make -C {ROOT}")
    dll = c.CDLL(str(library))
    fn = getattr(dll, entry)
    fn.argtypes = [
        {"i": c.c_int, "p": c.c_void_p, "f": c.c_float}[a] for a in signature.replace(" ", "")
    ]
    fn.restype = c.c_int

    def launch(*args):
        code = fn(*[a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args])
        if code:
            raise RuntimeError(f"{entry} returned {code}")

    return launch


detect = load("sift_cuda", "sift_device", "p iiiiii ff pp p")
match = load("photo_cuda", "resident_match", "p iii ppp f p")
verify = load("gpu_pairs", "gpu_pairs", "iii pppp pp p")
sync_pose = load("gpu_global", "global_pose", "i pppp p")
triangulate = load("gpu_tracks", "gpu_tracks_with_ids", "iii ppppp ppp fi pp")
build_pnp = load("gpu_correspondences", "build_pnp", "iii pppppp p")
resection = load("gpu_pnp", "gpu_pnp_spread", "ii ppppp f p")
strong = load("gpu_correspondences", "strong_matches", "i pppp f p")
epipolar = load("gpu_correspondences", "epipolar", "ii pppppp f p")
optimize = load("gpu_ba", "gpu_ba_counts", "iii pppp if pp")


def validate_shape(n, shape, limit):
    if not 3 <= n <= 1024 or not 64 <= limit <= 8192 or n * limit >= 2**24:
        raise ValueError("Expected 3..1024 cameras and 64..8192 features.")
    if min(shape) < 16 or max(shape) > 32767 or shape[0] * shape[1] > (2**31 - 32) // 12:
        raise ValueError("Unsupported image dimensions for the doubled SIFT pyramid")


class SfM:
    def __init__(self, n, shape, limit):
        self.n, self.shape, self.limit = n, shape, limit
        validate_shape(n, shape, limit)
        L = n * (n - 1) // 2
        self.L = L
        capacity = self.capacity = min(L * limit, 16 * n * limit)

        def new(*dims, kind=torch.float64):
            return torch.empty(dims, dtype=kind, device="cuda")

        self.gray = new(n, shape[1], shape[0], kind=torch.uint8)
        self.K = new(3, 3)
        self.xy = new(n, limit, 2, kind=torch.float32)
        self.d = new(n, limit, 128, kind=torch.uint8)
        self.m = new(capacity, 5, kind=torch.float32)
        self.cuts = new(L + 1, kind=torch.int32)
        self.full = torch.empty_like(self.m)
        self.allcuts = torch.empty_like(self.cuts)
        self.written = new(1, kind=torch.int32)
        self.edges = new(L, 14)
        self.inliers = new(capacity, kind=torch.uint8)
        self.poses = new(n, 3, 4)
        self.xyz = new(n * limit, 3)
        self.obs = new(n * limit, 4)
        self.sizes = new(len(ROUNDS), 2, kind=torch.int32)
        self.point_ids = new(n, limit, kind=torch.int32)
        self.feature_ids = new(n * limit, kind=torch.int32)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(5 + len(ROUNDS))]
        self.stamps = []

    def compute(self, timing=True):
        stream = torch.cuda.current_stream().cuda_stream
        self.stamps = []

        def tag(name):
            if timing:
                self.events[len(self.stamps)].record()
                self.stamps.append(name)

        n, p = self.n, self.limit
        w, h = self.shape
        tag("start")
        detect(self.gray, n, h, w, p, -1, 1, 0.02, 10.0, self.xy, self.d, stream)
        tag("sift")
        match(self.d, n, p, self.capacity, self.full, self.allcuts, self.written, 0.8, stream)
        strong(self.L, self.full, self.allcuts, self.m, self.cuts, 0.72, stream)
        tag("matcher")
        self.inliers.zero_()
        self.edges.zero_()
        verify(n, p, self.L, self.xy, self.m, self.cuts, self.K, self.edges, self.inliers, stream)
        tag("two_view")
        sync_pose(n, self.edges, self.cuts, self.inliers, self.poses, stream)
        tag("cameras")
        for k, (tol, views, iters, huber) in enumerate(ROUNDS):
            counts = self.sizes[k]
            links = self.full if k >= 3 else self.m
            if k > 1 and k < 4:
                build_pnp(
                    n,
                    p,
                    self.capacity,
                    self.m,
                    self.cuts[-1:],
                    self.obs,
                    self.feature_ids,
                    self.sizes[k - 1],
                    self.point_ids,
                    stream,
                )
                resection(n, p, self.xy, self.point_ids, self.xyz, self.K, self.poses, tol, stream)
            if k >= 3:
                epipolar(
                    p,
                    self.capacity,
                    self.xy,
                    self.poses,
                    self.K,
                    self.full,
                    self.allcuts[-1:],
                    self.inliers,
                    tol,
                    stream,
                )
            triangulate(
                n,
                p,
                self.capacity,
                self.xy,
                links,
                self.inliers,
                self.poses,
                self.K,
                self.xyz,
                self.obs,
                counts,
                tol,
                views,
                self.feature_ids,
                stream,
            )
            if iters:
                optimize(
                    n,
                    n * p,
                    n * p,
                    self.poses,
                    self.xyz,
                    self.obs,
                    self.K,
                    iters,
                    huber,
                    counts,
                    stream,
                )
            tag("tri_ba_" + str(k))

    def capture(self):
        """Call after one warmup, on a side stream. Keep this instance and the
        shared SIFT/matcher workspace alive and unchanged until the last replay.
        """
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            self.compute(timing=False)
        return graph

    def result(self):
        # Only after all reconstruction kernels finish, transfer the compact final model.
        sizes = self.sizes.cpu().numpy()
        num = int(self.written.item())
        if not 0 <= num <= self.capacity:
            raise RuntimeError("Device match buffer overflow, model discarded")
        points, measurements = map(int, sizes[-1])
        if not (0 < points <= measurements // 2 and measurements <= self.n * self.limit):
            raise RuntimeError("Empty or invalid triangulation")
        poses = self.poses.cpu().numpy()
        X = self.xyz[:points].cpu().numpy()
        o = self.obs[:measurements].cpu().numpy()
        if not np.isfinite(X).all() or not np.isfinite(o).all():
            raise RuntimeError("Non-finite tracks")
        X, o, counts = filter_support(X, o, self.n)
        poses[counts == 0] = np.nan
        valid = poses[counts > 0]
        if len(valid) < 3:
            raise RuntimeError("Too few cameras with sufficient 3D support")
        R = valid[:, :, :3]
        if (
            not np.isfinite(valid).all()
            or np.any(np.linalg.det(R) <= 0)
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5)
        ):
            raise RuntimeError("Invalid camera extrinsics")
        ms = {
            self.stamps[i]: round(self.events[i - 1].elapsed_time(self.events[i]), 3)
            for i in range(1, len(self.stamps))
        }
        stats = {
            "matches": num,
            "registered": int((counts > 0).sum()),
            "points": len(X),
            "observations": len(o),
            "min_support": int(counts[counts > 0].min()),
            "rounds": sizes.tolist(),
            "kernels_ms": ms,
        }
        return poses, X, o, stats


def filter_support(X, obs, n):
    """Audit the final model on export. A dropped view can orphan tracks,
    so remove tracks with fewer than two views until support is stable.
    """
    while True:
        cams = obs[:, 0].astype(np.int32)
        counts = np.bincount(cams, minlength=n)
        weak = (counts > 0) & (counts < MIN_SUPPORT)
        if not weak.any():
            return X, obs, counts
        obs = obs[~weak[cams]]
        point = obs[:, 1].astype(np.int32)
        good = np.bincount(point, minlength=len(X)) >= 2
        keep = good[point]
        obs = obs[keep]
        obs[:, 1] = (np.cumsum(good) - 1)[point[keep]]
        X = X[good]


def output_path(name, out):
    """Reject outputs nested in the input before any files are created."""
    source = Path(name).expanduser().resolve()
    directory = Path(out).expanduser().absolute()
    dest = directory / source.name
    if dest.is_symlink() or dest.resolve().is_relative_to(source):
        raise ValueError("Choose an output directory separate from the input")
    return dest


def run(name, args):
    """Reconstruct one directory using the same options as the command line."""
    begin = perf_counter()
    dest = output_path(name, args.out)
    shape = (args.width, args.height)
    files = scene_paths(name)[2]
    if args.holdout < 0 or args.holdout == 1:
        raise ValueError("holdout must be 0 or at least 2")
    n = len(files)
    if args.holdout:
        n -= (n + args.holdout - 1) // args.holdout
    if n < 3:
        raise ValueError("At least three input images must remain after holdout")
    if args.native:
        from PIL import Image

        with Image.open(files[int(args.holdout > 0)]) as first:
            shape = first.size
    validate_shape(n, shape, args.limit)
    paths, gray, bgr, K, size = prepare(
        name, shape, holdout=args.holdout, intrinsics=args.intrinsics, camera_file=args.camera_file
    )
    loaded = perf_counter()
    work = SfM(len(paths), shape, args.limit)
    work.gray.copy_(torch.from_numpy(gray))
    work.K.copy_(torch.from_numpy(K))
    work.compute()
    poses, X, o, r = work.result()
    solved = perf_counter()
    start = np.r_[0, np.flatnonzero(np.diff(o[:, 1])) + 1]
    rows = o[start]
    if not np.array_equal(rows[:, 1], np.arange(len(X))):
        raise RuntimeError("Unsorted tracks")
    rgb = bgr[
        rows[:, 0].astype(int),
        np.clip(rows[:, 3].astype(int), 0, gray.shape[1] - 1),
        np.clip(rows[:, 2].astype(int), 0, gray.shape[2] - 1),
        ::-1,
    ].copy()
    export(dest, paths, gray, K, size, poses, X, rgb, o)
    end = perf_counter()
    r.update(
        size=size,
        working_size=shape,
        total=len(paths),
        seconds=end - begin,
        io_s=loaded - begin,
        solve_s=solved - loaded,
        export_s=end - solved,
    )
    if args.score:
        if __package__:
            from .photo_score import score
        else:
            from photo_score import score

        r["score"] = score(dest / "sparse/0", name, paths)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="+", help="Image folders or COLMAP projects")
    parser.add_argument("--out", type=Path, default=Path("runs/resident"))
    parser.add_argument("--holdout", type=int, default=0)
    parser.add_argument(
        "--native",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep input resolution. Use --no-native to enable width and height.",
    )
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--limit", type=int, default=6144)
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument(
        "--camera-file", type=Path, help="Path to a COLMAP cameras.bin or cameras.txt"
    )
    camera.add_argument(
        "--intrinsics",
        nargs=4,
        type=float,
        metavar=("FX", "FY", "CX", "CY"),
        help="Shared pinhole intrinsics in pixels at the source resolution",
    )
    parser.add_argument(
        "--score", action="store_true", help="Read reference poses only after export"
    )
    args = parser.parse_args()
    if args.holdout < 0 or args.holdout == 1:
        parser.error("--holdout must be 0 or >=2")
    args.out = args.out.expanduser()
    targets = [output_path(name, args.out).name for name in args.scenes]
    report = args.out / "result.json"
    if report.exists() or report.is_symlink():
        parser.error(f"{report} already exists. Choose a new output directory.")
    if len(set(targets)) != len(targets) or not all(targets):
        parser.error("Each scene must have a unique output directory name")
    settings = {
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "rounds": ROUNDS,
        "min_support": MIN_SUPPORT,
        "sift_scale_exponent": 6,
        "ratio": 0.8,
        "seed_ratio": 0.72,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in args.scenes:
            try:
                r = run(name, args)
                print(
                    name,
                    r["registered"],
                    r["total"],
                    round(r["seconds"], 3),
                    *([round(r["score"]["ate_pct"], 3)] if "score" in r else []),
                    r["kernels_ms"],
                    flush=True,
                )
            except (OSError, RuntimeError, ValueError, struct.error) as exc:
                import traceback

                traceback.print_exc()
                r = {"error": str(exc)}
            results[name] = r
            report.write_text(
                json.dumps(
                    {"options": vars(args), "settings": settings, "results": results},
                    default=str,
                    indent=2,
                )
                + "\n"
            )
    return int(any("error" in r for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
