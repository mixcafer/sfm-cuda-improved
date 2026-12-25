"""Reconstruct a global 3D Gaussian scene from calibrated, unposed photographs."""

import argparse
import gc
import json
import os
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "fast_sfm"), str(ROOT / "third_party/InstantGS")]
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Photo directory or scene containing images/")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--intrinsics",
        type=float,
        nargs=4,
        metavar=("FX", "FY", "CX", "CY"),
        help="Shared pinhole camera in pixels, at input image resolution",
    )
    group.add_argument("--camera-file", type=Path, help="COLMAP cameras.bin or cameras.txt")
    parser.add_argument(
        "--holdout", type=int, default=0, help="Exclude sorted indices 0, N, 2N, ..."
    )
    parser.add_argument("--limit", type=int, default=6144, help="SIFT feature limit per image")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed complete reconstructions")
    parser.add_argument("--repeats", type=int, default=1, help="Timed runs, save the last map")
    parser.add_argument("--compact", action="store_true", help="Write InstantGS quantized SH PLY")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    args.source = args.source.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if not args.source.is_dir() or not args.source.name:
        parser.error("Pass a scene directory with a nonempty name")
    if args.out.is_relative_to(args.source) or (
        args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir()))
    ):
        parser.error("Pick a separate new or empty output directory")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("Use --warmup >= 0 and --repeats >= 1")
    if args.holdout < 0 or args.holdout == 1:
        parser.error("--holdout must be zero or at least 2")
    if not 64 <= args.limit <= 8192:
        parser.error("--limit must be in [64, 8192]")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit into a uint32")
    return args


def backend_options(project):
    from arguments import add_scene_arguments, add_training_arguments, check_arguments

    p = argparse.ArgumentParser()
    add_scene_arguments(p, training=True)
    add_training_arguments(p)
    args = p.parse_args(
        [
            "-s",
            str(project),
            "-i",
            "images",
            "-r",
            "1",
            "--metrics_only",
            "--skip_lpips",
            "--compact_box_mult",
            "0.25",
            "--lambda_dssim",
            "0.65",
            "--iterations",
            "1000",
        ]
    )
    args.quiet = True
    check_arguments([args])
    return args


def write_standard_ply(model, path):
    """Store channel-major SH, log scales, opacity logits, and WXYZ quaternions."""
    import numpy as np
    import torch
    from utils.ply_utils import write_ply

    p = model.gaussian_parameters
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    n = len(p.xyz)
    if n == 0:
        raise ValueError("No Gaussians to save")
    sh = model.get_features
    # Bound peak memory during conversion of large scenes.
    data = np.empty((n, len(names)), dtype="<f4")
    for start in range(0, n, 131072):
        s = slice(start, start + 131072)
        fields = (
            p.xyz[s],
            torch.zeros_like(p.xyz[s]),
            sh[s, 0],
            sh[s, 1:].transpose(1, 2).flatten(1),
            p.opacity[s].reshape(-1, 1),
            p.scaling[s],
            torch.nn.functional.normalize(p.rotation[s], dim=1),
        )
        data[s] = torch.cat(fields, dim=1).detach().float().cpu().numpy()
        if not np.isfinite(data[s]).all():
            raise ValueError("Non-finite Gaussian parameters")
    vertices = data.view(np.dtype([(key, "<f4") for key in names])).reshape(n)
    write_ply(path, [("vertex", vertices)])


def train(project, options, pool):
    import instantgs
    from arguments.schedule import training_schedule
    from scene import GaussianModel, Scene
    from utils.image_prefetch import ImagePrefetch

    prefetch = ImagePrefetch(pool, options.resolution)
    cameras = prefetch.start(str(project), options.images)
    model = GaussianModel()
    schedule = training_schedule(options)
    scene = Scene(options, model, schedule=schedule, prefetch=prefetch, cam_extrinsics=cameras)
    state = instantgs.prepare_training_state(scene, options, schedule)
    prepared = tick()
    try:
        # Same iteration bounds and finalization as the pinned InstantGS train.py.
        for step in range(1, options.iterations):
            state.train_step(step)
            if step in schedule.density_iterations:
                state.densify_and_prune(step)
        state.finalize_training()
        done = tick()
    finally:
        state.release_buffers()
        model.release_training_storage()
    return model, prepared, done


def tick():
    import torch

    torch.cuda.synchronize()
    return perf_counter()


def run(args):
    # Fork CPU decoder workers before initializing CUDA in the parent.
    from utils.image_prefetch import decode_pool

    with decode_pool() as pool:
        import instantgs
        import numpy as np
        import torch
        from resident import run as sfm

        cfg = SimpleNamespace(
            out=args.out / "sfm",
            native=True,
            width=768,
            height=512,
            camera_file=args.camera_file,
            intrinsics=args.intrinsics,
            holdout=args.holdout,
            limit=args.limit,
            score=False,
        )
        project = cfg.out / args.source.name
        options = backend_options(project)
        torch.cuda.init()
        stream = torch.cuda.Stream()
        args.out.mkdir(parents=True, exist_ok=True)
        result = dict(
            device=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            torch=str(torch.__version__),
            seed=args.seed,
            limit=args.limit,
            holdout=args.holdout,
            iterations=options.iterations,
            project=str(project.relative_to(args.out)),
            warmups=[],
            trials=[],
        )
        for i in range(-args.warmup, args.repeats):
            gc.collect()
            instantgs.device.reset_rasterizer_state()
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            start = tick()
            with torch.cuda.stream(stream):
                stats = sfm(str(args.source), cfg)
            registered = tick()
            if stats["registered"] < stats["total"]:
                print(
                    f"Warning: using {stats['registered']} of {stats['total']} cameras",
                    file=sys.stderr,
                )
            model, prepared, done = train(project, options, pool)
            trial = dict(
                total_s=done - start,
                sfm_s=registered - start,
                prepare_s=prepared - registered,
                optimize_s=done - prepared,
                gaussians=len(model.get_xyz),
                sfm=stats,
            )
            key = "warmups" if i < 0 else "trials"
            result[key].append(trial)
            print(
                f"{key} {len(result[key])} | {stats['registered']}/{stats['total']} cameras | "
                f"{trial['gaussians']:,} Gaussians | {trial['total_s']:.4f} s",
                flush=True,
            )
            if i + 1 < args.repeats:
                del model
        result["median_s"] = median(t["total_s"] for t in result["trials"])
        result["ply"] = "instantgs-compact" if args.compact else "float32"
        path = args.out / "scene.ply"
        save_start = tick()
        with torch.no_grad():
            if args.compact:
                model.save_ply(str(path))
            else:
                write_standard_ply(model, path)
        result["save_s"] = tick() - save_start
        (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Median to GPU map {result['median_s']:.4f} s | PLY export {result['save_s']:.4f} s")
        print(path, flush=True)


if __name__ == "__main__":
    run(parse_args())
