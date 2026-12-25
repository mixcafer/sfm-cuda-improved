"""Score one exported map against held-out images and reference camera poses."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from fast_sfm.photo_data import camera_rows, scene_paths
from fast_sfm.photo_score import reference_poses

VENDOR = Path(__file__).resolve().parent / "third_party/InstantGS"


def camera_to_world(poses, names):
    matrices = np.tile(np.eye(4), (len(names), 1, 1))
    matrices[:, :3] = np.stack([poses[name] for name in names])
    return np.linalg.inv(matrices)


def fit_similarity(reference, estimate):
    """Use orientations to determine the rotation even on near-linear camera paths."""
    if len(reference) < 3 or reference.shape != estimate.shape:
        raise ValueError("Need at least three paired training poses")
    relative = estimate[:, :3, :3] @ reference[:, :3, :3].transpose(0, 2, 1)
    rotation = Rotation.from_matrix(relative).mean().as_matrix()
    x, y = reference[:, :3, 3], estimate[:, :3, 3]
    xc, yc = x - x.mean(0), y - y.mean(0)
    if min(np.linalg.norm(xc), np.linalg.norm(yc)) < 1e-10:
        raise ValueError("Training cameras have no baseline")
    scale = float(((xc @ rotation.T) * yc).sum() / (xc * xc).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot align training cameras with positive scale")
    translation = y.mean(0) - scale * rotation @ x.mean(0)
    residual = scale * xc @ rotation.T - yc
    angles = Rotation.from_matrix(relative @ rotation.T).magnitude()
    stats = {
        "center_rmse_pct": float(100 * np.linalg.norm(residual) / np.linalg.norm(yc)),
        "median_rotation_deg": float(np.median(np.degrees(angles))),
    }
    radius = float(np.linalg.norm(yc) / np.sqrt(len(yc)))

    def project(cameras):
        result = cameras.copy()
        result[:, :3, :3] = rotation @ cameras[:, :3, :3]
        result[:, :3, 3] = scale * cameras[:, :3, 3] @ rotation.T + translation
        return result

    return project, stats, radius


def split_names(files, holdout, split):
    if split is None:
        if holdout < 2:
            raise ValueError("Reconstruct with --holdout N or specify --split for explicit targets")
        return [n for i, n in enumerate(files) if i % holdout], files[::holdout]
    if holdout:
        raise ValueError("Explicit splits require a training-only reconstruction with --holdout 0")
    manifest = json.loads(split.read_text())
    train, test = manifest["train"], manifest["test"]
    if not isinstance(train, list) or not isinstance(test, list):
        raise ValueError("Expected two filename lists")
    if not train or not test or len(set(train + test)) != len(train) + len(test):
        raise ValueError("Expected unique, disjoint training and test filenames")
    if not set(train + test).issubset(files):
        raise ValueError("Some files in the split are missing")
    return sorted(train), test


def evaluate(args):
    result = json.loads((args.output / "result.json").read_text())
    sparse = args.output / result["project"] / "sparse/0"
    root, folder, paths = scene_paths(args.reference)
    train, targets = split_names([p.name for p in paths], result["holdout"], args.split)
    recovered = reference_poses(root, reference=sparse / "images.bin")
    trial = result["trials"][-1]
    if (
        len(train) != trial["sfm"]["total"]
        or sorted(recovered) != train
        or len(recovered) != trial["sfm"]["registered"]
    ):
        raise ValueError("This protocol requires the exact training set and full registration")
    ref = reference_poses(args.reference)
    project, pose_stats, radius = fit_similarity(
        camera_to_world(ref, train), camera_to_world(recovered, train)
    )
    views = np.linalg.inv(project(camera_to_world(ref, targets)))
    ((width, height, model, intrinsics),) = camera_rows(sparse / "cameras.bin")
    if model != "PINHOLE":
        raise ValueError("Expected a shared PINHOLE camera")
    fx, fy, cx, cy = intrinsics

    import cv2
    import torch
    from gsplat import rasterization

    sys.path.insert(0, str(VENDOR))
    from scene import GaussianModel
    from utils.loss_utils import ssim

    destination = args.out or args.output / "heldout"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Choose a fresh evaluation directory, found {destination}")
    destination.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    perceptual = None
    if not args.skip_lpips:
        from lpipsPyTorch import LPIPS

        perceptual = LPIPS().eval().cuda()
    rows = []
    with torch.inference_mode():
        splats = GaussianModel()
        splats.load_ply(args.output / "scene.ply")
        gaussians = (
            splats.get_xyz,
            splats.get_rotation,
            splats.get_scaling,
            splats.get_opacity.flatten(),
            splats.get_features,
        )
        if len(splats.get_xyz) != trial["gaussians"]:
            raise ValueError("PLY count does not match the final trial")
        cameras = torch.as_tensor(views, device="cuda", dtype=torch.float32).contiguous()
        k = torch.tensor(
            [[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], device="cuda", dtype=torch.float32
        )
        for i, name in enumerate(targets):
            rendered, _, _ = rasterization(
                *gaussians,
                cameras[i : i + 1],
                k,
                width,
                height,
                sh_degree=3,
                near_plane=1e-5 * radius,
                far_plane=1e8 * radius,
                packed=True,
                rasterize_mode="classic",
                backgrounds=None,
            )
            pred = rendered.clamp(0, 1).permute(0, 3, 1, 2).contiguous()
            image = cv2.imread(str(folder / name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"Invalid size or unreadable target {name}")
            gt = (
                torch.from_numpy(image[:, :, ::-1].copy())
                .cuda()
                .permute(2, 0, 1)[None]
                .contiguous()
                / 255.0
            )
            row = dict(
                name=name,
                PSNR=float(-10 * torch.log10((gt - pred).square().mean())),
                SSIM=float(ssim(pred, gt)),
            )
            if perceptual is not None:
                row["LPIPS"] = float(perceptual(2 * pred - 1, 2 * gt - 1))
            rows.append(row)
            rgb = (pred[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
            if not cv2.imwrite(str(destination / f"{i:03d}.png"), rgb[:, :, ::-1]):
                raise OSError(f"Could not write rendering for {name}")
    metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}
    scores = dict(
        registered=len(train),
        held_out=len(rows),
        width=width,
        height=height,
        training_poses=pose_stats,
        mean=metrics,
        views=rows,
    )
    (destination / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(args.output.name, len(rows), metrics, pose_stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="reconstruct.py output folder")
    parser.add_argument(
        "reference", type=Path, help="Scene with complete RGB and reference COLMAP poses"
    )
    parser.add_argument("--split", type=Path, help="JSON with train and test filename lists")
    parser.add_argument("--out", type=Path, help="New output folder, defaults to OUTPUT/heldout")
    parser.add_argument("--skip-lpips", action="store_true", help="Skip VGG weights and LPIPS")
    evaluate(parser.parse_args())
