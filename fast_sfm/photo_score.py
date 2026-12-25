"""Offline-only evaluation against reference camera poses after a single Sim(3)."""

import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .photo_data import model_dirs, scene_paths
else:
    from photo_data import model_dirs, scene_paths


def compare(estimated, ref):
    P = np.asarray(estimated, dtype=float)
    Q = np.asarray(ref, dtype=float)
    if P.shape != Q.shape or len(P) < 3 or P.shape[1:] != (3, 4):
        raise ValueError("Need at least three paired world-to-camera 3x4 poses")
    R = P[:, :, :3].transpose(0, 2, 1)
    t = -(R @ P[:, :, 3:])[:, :, 0]
    truth = Q[:, :, :3].transpose(0, 2, 1)
    c = -(truth @ Q[:, :, 3:])[:, :, 0]
    x = t - t.mean(0)
    y = c - c.mean(0)
    u, d, v = np.linalg.svd(y.T @ x)
    if d[1] <= np.finfo(float).eps * d[0]:
        raise ValueError("Degenerate camera trajectory, no unique similarity alignment")
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ v))])
    rot = (u * signs) @ v
    s = (signs @ d) / np.sum(x * x)
    radius = np.sqrt(np.mean((y * y).sum(1)))
    errors = np.linalg.norm(s * x @ rot.T - y, axis=-1) / radius * 100.0
    angles = Rotation.from_matrix(truth.transpose(0, 2, 1) @ (rot @ R)).magnitude() * 180 / np.pi
    return {
        "ate_pct": float(np.sqrt(np.mean(errors**2))),
        "rot_deg": float(np.median(angles)),
        "rot_p95_deg": float(np.percentile(angles, 95)),
        "center_median_pct": float(np.median(errors)),
        "center_p95_pct": float(np.percentile(errors, 95)),
        "center_max_pct": float(errors.max()),
        "rot_max_deg": float(angles.max()),
        "below5deg": int((angles < 5.0).sum()),
        "reference_extent": float(radius),
    }


def _poses(file):
    """Read COLMAP image poses without requiring an accompanying reference point cloud."""
    if file.suffix == ".bin":
        with file.open("rb") as fp:
            (count,) = struct.unpack("<Q", fp.read(8))
            for _ in range(count):
                fields = struct.unpack("<I7dI", fp.read(64))
                name = bytearray()
                while (c := fp.read(1)) != b"\x00":
                    if not c:
                        raise ValueError(f"Truncated image record in {file}")
                    name += c
                (length,) = struct.unpack("<Q", fp.read(8))
                fp.seek(length * 24, 1)
                yield name.decode("utf-8"), fields[1:8]
    elif file.suffix == ".txt":
        with file.open(encoding="utf-8") as fp:
            for line in fp:
                if line.strip() and not line.lstrip().startswith("#"):
                    fields = line.strip().split(maxsplit=9)
                    yield fields[9], tuple(map(float, fields[1:8]))
                    next(fp, None)  # COLMAP's second row gives point coordinates and IDs.
    else:
        raise ValueError("Expected a COLMAP images.bin or images.txt file")


def reference_poses(name, reference=None):
    if reference is None:
        root, folder, _ = scene_paths(name)
        dirs = model_dirs(root, folder)
    else:
        path = Path(reference).expanduser()
        dirs = model_dirs(path, path)
    if reference is not None and path.is_file():
        file = path
    else:
        file = next(
            (d / f for d in dirs for f in ("images.bin", "images.txt") if (d / f).is_file()), None
        )
    if file is None:
        raise FileNotFoundError(f"No COLMAP reference images.bin or images.txt for {name}")
    rows = list(_poses(file))
    keys = [Path(k).name for k, _ in rows]
    if not rows or len(set(keys)) != len(rows):
        raise ValueError(f"Empty or ambiguous reference image names in {file}")
    vals = np.array([x for _, x in rows])
    matrices = np.empty((len(rows), 3, 4))
    matrices[:, :, :3] = Rotation.from_quat(vals[:, [1, 2, 3, 0]]).as_matrix()
    matrices[:, :, 3] = vals[:, 4:]
    return dict(zip(keys, matrices))


def score(path, name, paths, *, reference=None):
    import pycolmap as pc

    model = pc.Reconstruction(str(path))
    source = reference_poses(name, reference)
    target = {
        Path(i.name).name: i.cam_from_world().matrix() for i in model.images.values() if i.has_pose
    }
    expected = {Path(p).name for p in paths}
    if (
        not set(target).issubset(expected)
        or len(target) != model.num_reg_images()
        or not model.is_valid()
    ):
        raise ValueError("Invalid reconstruction or registration list")
    absent = set(target) - set(source)
    if absent:
        raise ValueError(
            f"{len(absent)} registered images missing from reference, e.g. {min(absent)}"
        )
    a = compare(list(target.values()), [source[k] for k in target])
    a.update(
        registered=len(target),
        expected=len(paths),
        missing=sorted(expected - set(target)),
        points=model.num_points3D(),
        measurements=model.compute_num_observations(),
        mean_point_px=model.compute_mean_reprojection_error(),
    )
    return a
