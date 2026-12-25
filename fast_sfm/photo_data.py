"""Calibrated photo input. Only the image pixels and shared intrinsics enter SfM."""

import json
import struct
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parent
SUFFIXES = {".jpg", ".jpeg", ".png"}


def scene_paths(name):
    """Resolve a COLMAP project or a directory of images."""
    path = Path(name).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Unknown scene or directory {name}")
    # Preserve the lexical parent of a symlink named "images" for calibration.
    path = path.absolute()
    options = [path / "images", *sorted(path.glob("images_*")), path]
    for folder in options:
        if not folder.is_dir():
            continue
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in SUFFIXES and f.is_file())
        if files:
            root = path
            if folder == path and (path.name == "images" or path.name.startswith("images_")):
                root = path.parent
            return root, folder, files
    raise ValueError(f"No JPG, JPEG or PNG images in {path}")


def model_dirs(root, folder):
    """Search calibration in the image folder or conventional COLMAP locations."""
    return list(
        dict.fromkeys(
            (
                root / "sparse/0",
                root / "sparse",
                root,
                folder,
                folder.parent / "sparse/0",
                folder.parent / "sparse",
            )
        )
    )


def camera_rows(path):
    """Read COLMAP shared pinhole calibration without accessing image poses."""
    with path.open("rb") as fp:
        if path.suffix.lower() == ".bin":
            try:
                (n,) = struct.unpack("<Q", fp.read(8))
                for _ in range(n):
                    _, typ, w, h = struct.unpack("<IiQQ", fp.read(24))
                    if typ not in (0, 1):
                        raise ValueError(
                            f"{path}: camera model ID {typ} requires undistortion first"
                        )
                    model = "PINHOLE" if typ == 1 else "SIMPLE_PINHOLE"
                    params = (
                        struct.unpack("<4d", fp.read(32))
                        if typ == 1
                        else struct.unpack("<3d", fp.read(24))
                    )
                    yield w, h, model, params
            except struct.error as e:
                raise ValueError(f"Truncated COLMAP camera file {path}") from e
        elif path.suffix.lower() == ".txt":
            for line in fp:
                fields = line.decode("utf-8").partition("#")[0].split()
                if fields:
                    _, model, w, h, *params = fields
                    yield int(w), int(h), model, tuple(map(float, params))
        else:
            raise ValueError(f"Expected COLMAP cameras.bin or cameras.txt, got {path}")


def calibration(root, folder, size, intrinsics, camera_file):
    if intrinsics is not None:
        if camera_file is not None:
            raise ValueError("Specify either pixel intrinsics or a camera file, not both")
        if np.shape(intrinsics) != (4,):
            raise ValueError("Expected four pixel intrinsics (fx,fy,cx,cy)")
        return (*size, tuple(map(float, intrinsics)))
    if camera_file is None:
        candidates = (
            d / f for d in model_dirs(root, folder) for f in ("cameras.bin", "cameras.txt")
        )
        file = next((p for p in candidates if p.is_file()), None)
        if file is None:
            raise FileNotFoundError(
                f"No cameras.bin or cameras.txt for {folder}. Supply pixel intrinsics (fx,fy,cx,cy) or camera_file."
            )
    else:
        file = Path(camera_file).expanduser()
    cameras = []
    for w, h, model, p in camera_rows(file):
        if model == "SIMPLE_PINHOLE" and len(p) == 3:
            p = (p[0], *p)
        elif model != "PINHOLE" or len(p) != 4:
            raise ValueError(
                f"{file}: expected undistorted PINHOLE or SIMPLE_PINHOLE, got {model} with {len(p)} parameters"
            )
        cameras.append((w, h, p))
    if len(cameras) == 1:
        return cameras[0]
    if len(cameras) > 1 and len({(w, h) for w, h, _ in cameras}) == 1:
        values = np.asarray([p for w, h, p in cameras])
        if np.max(np.ptp(values, axis=0)) < 1 and np.min(values[:, :2]) > 0:
            warnings.warn(
                f"{file}: averaging {len(cameras)} equal-size pinhole calibrations with parameter ranges below one pixel",
                stacklevel=3,
            )
            return (*cameras[0][:2], values.mean(axis=0))
    raise ValueError(
        f"{file}: expected a single shared pinhole calibration, found {len(cameras)} cameras"
    )


def prepare(name, shape=(768, 512), jobs=18, *, holdout=8, intrinsics=None, camera_file=None):
    """Resize calibrated images. Explicit intrinsics are pixels in the source files.

    holdout=0 uses all images. Otherwise exclude every Nth image starting at
    index zero in lexicographic order. Only selected RGB files are opened.
    """
    if not isinstance(holdout, (int, np.integer)) or holdout < 0 or holdout == 1:
        raise ValueError("holdout must be 0 or an integer >= 2")
    if len(shape) != 2 or min(shape) <= 0 or jobs < 1:
        raise ValueError("Positive resize dimensions and worker count required")
    root, folder, files = scene_paths(name)
    train = [f for i, f in enumerate(files) if not holdout or i % holdout]
    if not train:
        raise ValueError("No training images left after applying holdout")
    with Image.open(train[0]) as sample:
        ow, oh = sample.size
    w, h, (fx, fy, cx, cy) = calibration(root, folder, (ow, oh), intrinsics, camera_file)
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy, w, h) <= 0:
        raise ValueError("Invalid camera dimensions or focal lengths")
    if abs(ow * h - oh * w) > max(w, h) + min(w, h):
        raise ValueError(
            f"Calibration aspect ratio {w}x{h} does not match images {ow}x{oh}. Supply intrinsics for these files."
        )
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    W, H = shape
    bgr = np.empty((len(train), H, W, 3), np.uint8)
    gray = np.empty(bgr.shape[:3], np.uint8)

    def get(i):
        path = train[i]
        reduced = ow >= 1.7 * W
        if reduced:
            # Two neighboring original widths can decode to the same half-size.
            with Image.open(path) as image:
                if image.size != (ow, oh):
                    raise ValueError(f"{path}: size {image.size}, expected {(ow, oh)}")
        mode = cv2.IMREAD_REDUCED_COLOR_2 if reduced else cv2.IMREAD_COLOR
        frame = cv2.imread(str(path), mode | cv2.IMREAD_IGNORE_ORIENTATION)
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        if not reduced and frame.shape[:2] != (oh, ow):
            raise ValueError(f"{path}: size {frame.shape[:2][::-1]}, expected {(ow, oh)}")
        cv2.resize(frame, shape, dst=bgr[i], interpolation=cv2.INTER_LINEAR)
        cv2.cvtColor(bgr[i], cv2.COLOR_BGR2GRAY, dst=gray[i])

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(get, range(len(train))))
    return train, gray, bgr, np.diag([W / w, H / h, 1.0]) @ K, (ow, oh)


def export(dest, paths, gray, K, size, poses, X, colors, obs):
    if __package__:
        from .model_io import write_model, write_ply
    else:
        from model_io import write_model, write_ply

    dest = Path(dest)
    sh = gray.shape
    w, h = size
    scale = np.array([w / sh[2], h / sh[1]])
    src = dest / "images"
    d = dest / "sparse/0"
    good = np.isfinite(poses).all(axis=(1, 2))
    rows = np.where(good)[0]
    ids = np.cumsum(good) - 1
    obs = obs.copy()
    if not good[obs[:, 0].astype(int)].all():
        raise ValueError("A track references an unregistered camera")
    obs[:, 0] = ids[obs[:, 0].astype(int)]
    obs[:, 2:] *= scale
    target = {paths[j].name: paths[j].absolute() for j in rows}
    if len(target) != len(rows):
        raise ValueError("Duplicate source image names")
    # Repeat trials may replace only our own previous model. Never unlink
    # unrelated photos, follow output symlinks, or overwrite a source model.
    marker = dest / ".fast_sfm.json"
    files = [d / f for f in ("cameras.bin", "images.bin", "points3D.bin", "points3D.ply")]
    if any(p.is_symlink() for p in (dest, src, d.parent, d, marker, *files)):
        raise ValueError("Output paths must not be symbolic links")
    if dest.resolve().is_relative_to(paths[0].parent.resolve()):
        raise ValueError("Choose an output directory separate from the image folder")

    def stamp():
        return {
            "source": str(paths[0].parent.resolve()),
            "files": {f.name: [f.stat().st_ino, f.stat().st_mtime_ns] for f in files if f.exists()},
        }

    if marker.exists() or any(f.exists() for f in files):
        if not marker.is_file() or json.loads(marker.read_text()) != stamp():
            raise FileExistsError(
                f"Unrecognized or modified model in {dest}. Choose a new directory."
            )
        if any(f.stat().st_nlink != 1 for f in [marker, *files]):
            raise FileExistsError("Refusing to overwrite hard-linked model files")
    src.mkdir(parents=True, exist_ok=True)
    for q in src.iterdir():
        if q.name not in target or not q.is_symlink() or not q.samefile(target[q.name]):
            raise FileExistsError(f"Unexpected image {q}. Choose a new output directory.")
    for fname, p in target.items():
        q = src / fname
        if not q.exists():
            q.symlink_to(p)
    write_model(
        d,
        [paths[j].name for j in rows],
        w,
        h,
        np.diag([*scale, 1]) @ K,
        poses[good],
        X,
        colors,
        obs,
    )
    write_ply(d / "points3D.ply", X, colors)
    marker.write_text(json.dumps(stamp()) + "\n")
