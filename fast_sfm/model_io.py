"""Write a compact, fully tracked PINHOLE COLMAP binary model.

Compile once from the repository root:
g++ -O3 -std=c++17 -shared -fPIC fast_sfm/model_io.cpp -o fast_sfm/libmodel_io.so
"""

import ctypes as ct
import struct
import sys
from pathlib import Path

import numpy as np

_PACK = ct.CDLL(str(Path(__file__).with_name("libmodel_io.so"))).pack_tracks
_PACK.argtypes = [ct.c_uint32] * 3 + [ct.c_void_p] * 8
_PACK.restype = ct.c_char_p


def _quaternions(rot):
    """Unit quaternion wxyz from the most stable row of 4*q*q.T, including near pi."""
    a, b, c = rot.transpose(1, 2, 0)
    m = np.array(
        [
            [1 + a[0] + b[1] + c[2], c[1] - b[2], a[2] - c[0], b[0] - a[1]],
            [c[1] - b[2], 1 + a[0] - b[1] - c[2], a[1] + b[0], a[2] + c[0]],
            [a[2] - c[0], a[1] + b[0], 1 - a[0] + b[1] - c[2], b[2] + c[1]],
            [b[0] - a[1], a[2] + c[0], b[2] + c[1], 1 - a[0] - b[1] + c[2]],
        ]
    ).transpose(2, 0, 1)
    row = np.argmax(m.diagonal(axis1=1, axis2=2), axis=1)
    q = m[np.arange(len(rot)), row]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def write_model(out_dir, names, width, height, K, w2c, xyz, rgb, obs):
    """Write cameras.bin, images.bin, points3D.bin to out_dir.

    All indices are zero-based on input. obs rows contain (image,point,u,v),
    in COLMAP pixel coordinates with the upper-left pixel centered at (0.5,0.5).
    w2c is N x 3 x 4, xyz and RGB colors are M x 3. Tracks need at least two
    distinct images. The points2D arrays contain only triangulated observations.
    """
    out = Path(out_dir)
    names = [str(name).encode("utf-8") for name in names]
    n, m, measurement_count = len(names), len(xyz), len(obs)
    if not 0 < min(n, m, measurement_count) or max(n, m, measurement_count) >= 2**32 - 1:
        raise ValueError("Expected nonempty model within 32-bit index range")
    if len(set(names)) != n or any(not name or b"\0" in name for name in names):
        raise ValueError("Image names must be nonempty and unique, without NUL")
    if sys.byteorder != "little":
        raise RuntimeError("Native packer requires a little-endian host")
    if any((out / name).exists() for name in ("rigs.bin", "frames.bin")):
        raise ValueError("Use a new directory without conflicting rig or frame data")
    K, poses, xyz, obs = (
        np.require(a, dtype=np.float64, requirements="CA") for a in (K, w2c, xyz, obs)
    )
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    if (
        poses.shape != (n, 3, 4)
        or xyz.shape != (m, 3)
        or rgb.shape != (m, 3)
        or obs.shape != (measurement_count, 4)
        or K.shape != (3, 3)
    ):
        raise ValueError("Inconsistent model dimensions")
    if (
        width < 1
        or height < 1
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or K[0, 1]
        or K[1, 0]
        or not np.array_equal(K[2], [0, 0, 1])
    ):
        raise ValueError("Invalid PINHOLE calibration")
    R = poses[:, :, :3]
    if (
        not np.isfinite(poses).all()
        or np.any(np.linalg.det(R) <= 0)
        or np.max(np.abs(R.transpose(0, 2, 1) @ R - np.eye(3))) > 1e-4
    ):
        raise ValueError("Expected finite world-to-camera rigid transforms")
    q = _quaternions(R)
    # Reproject using exactly the rotation that a reader gets from the quaternion.
    w, x, y, z = q.T
    poses = poses.copy()
    poses[:, :, :3] = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)
    start = np.empty(n + 1, dtype=np.uint32)
    images = np.empty(measurement_count * 24, dtype=np.uint8)
    points = np.empty(m * 51 + measurement_count * 8, dtype=np.uint8)
    err = _PACK(
        n,
        m,
        measurement_count,
        *(a.ctypes.data for a in (K, poses, xyz, rgb, obs, start, images, points)),
    )
    if err:
        raise ValueError(err.decode())
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<QIiQQ4d", 1, 1, 1, width, height, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    with (out / "images.bin").open("wb", buffering=65536) as f:
        f.write(struct.pack("<Q", n))
        entries = memoryview(images)
        for i, name in enumerate(names):
            a, b = int(start[i]), int(start[i + 1])
            f.write(struct.pack("<I7dI", i + 1, *q[i], *poses[i, :, 3], 1))
            f.write(name + struct.pack("<xQ", b - a))
            f.write(entries[24 * a : 24 * b])
    with (out / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", m))
        f.write(memoryview(points))


def write_ply(path, xyz, rgb):
    """Export sparse XYZ/RGB with zero normals for point viewers."""
    count = len(xyz)
    if np.shape(xyz) != (count, 3) or np.shape(rgb) != (count, 3):
        raise ValueError("Expected matching Nx3 point and color arrays")
    rows = np.empty(count, dtype=[("point", "<f4", 3), ("normal", "<f4", 3), ("rgb", "u1", 3)])
    rows["point"] = xyz
    rows["normal"] = 0
    rows["rgb"] = rgb
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header.extend(f"property float {n}" for n in ("x", "y", "z", "nx", "ny", "nz"))
    header.extend(f"property uchar {n}" for n in ("red", "green", "blue"))
    with Path(path).open("wb") as f:
        f.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        f.write(memoryview(rows))
