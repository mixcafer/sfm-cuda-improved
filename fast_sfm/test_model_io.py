"""Round-trip the compact COLMAP model and check protection of source files."""

import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from photo_data import camera_rows, export, prepare
from resident import output_path


def test_export():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "photos"
        source.mkdir()
        intrinsics = (125.0, 120.0, 80.0, 60.0)
        for i in range(3):
            assert cv2.imwrite(str(source / f"{i}.png"), np.full((120, 160, 3), i, np.uint8))
        paths, gray, _, K, size = prepare(source, (80, 60), holdout=0, intrinsics=intrinsics)
        poses = np.tile(np.eye(4)[:3], (3, 1, 1))
        poses[:, 0, 3] = [-0.2, 0.0, 0.2]
        xyz = np.array([[0.0, 0.0, 2.0], [0.1, 0.2, 3.0]])
        rgb = np.array([[255, 0, 0], [0, 0, 255]], np.uint8)
        uvw = (xyz[None] + poses[:, None, :, 3]) @ K.T
        uv = uvw[:, :, :2] / uvw[:, :, 2:]
        obs = np.array([(i, j, *uv[i, j]) for j in range(2) for i in range(3)])
        dest = output_path(source, root / "model")

        def write():
            export(dest, paths, gray, K, size, poses, xyz, rgb, obs)

        write()
        write()
        d = dest / "sparse/0"
        assert next(camera_rows(d / "cameras.bin")) == (*size, "PINHOLE", intrinsics)
        with (d / "images.bin").open("rb") as stream:
            assert struct.unpack("<Q", stream.read(8)) == (3,)
            for i, path in enumerate(paths):
                record = struct.unpack("<I7dI", stream.read(64))
                assert record[0] == i + 1 and record[-1] == 1
                np.testing.assert_allclose(record[1:8], [1, 0, 0, 0, *poses[i, :, 3]])
                name = path.name.encode() + b"\0"
                assert stream.read(len(name)) == name
                assert struct.unpack("<Q", stream.read(8)) == (2,)
                for j in range(2):
                    u, v, pid = struct.unpack("<ddQ", stream.read(24))
                    assert pid == j + 1
                    np.testing.assert_allclose([u, v], uv[i, j] * 2)
            assert not stream.read()
        with (d / "points3D.bin").open("rb") as stream:
            assert struct.unpack("<Q", stream.read(8)) == (2,)
            for j in range(2):
                record = struct.unpack("<Q3d3BdQ", stream.read(51))
                assert record[0] == j + 1 and record[-1] == 3 and record[-2] < 1e-10
                np.testing.assert_allclose(record[1:4], xyz[j])
                np.testing.assert_array_equal(record[4:7], rgb[j])
                for i in range(3):
                    assert struct.unpack("<II", stream.read(8)) == (i + 1, j)
            assert not stream.read()

        with np.testing.assert_raises(ValueError):
            output_path(source, source / "results")
        with np.testing.assert_raises(ValueError):
            output_path(source, root)
        photo = paths[0]
        payload = photo.read_bytes()
        camera_path = d / "cameras.bin"
        camera_path.unlink()
        camera_path.symlink_to(photo)
        with np.testing.assert_raises(ValueError):
            write()
        assert photo.read_bytes() == payload


if __name__ == "__main__":
    test_export()
    print("COLMAP output and source protection passed")
