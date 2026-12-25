# Calibrated CUDA SfM

This module estimates a sparse scene from unordered photographs and a shared pinhole calibration. It uses all image pairs. There is no temporal prior. The solver reads image pixels and intrinsics only. Reference poses are optional and are read after reconstruction if you pass `--score`.

## Build

Use a Linux host with Python 3.10+, a CUDA-enabled PyTorch installation, a C++17 compiler and a CUDA toolkit containing nvcc, CUB, cuBLAS and cuSOLVER. The matcher uses INT8 Tensor Core MMA instructions for compute capability 8.0 or later. The tested build used CUDA 12.8 with `sm_120`. Run these commands from the repository root. Set `ARCH` to your GPU's compute capability. Run `make -C fast_sfm clean` before rebuilding for another architecture.

```sh
python -m pip install -r fast_sfm/requirements.txt
make -C fast_sfm ARCH=sm_120 -j4
make -C fast_sfm test PYTHON=python
```

The tests generate their own inputs. They cover SIFT stream parity, two-view RANSAC with outliers, triangulation, CUDA Graph replay, blank images, camera support and COLMAP output. Optional trajectory scoring uses SciPy and PyCOLMAP.

## Reconstruct

All JPEG or PNG photos must be undistorted and have the same dimensions. Supply `fx fy cx cy` in pixels of the input files, or use a COLMAP `PINHOLE` or `SIMPLE_PINHOLE` camera file. The numbers below illustrate a 1600 × 1200 camera.

```sh
python fast_sfm/resident.py photos --intrinsics 1050 1050 800 600 --out runs/photos
python fast_sfm/resident.py project --out runs/project
python fast_sfm/resident.py frames --camera-file calibration/cameras.txt --out runs/frames
```

For a project directory, the loader checks `images/`, then `images_*/` in lexical order, then the directory itself. It looks for `cameras.bin` or `cameras.txt` in standard COLMAP locations including `sparse/0/`. Calibration from a camera file is scaled to the input resolution. Calibrations at a common resolution that vary by less than one pixel per parameter are averaged with a warning. Multiple lenses and focal-length estimation are unsupported.

- `--native` is the default. To resize for feature extraction, use `--no-native --width 768 --height 512`. The saved intrinsics and 2D observations always refer to the source files.
- `--limit` defaults to 6144 features per image. Supported limits are 64–8192 and the solver accepts 3–1024 images. All-pairs matching grows quadratically. Memory limits can be reached earlier.
- `--holdout 8` excludes sorted indices 0, 8, 16, … before decoding. The default `--holdout 0` uses all images.
- `--score` compares registered training poses against a source `images.bin` or `images.txt` using one similarity alignment of the camera centers. Nearly collinear trajectories can make the rotation estimate unstable. This measures trajectory agreement only.

Choose an output directory outside the input. The CLI writes `<out>/result.json`, including wall time, CUDA kernel timings, input and registration counts. It refuses to overwrite an existing report. Each `<out>/<input-name>/` contains links to registered photos in `images/`, and `cameras.bin`, `images.bin`, `points3D.bin` and a colored sparse `points3D.ply` in `sparse/0/`. Preserve the source files for as long as the links are needed. A hidden `.fast_sfm.json` identifies the model during repeated in-process benchmarks. Use a fresh output directory if the inputs or reconstruction change.

## Python API

```python
from pathlib import Path
from types import SimpleNamespace
from fast_sfm import resident

opts = SimpleNamespace(
    out=Path("runs/api"),
    native=True,
    width=768,
    height=512,
    limit=6144,
    holdout=0,
    intrinsics=(1050, 1050, 800, 600),
    camera_file=None,
    score=False,
)
stats = resident.run("photos", opts)
print(stats["registered"], stats["total"], stats["seconds"])
```

The low-level `SfM` class accepts `(n, (width, height), limit)`. Copy grayscale images and a 3 × 3 intrinsic matrix into `gray` and `K`, call `compute()`, then `result()` to synchronize and read back world-to-camera poses, points, observations and timings. Coordinates use OpenCV axes and a pixel center at (0.5, 0.5). Scale is arbitrary. Serialize calls within a process because CUDA workspaces are reused. For graph replay, warm up first and preserve the same workspace and shapes as shown in `test_resident.py`.

## Pipeline and limits

The GPU runs DoG detection and RootSIFT, bidirectional angular matching, robust calibrated two-view estimation and graph initialization. It then alternates track construction, triangulation and bundle adjustment with two PnP passes. The final triangulation uses a two-pixel threshold in working coordinates. During export, cameras with fewer than 15 observations are removed along with newly orphaned tracks. Check `registered` against `total` before using a result. Low overlap, poor calibration, repeated textures and small baselines can lead to partial registration or failure. The CLI reports failures and exits nonzero.
