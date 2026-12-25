# sfm-cuda-improved

**Unordered photos → CUDA global SfM → 3D Gaussian splats.** Provide undistorted images and one shared pinhole calibration. The pipeline estimates camera poses, triangulates sparse points and optimizes a Gaussian map with [InstantGS](https://github.com/jonggul2/InstantGS). No pretrained model, input poses or stock COLMAP installation are required.

[中文说明](README.zh-CN.md) · [SfM reference](fast_sfm/README.md) · [Attribution](THIRD_PARTY.md)

## Held-out views

| Bicycle · 22.32 dB | Kitchen · 32.05 dB | Room · 22.13 dB |
|:---:|:---:|:---:|
| [![Bicycle held-out rendering](docs/results/images/bicycle.webp)](docs/results/images/bicycle.webp) | [![Kitchen held-out rendering](docs/results/images/kitchen.webp)](docs/results/images/kitchen.webp) | [![Room held-out rendering](docs/results/images/room.webp)](docs/results/images/room.webp) |

These are renders of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) cameras excluded from reconstruction. Each caption gives the **single-frame PSNR** of the middle test view. The table averages all test views within each scene, then weights scenes equally.

| Scene | Train / test | Build ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Center ↓ | Rotation ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Indoor · 4 | 981 / 141 | 3.245 s | 27.17 | 0.858 | 0.282 | 0.214% | 0.126° |
| Outdoor · 5 | 713 / 105 | 1.688 s | 22.45 | 0.665 | 0.324 | 0.120% | 0.029° |
| **All 9** | 1,694 / 246 | 2.380 s | 24.54 | 0.751 | 0.306 | 0.162% | 0.072° |

All 1,694 training images registered. Center and rotation measure **training camera** agreement after one similarity alignment per scene. The 246 test views received no pose refinement. Build time is the mean of the scene medians on one RTX 5090.

[All scenes and error maps](docs/results/README.md) · [Reference vs. render](docs/results/README.md#eth3d-comparisons) · [Per-view CSV](docs/results/views.csv) · [Run the evaluation](docs/results/README.md#reproduce)

## Room speed and quality

On one RTX 5090, **sfm-cuda-improved took 3.16 s from reading 272 images to a renderable GPU map**. With the same intrinsics, ReCoSplat took 4.76 s. sfm-cuda-improved scored 2.14 dB higher on average and won 29 of the 39 held-out views by PSNR.

| Method | Inputs | To GPU map ↓ | Process to PLY ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|---:|---:|
| sfm-cuda-improved · 1k | RGB + intrinsics | 3.160 s | 4.529 s | 21.78 | 0.7023 | 0.3411 |
| ReCoSplat | RGB + intrinsics | 4.757 s | 11.667 s | 19.64 | 0.6429 | 0.4543 |
| ReCoSplat | RGB only | 4.694 s | 11.666 s | 12.74 | 0.5123 | 0.5799 |
| Graphdeco 3DGS · 30k | RGB + COLMAP model | — | 833.061 s | 31.65 | 0.9205 | 0.2171 |

GPU times are medians of three runs after one warmup. Process times include startup, any weight loading and standard PLY export. Stock 3DGS starts from the dataset's camera poses and sparse points, so its time excludes SfM. ReCoSplat updates every eight images using 224 × 224 center crops. sfm-cuda-improved processes the full set in one batch. All scores here use Graphdeco’s PNG evaluation at 1557 × 1038.

[Protocol and timing breakdown](docs/results/room.md) · [39 paired views](docs/results/room-comparison.csv) · [Raw timings](docs/results/room-timings.json)

## How fast?

Measured on one RTX 5090 with CUDA 12.8, PyTorch 2.8 and Python 3.12. The two examples below use the same 6,144-feature cap, full input resolution and 1,000-step training preset.

| Scene | Registered views | Image size | SfM | GS preparation | GS optimization | Total to GPU map |
|---|---:|---:|---:|---:|---:|---:|
| RealEstate10K `5aca87f95a9412c6` | 24/24 | 640 × 360 | 0.075 s | 0.011 s | 0.121 s | **0.207 s** |
| Mip-NeRF 360 Room | 272/272 | 1557 × 1038 | 2.323 s | 0.326 s | 0.481 s | **3.128 s** |

Each column is a median of three synchronized runs after one warmup. Total time starts at image loading and includes sparse model export, backend input loading and optimization. It excludes interpreter startup, module loading, GPU initialization, PLY serialization and rendering. The last map took an additional 17 ms to export as a float PLY for the clip and 28 ms as a compact PLY for Room. Hardware, cache state, overlap and scene texture affect both time and registration success.

## Build

Use Linux x86-64 and a CUDA GPU with compute capability 8.0 or newer. Install a compatible NVIDIA driver and CUDA toolkit with `nvcc`, cuBLAS and cuSOLVER. The example assumes Ubuntu, Python 3.12 and CUDA 12.8.

```bash
git clone https://github.com/mixcafer/sfm-cuda-improved.git
cd sfm-cuda-improved
sudo apt-get install build-essential python3-venv python3-dev libjpeg-dev libdeflate-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
make JOBS=6
make test
```

The build targets the first visible GPU by default. Set `CAPABILITY=8.9`, for example, to target an Ada GPU. Use `make clean` before switching GPU architectures. If only camera poses and a sparse model are needed, run `make sfm`. Tests generate an eight-view scene locally. The end-to-end test withholds an unreadable file, reconstructs from the other images and reloads the exported map for rendering.

## Run

Use a flat directory of same-size JPEG or PNG images and specify `fx fy cx cy` in original image pixels. Replace the example calibration with your own. Use a new output directory outside the input.

```bash
python reconstruct.py photos --intrinsics 1050 1050 800 600 --out runs/demo
python view.py runs/demo --snapshot runs/demo/preview.png
```

For a COLMAP-format scene, pass the scene root containing `images/` or `images_*/` and `sparse/0/cameras.bin` or `cameras.txt`. Reconstruction uses only photos and calibration. Existing input poses and 3D points are ignored.

```bash
python reconstruct.py /data/room --holdout 8 --warmup 1 --repeats 3 --compact --out runs/room
python fast_sfm/resident.py /data/room --holdout 8 --out runs/poses
```

- All images are used by default. `--holdout 8` excludes indices 0, 8, 16 and so on, in filename order, before decoding. In Room this leaves 272 images for reconstruction and 39 held out.
- `--warmup` and `--repeats` default to 0 and 1. The last measured run is saved. The clip above used the 24 context frames from [LoCoSplat's 24-view evaluation list](https://github.com/swang3081/LoCoSplat/blob/main/assets/re10k_evaluation/re10k_ctx_24v_tgt_8v_n50.json) with no further holdout.
- `--compact` writes the InstantGS compact PLY. The default is a binary float32 3DGS PLY with degree-3 spherical harmonics, log scales, opacity logits and WXYZ rotations.
- `python view.py runs/demo --fps 15` uses the CUDA renderer to browse registered camera views. Use arrow keys to step, Space to play or pause and Escape to exit. Interactive mode needs a display and Python with Tk, available as `python3-tk` on Ubuntu. Snapshots work headlessly. These are reconstructed input viewpoints.

## Outputs

| Path under the output directory | Contents |
|---|---|
| `scene.ply` | Gaussian map |
| `sfm/<name>/sparse/0/` | COLMAP binary cameras, images and point tracks, plus a sparse colored PLY |
| `sfm/<name>/images/` | Symlinks to registered photos |
| `result.json` | Stage times, registration counts, sparse points, Gaussian counts and export time |

## Scope

This is global batch reconstruction. All-pairs matching has quadratic cost in the number of images. The pipeline uses CUDA DoG and RootSIFT, mutual descriptor matches, robust two-view estimation, global pose initialization, triangulation, PnP and bundle adjustment. Low parallax, repeated textures and inaccurate calibration can cause registration failures. Check the registered count in every run. A partial reconstruction uses only supported cameras.

The SfM stage supports a shared pinhole camera. The InstantGS camera model assumes a centered principal point. Recenter strongly off-axis inputs before training. Scene scale is arbitrary. The decoder uses Linux shared memory and needs about `3 × width × height × registered_images` bytes available in `/dev/shm`. This can exceed the defaults of a container.

The [pinned InstantGS sources and credits](THIRD_PARTY.md) are included for offline builds after dependencies are installed. The repository contains no datasets or model checkpoints.
