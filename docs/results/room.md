# From photographs to a Gaussian map on Room

[Project](../../README.md) · [Per-view measurements](room-comparison.csv) · [Timing samples](room-timings.json)

All runs used one RTX 5090 with CUDA 12.8, PyTorch 2.8 and Python 3.12. We sorted the 311 images in [Mip-NeRF 360 Room](https://jonbarron.info/mipnerf360/) by filename and withheld indices 0, 8, 16 and so on. The split has 272 reconstruction views and 39 test views.

The CSV and JSON retain the original method key `instantsfm` for compatibility. It refers to sfm-cuda-improved.

## Measurements

| Method | Inputs | Warm build | Images/s | Process to PLY | PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| sfm-cuda-improved | RGB + intrinsics | 3.160 s | 86.1 | 4.529 s | 21.78 | 0.7023 | 0.3411 |
| ReCoSplat | RGB + intrinsics | 4.757 s | 57.2 | 11.667 s | 19.64 | 0.6429 | 0.4543 |
| ReCoSplat | RGB | 4.694 s | 57.9 | 11.666 s | 12.74 | 0.5123 | 0.5799 |
| Graphdeco 3DGS | RGB + dataset COLMAP model | — | — | 833.061 s | 31.65 | 0.9205 | 0.2171 |

With the same calibration, sfm-cuda-improved took 34% less time to build the map. Its PSNR was higher on 29 of 39 views, SSIM on 31 and LPIPS was lower on all 39. Graphdeco produced the best average image quality. Its training command starts with poses and points already available.

**Warm build** starts before image loading and ends at the synchronized, renderable GPU map. Each run starts a fresh reconstruction. The table uses the median of three timed runs after one warmup. It excludes process startup, weight loading, disk export, test renders and scoring. Images/s is 272 divided by the median. sfm-cuda-improved needs the entire batch before it produces a map. ReCoSplat can update its map after every eight inputs.

**Process to PLY** measures a separate fresh command with a single run, including interpreter startup, CUDA initialization, model loading if needed and standard float32 PLY export. Binaries and weights were available locally. The file cache was not flushed. We timed the original 3DGS training command externally and left its training loop untouched. No GPU-only timing was collected for that command.

## Input and camera handling

- [sfm-cuda-improved](https://github.com/mixcafer/sfm-cuda-improved/tree/6b53779c082f0619767463dd247a102935efbf45) reads the shared pinhole intrinsics and the training JPEGs at 1557 × 1038. It estimates all 272 poses and points from scratch. Median stage times were 2.339 s for SfM, 0.333 s for Gaussian preparation and 0.486 s for the 1,000-step preset. The three stage medians can differ slightly from the median total.
- [ReCoSplat](https://arxiv.org/html/2603.09968v2) is a fast online feed-forward comparison. We used the [released encoder](https://github.com/peelstnac/ReCoSplat/tree/2aed81e3c4a591b487eb2a8630df12124521e229) and [224 × 224 weights](https://huggingface.co/chfrn/ReCoSplat/tree/5d0da4d3d2dd58f4fba8622098aa5894a38338f2) on the same 272 files in filename order. The loader used 18 workers and the upstream Lanczos resize and center crop. We ran 34 chunks of eight views, with no supplied poses. The calibrated run used the same pinhole matrix adjusted for resizing and cropping. The RGB-only run inferred focal lengths. Median forward times were 4.369 s and 4.311 s respectively.
- [Original 3DGS](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) used the dataset reconstruction, including its test-camera geometry, and the unmodified indoor benchmark commands below. It used 272 images for appearance training and saved the default 7k and 30k checkpoints. The table reports 30k. Reconstructing the supplied COLMAP model is outside this timing.

For both methods that estimate poses, we excluded the 39 test photographs before reconstruction. A single similarity was fitted to training camera centers and orientations using [the same alignment](../../evaluate.py) for each map. We applied it to the reference test cameras without per-view refinement. Training camera errors after alignment were as follows.

| Method | Relative center RMSE ↓ | Median rotation error ↓ |
|---|---:|---:|
| sfm-cuda-improved | 0.735% | 0.469° |
| ReCoSplat with intrinsics | 2.590% | 0.513° |
| ReCoSplat RGB only | 15.573% | 4.563° |

These results measure full-frame reconstruction on one scene. The fixed-camera scores reflect pose error as well as map quality. ReCoSplat receives less horizontal image coverage because of its square crop. These conditions differ from the paper's benchmarks.

## Scoring

We scored the last of the three warm runs for each pose-estimating method. The separately timed single sfm-cuda-improved run scored 21.41 dB. GPU optimization can produce different maps across runs.

We rendered both estimated maps with gsplat 1.5.3 using classic rasterization, a black background and the full 1557 × 1038 reference intrinsics. ReCoSplat's native covariances and degree-zero SH were used directly with the released opacity threshold of 0.005. Graphdeco used its own renderer. All four rows use the same [Graphdeco metrics.py](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/metrics.py) on 8-bit RGB PNGs. We verified all 39 ground-truth images against the decoded originals pixel by pixel. Each metric is averaged over the 39 views. The [nine-scene table](README.md) uses a separate run, floating-point renders and a different LPIPS input scaling.

## Commands and settings

Set `ROOM` to a scene directory containing `images_2/` and `sparse/0/`. Run the following commands in their respective repositories.

```bash
python reconstruct.py "$ROOM" --holdout 8 --out runs/room-single
python reconstruct.py "$ROOM" --holdout 8 --warmup 1 --repeats 3 --out runs/room-warm
python evaluate.py runs/room-warm "$ROOM" --skip-lpips
```

```bash
python train.py -s "$ROOM" -i images_2 -m "$MODEL" --disable_viewer --quiet --eval --test_iterations -1
python render.py --iteration 7000 -s "$ROOM" -m "$MODEL" --quiet --eval --skip_train
python render.py --iteration 30000 -s "$ROOM" -m "$MODEL" --quiet --eval --skip_train
python metrics.py -m "$MODEL"
```

For ReCoSplat we selected `unposed_uncalibrated` and `unposed_calibrated` in the upstream model config. We used `forward_streaming` with both chunk sizes set to eight, identity placeholders for the unused extrinsics, and no ground-truth scale matching. In the RGB-only branch the normalized principal point is centered. The network predicts both focal lengths. Both runs returned `use_gt_pose=False`. The standard PLY writer used covariance decomposition batches of 16,384 to fit the local cuSOLVER interface.

To score external renders, arrange the images under `test/<method>/renders/`, numbered `00000.png` to `00038.png` in test order. Link `test/<method>/gt/` to the stock 30k ground-truth folder. Run the unchanged Graphdeco `metrics.py -m` on the directory containing `test/`.
