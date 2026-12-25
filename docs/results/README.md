# Held-out rendering and camera accuracy

[Room comparison with ReCoSplat and original 3DGS](room.md) · [Scene metrics and timings](scenes.csv) · [All 263 test views](views.csv) · [Reproduce](#reproduce) · [Project](../../README.md)

## Mip-NeRF 360

We reconstructed all nine scenes with the same [release](https://github.com/mixcafer/sfm-cuda-improved/tree/e4399f1a27d00d7e40afb36b107b976bfe1ed33f). The 246 held-out photographs were excluded before feature extraction. Reconstruction used RGB and the shared pinhole calibration. Reference poses entered only the evaluation.

| Scene | Train / test | Build ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Center ↓ | Rotation ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicycle | 169 / 25 | 1.885 s | 22.90 | 0.728 | 0.284 | 0.115% | 0.016° |
| Flowers | 151 / 22 | 1.650 s | 16.71 | 0.412 | 0.511 | 0.130% | 0.028° |
| Garden | 161 / 24 | 2.139 s | 24.41 | 0.809 | 0.186 | 0.022% | 0.010° |
| Stump | 109 / 16 | 1.297 s | 26.26 | 0.790 | 0.246 | 0.085% | 0.014° |
| Treehill | 123 / 18 | 1.469 s | 21.94 | 0.588 | 0.394 | 0.248% | 0.079° |
| Bonsai | 255 / 37 | 3.549 s | 28.71 | 0.911 | 0.268 | 0.083% | 0.019° |
| Counter | 210 / 30 | 2.767 s | 28.06 | 0.899 | 0.274 | 0.013% | 0.006° |
| Kitchen | 244 / 35 | 3.537 s | 30.12 | 0.919 | 0.169 | 0.025% | 0.012° |
| Room | 272 / 39 | 3.128 s | 21.78 | 0.702 | 0.418 | 0.735% | 0.469° |
| **All 9** | 1,694 / 246 | 2.380 s | 24.54 | 0.751 | 0.306 | 0.162% | 0.072° |

The averages give each scene equal weight. Counts are totals. Kitchen has the highest scene PSNR (30.12 dB). Flowers has the lowest (16.71 dB). All 151 Flowers training images registered, yet the foreground flowers and grass lose fine detail. Camera registration alone does not establish novel-view quality.

## Renders and error maps

Each row shows test index `floor(number of test frames / 2)`, counting from zero. The left column gives the rendering and **that frame's PSNR**. The right column shows mean absolute RGB error against the held-out photo. Every row uses the same Inferno scale, from black at 0 through purple and orange to yellow at 0.25 or above, on a 0–1 RGB range. The maps use the saved 8-bit renders. All scores use floating-point renders before preview encoding. Click an image for its full resolution.

| Render | Absolute RGB error |
|:---:|:---:|
| [![Bicycle held-out view](images/bicycle.webp)](images/bicycle.webp)<br>**Bicycle** · 22.32 dB | [![Bicycle error](images/bicycle-mae.webp)](images/bicycle-mae.webp)<br>`_DSC8776.JPG` |
| [![Flowers held-out view](images/flowers.webp)](images/flowers.webp)<br>**Flowers** · 17.06 dB | [![Flowers error](images/flowers-mae.webp)](images/flowers-mae.webp)<br>`_DSC9128.JPG` |
| [![Garden held-out view](images/garden.webp)](images/garden.webp)<br>**Garden** · 24.35 dB | [![Garden error](images/garden-mae.webp)](images/garden-mae.webp)<br>`DSC08052.JPG` |
| [![Stump held-out view](images/stump.webp)](images/stump.webp)<br>**Stump** · 28.19 dB | [![Stump error](images/stump-mae.webp)](images/stump-mae.webp)<br>`_DSC9277.JPG` |
| [![Treehill held-out view](images/treehill.webp)](images/treehill.webp)<br>**Treehill** · 24.16 dB | [![Treehill error](images/treehill-mae.webp)](images/treehill-mae.webp)<br>`_DSC8946.JPG` |
| [![Bonsai held-out view](images/bonsai.webp)](images/bonsai.webp)<br>**Bonsai** · 28.92 dB | [![Bonsai error](images/bonsai-mae.webp)](images/bonsai-mae.webp)<br>`DSCF5709.JPG` |
| [![Counter held-out view](images/counter.webp)](images/counter.webp)<br>**Counter** · 28.82 dB | [![Counter error](images/counter-mae.webp)](images/counter-mae.webp)<br>`DSCF5977.JPG` |
| [![Kitchen held-out view](images/kitchen.webp)](images/kitchen.webp)<br>**Kitchen** · 32.05 dB | [![Kitchen error](images/kitchen-mae.webp)](images/kitchen-mae.webp)<br>`DSCF0792.JPG` |
| [![Room held-out view](images/room.webp)](images/room.webp)<br>**Room** · 22.13 dB | [![Room error](images/room-mae.webp)](images/room-mae.webp)<br>`DSCF4819.JPG` |

## ETH3D comparisons

The same middle-view rule applies. The left side is the held-out reference, the right side is the rendered map. The original undistorted DSLR photos were cropped around the optical center and resampled to 960 × 640 with updated intrinsics. Preview images are WebP. [Image credits and license](#credits)

| Reference | Render |
|:---:|:---:|
| [![Terrace reference](images/terrace-gt.webp)](images/terrace-gt.webp)<br>**Terrace** · `DSC_0268.png` | [![Terrace render](images/terrace.webp)](images/terrace.webp)<br>16.20 dB · SSIM 0.774 · LPIPS 0.372 |
| [![Delivery Area reference](images/delivery_area-gt.webp)](images/delivery_area-gt.webp)<br>**Delivery Area** · `DSC_0699.png` | [![Delivery Area render](images/delivery_area.webp)](images/delivery_area.webp)<br>23.86 dB · SSIM 0.857 · LPIPS 0.372 |

## Additional scenes

These three rows are excluded from the Mip-NeRF 360 average. The single 640 × 360 RealEstate10K clip uses the 24 context and eight target indices for `5aca87f95a9412c6` from [LoCoSplat's evaluation list](https://github.com/swang3081/LoCoSplat/blob/main/assets/re10k_evaluation/re10k_ctx_24v_tgt_8v_n50.json).

| Scene | Train / test | Build ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Center ↓ | Rotation ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Terrace | 20 / 3 | 0.362 s | 18.39 | 0.746 | 0.357 | 0.332% | 0.071° |
| Delivery Area | 38 / 6 | 0.407 s | 21.61 | 0.837 | 0.324 | 0.351% | 0.030° |
| RE10K `5aca87` | 24 / 8 | 0.207 s | 22.84 | 0.912 | 0.171 | 0.943% | 0.033° |

## Evaluation protocol

- **Split.** For Mip-NeRF 360 and ETH3D, sort file names and reserve indices 0, 8, 16 and so on. The five outdoor Mip-NeRF 360 scenes use `images_4`. The four indoor scenes use `images_2`. The model receives all remaining views and the shared calibration. Image sizes are recorded in [scenes.csv](scenes.csv).
- **Alignment.** Match training poses by filename. Average their relative rotations, then fit a single positive scale and translation by least squares on camera centers. This also fixes rotation about nearly straight trajectories. Apply the resulting similarity to the reference test poses once. There is no test-frame image optimization, exposure fit or pose refinement.
- **Training poses.** Center is RMS 3D position error divided by the RMS radius of the estimated training centers, in percent. Rotation is median angular error in degrees. Both compare to the dataset reconstruction. The optional SfM-only `--score` command uses a different alignment fit based on centers alone.
- **Image quality.** Reload the final exported PLY and render each held-out view directly at dataset resolution using gsplat 1.5.3, classic rasterization, degree-3 SH, a black background and the shared intrinsics. Clamp RGB to [0, 1]. Compute full-frame PSNR in dB, SSIM with an 11 × 11 Gaussian window (σ = 1.5, zero padding), and LPIPS v0.1 with VGG inputs scaled to [−1, 1]. Report the arithmetic mean of the per-view scores.
- **Timing.** The table reports synchronized wall time from image loading to GPU map readiness, including SfM, intermediate COLMAP export, GS preparation and optimization. Each scene uses 6,144 features per image at most, the 1,000-step preset, one warmup and three timed runs on one RTX 5090. The third measured map is scored. Startup, final PLY export, evaluation and rendering are excluded. Scene times are medians. Stage medians may not sum to the total.

## Reproduce

Build the project first. From the repository root, install the optional evaluation dependencies, then run the following for a scene containing `images_2/` and `sparse/0/` with reference poses. If several image sizes exist, pass the desired image folder to **both** commands. For outdoor scenes use `images_4`.

```bash
python -m pip install "scipy>=1.11" "gsplat==1.5.3"
python reconstruct.py /data/room/images_2 --out runs/room-eval --holdout 8 --warmup 1 --repeats 3 --compact
python evaluate.py runs/room-eval /data/room/images_2
```

`evaluate.py` writes PNGs and `scores.json` under `runs/room-eval/heldout/`. Use `--out` for a different evaluation folder. The first LPIPS evaluation downloads VGG weights if absent. Use `--skip-lpips` to evaluate PSNR and SSIM without those weights. Reconstruction itself needs no learned weights.

For a predefined split, reconstruct only the training files with `--holdout 0`. Pass the complete reference scene and `--split split.json` to the evaluator. The JSON must contain disjoint `train` and `test` lists of filenames. The evaluator requires exact agreement between the scheduled and registered training sets. It rejects a partial reconstruction.

## Credits

- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) by Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan and Peter Hedman, CVPR 2022. The gallery shows our rendered predictions and error maps.
- [ETH3D](https://www.eth3d.net/datasets) by Thomas Schöps, Johannes L. Schönberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys and Andreas Geiger, CVPR 2017. Sources are the [Terrace](https://www.eth3d.net/data/terrace_dslr_undistorted.7z) and [Delivery Area](https://www.eth3d.net/data/delivery_area_dslr_undistorted.7z) training scenes. The four ETH3D comparison images, including the cropped and resized references and our renderings, are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for noncommercial use with attribution and share-alike terms. This applies to those images only.
- [RealEstate10K](https://google.github.io/realestate10k/) by Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe and Noah Snavely, SIGGRAPH 2018.
- [InstantGS attribution and source revision](../../THIRD_PARTY.md).
