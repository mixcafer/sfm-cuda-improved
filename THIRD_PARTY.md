# Third-party code

This repository includes a headless subset of [InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) by Jongyoon Kim and Jungdam Won, Seoul National University.

- The exact upstream revision is `e2a14b9df502f1dc5222d28f2b1e26707de389a2`.
- [The license](third_party/InstantGS/LICENSE) and [citation](third_party/InstantGS/CITATION.cff) are included with the upstream files.
- Files under `third_party/InstantGS/` are unmodified upstream sources. The subset contains the training and rendering core, scene and argument modules, selected utilities, and the SSIM and VGG LPIPS implementations used for evaluation. The upstream desktop viewer, datasets, illustrative images, models and benchmark drivers are omitted.
- [The build script](scripts/build_backend.py) compiles the headless CUDA and image-loader extensions. [The pipeline](reconstruct.py) invokes the upstream training schedule and writes a compatible PLY. The Python camera browser uses the upstream renderer.

The global SfM implementation in `fast_sfm/` exports a COLMAP-compatible binary model. Stock COLMAP is not needed to build or run the reconstruction. The third-party license above applies to the InstantGS files.

[The qualitative results page](docs/results/README.md#credits) credits the datasets and lists image license information separately. The optional [evaluation command](evaluate.py) uses [gsplat](https://github.com/nerfstudio-project/gsplat) and the [LPIPS](https://github.com/richzhang/PerceptualSimilarity) VGG metric. Evaluation weights are downloaded on demand and are excluded from this repository.
