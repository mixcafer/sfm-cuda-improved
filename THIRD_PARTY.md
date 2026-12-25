# Third-party code

This repository includes a headless subset of [InstantGS](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) by Jongyoon Kim and Jungdam Won, Seoul National University.

- The exact upstream revision is `e2a14b9df502f1dc5222d28f2b1e26707de389a2`.
- [The license](third_party/InstantGS/LICENSE) and [citation](third_party/InstantGS/CITATION.cff) are included with the upstream files.
- Files under `third_party/InstantGS/` are unmodified upstream sources. The subset contains the training and rendering core, scene and argument modules, and selected utilities. The upstream desktop viewer, datasets, illustrative images, models and evaluation code are omitted.
- [The build script](scripts/build_backend.py) compiles the headless CUDA and image-loader extensions. [The pipeline](reconstruct.py) invokes the upstream training schedule and writes a compatible PLY. The Python camera browser uses the upstream renderer.

The global SfM implementation in `fast_sfm/` exports a COLMAP-compatible binary model. Stock COLMAP is not needed to build or run the reconstruction. The third-party license above applies to the InstantGS files.
