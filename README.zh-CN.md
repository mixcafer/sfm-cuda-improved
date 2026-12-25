# sfm-cuda-improved

输入一组无序照片和已知内参，在 GPU 上估计相机位姿、三角化稀疏点，再用 InstantGS 优化出 3D Gaussian 地图。无需预训练权重、输入位姿或安装 COLMAP。当前版本按整组照片做全局重建，可实时浏览建好的地图。

## 留出视角效果与精度

| Bicycle · 22.32 dB | Kitchen · 32.05 dB | Room · 22.13 dB |
|:---:|:---:|:---:|
| [![Bicycle 留出视角渲染](docs/results/images/bicycle.webp)](docs/results/images/bicycle.webp) | [![Kitchen 留出视角渲染](docs/results/images/kitchen.webp)](docs/results/images/kitchen.webp) | [![Room 留出视角渲染](docs/results/images/room.webp)](docs/results/images/room.webp) |

上图是 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 中未参与建图的视角。图注给出各场景测试列表中间帧的**单帧 PSNR**。下表用全部留出图评分，先求每个场景的平均值，再按场景等权平均。

| 场景 | 建图 / 留出 | 耗时 ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 中心误差 ↓ | 旋转误差 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 室内 4 场 | 981 / 141 | 3.245 s | 27.17 | 0.858 | 0.282 | 0.214% | 0.126° |
| 室外 5 场 | 713 / 105 | 1.688 s | 22.45 | 0.665 | 0.324 | 0.120% | 0.029° |
| **全部 9 场** | 1,694 / 246 | 2.380 s | 24.54 | 0.751 | 0.306 | 0.162% | 0.072° |

1,694 张建图照片全部注册。中心误差和旋转误差只衡量**训练相机**与参考轨迹的一致性。每个场景仅用训练相机对齐一次，246 个留出视角均未做单独位姿优化。耗时为单张 RTX 5090 上各场景热机中位数的平均值。

[完整结果与误差图](docs/results/README.md) · [原图与渲染对照](docs/results/README.md#eth3d-comparisons) · [逐帧 CSV](docs/results/views.csv) · [复现步骤](docs/results/README.md#reproduce)

## Room 速度与画质对比

同一张 RTX 5090、同一组内参，从读入 272 张图到 GPU 上得到可渲染的高斯地图，**sfm-cuda-improved 用时 3.16 秒，ReCoSplat 用时 4.76 秒**。在 39 张留出图上，sfm-cuda-improved 的平均 PSNR 高 2.14 dB，其中 29 张领先。

| 方法 | 输入 | 读图到 GPU 地图 ↓ | 启动到写出 PLY ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|---:|---:|
| sfm-cuda-improved · 1,000 步 | RGB + 内参 | 3.160 s | 4.529 s | 21.78 | 0.7023 | 0.3411 |
| ReCoSplat | RGB + 内参 | 4.757 s | 11.667 s | 19.64 | 0.6429 | 0.4543 |
| ReCoSplat | 纯 RGB | 4.694 s | 11.666 s | 12.74 | 0.5123 | 0.5799 |
| 原版 Graphdeco 3DGS · 30,000 步 | RGB + COLMAP 模型 | — | 833.061 s | 31.65 | 0.9205 | 0.2171 |

GPU 建图时间取预热一次后三次实测的中位数。进程时间包含启动、加载所需权重和导出标准 PLY。原版 3DGS 使用数据集自带的相机位姿与稀疏点，不计 SfM。ReCoSplat 输入 224 × 224 中心裁剪图，每 8 张更新一次。sfm-cuda-improved 一次处理整组照片。此表统一用 Graphdeco 评分脚本对 1557 × 1038 的完整 PNG 评分。

[评测协议与耗时明细](docs/results/room.md) · [39 张逐帧对照](docs/results/room-comparison.csv) · [计时记录](docs/results/room-timings.json)

## 安装

按 [英文安装说明](README.md#build) 准备 CUDA 工具链、PyTorch 和 Python 环境，运行 `make JOBS=6` 和 `make test`。测试会自行生成图像，检查相机恢复、留出图隔离、PLY 导出和重新渲染。只需 SfM 时可运行 `make sfm`。

## 从照片建图

照片应已去畸变，尺寸相同，共用一组针孔内参。以下四个数是像素单位的 fx、fy、cx、cy 示例，使用时换成实际值。输出目录应为空，且位于输入目录之外。

```bash
python reconstruct.py photos --intrinsics 1050 1050 800 600 --out runs/demo
python view.py runs/demo --snapshot runs/demo/preview.png
```

已有 COLMAP 格式的场景，可直接读照片和相机内参。程序重新估计位姿及三维点。下面的命令每八张留出一张，预热一次再测三次。

```bash
python reconstruct.py /data/room --holdout 8 --warmup 1 --repeats 3 --compact --out runs/room
```

只导出 COLMAP 稀疏模型，运行 `python fast_sfm/resident.py /data/room --out runs/poses`。详细参数见 [SfM 文档](fast_sfm/README.md)。

## 查看结果

- `scene.ply` 默认采用通用 float32 格式，加 `--compact` 可保存为 InstantGS 压缩格式。
- `sfm/<场景名>/sparse/0/` 包含 COLMAP 相机、图像位姿、三维点及观测轨迹。相邻的 `images/` 目录是原图的符号链接。
- `result.json` 包含各次重建的耗时、注册率、稀疏点数和高斯数量。
- `python view.py runs/demo` 可在安装 Tk 的桌面环境中浏览已注册的相机。左右键切换，空格播放或暂停，Esc 退出。服务器上可用 `--snapshot` 输出 PNG。这里显示的是输入相机视角。

## 实测与限制

单卡 RTX 5090 上，24 张 RealEstate10K 图像热机中位数 0.207 秒。Mip-NeRF 360 Room 的 272 张建图照片全部注册，热机中位数 3.128 秒。计时覆盖读图到 GPU 地图就绪，初始化和最终 PLY 写盘单列。详见 [耗时分解](README.md#how-fast)。

所有图像两两匹配，耗时随图像数量增加而快速增长。弱纹理、重复纹理、视差不足或内参不准都可能导致部分注册或重建失败。SfM 使用真实主点，InstantGS 后端默认主点位于图像中心。容器中请给 `/dev/shm` 预留足够空间。上游源码、许可与引用信息见 [第三方说明](THIRD_PARTY.md)。
