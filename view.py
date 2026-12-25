"""Browse reconstructed cameras with the InstantGS CUDA renderer, without source images."""

import argparse
import math
import sys
import time
from pathlib import Path


def load(output, width):
    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "InstantGS"))
    import instantgs as ig
    from scene.dataset_readers import read_colmap_scene_info
    from scene.gaussian_model import GaussianModel

    if not torch.cuda.is_available():
        raise RuntimeError("The InstantGS viewer requires CUDA.")
    models = list((output / "sfm").glob("*/sparse/0/images.bin"))
    if len(models) != 1:
        raise ValueError(
            f"Expected one sfm/<scene>/sparse/0/images.bin in {output}, found {len(models)}."
        )
    info = read_colmap_scene_info(models[0].parents[2], "", False, require_point_cloud=False)
    views = info.train_cameras
    metadata = list(views.metadata())
    _, poses = ig.camera_upload.upload_camera_transforms(
        views.rotations[views.indices], views.translations[views.indices]
    )
    model = GaussianModel()
    model.load_ply(output / "scene.ply")
    state = ig.RenderState(
        model.gaussian_parameters,
        torch.zeros(3, device="cuda"),
        0.25,
        model.active_sh_degree,
        info.radius,
    )
    # The native camera constructor includes training targets. Rendering never reads them.
    empty = torch.empty(0, device="cuda", dtype=torch.uint8)
    cameras = []
    for i, (m, pose) in enumerate(zip(metadata, poses)):
        w = min(width, m.width) if width else m.width
        h = max(1, round(w * m.height / m.width))
        cameras.append(
            ig.Camera(i, h, w, *pose, math.tan(m.fov_x / 2), math.tan(m.fov_y / 2), empty, 0, empty)
        )

    def render(i):
        rgb = state.render(cameras[i]).permute(1, 2, 0).contiguous().cpu().numpy()
        return Image.fromarray(rgb)

    print(f"{len(model.get_xyz):,} Gaussians, {len(cameras)} registered cameras")
    return render, [m.image_name for m in metadata]


def browse(render, names, index, fps):
    try:
        import tkinter as tk

        from PIL import ImageTk
    except ImportError as exc:
        raise SystemExit(
            "Interactive viewing requires Python with Tk and Pillow.ImageTk. "
            "Use --snapshot preview.png for headless rendering."
        ) from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(f"Cannot open a display ({exc}). Use --snapshot preview.png.") from exc
    root.configure(bg="#14161a")
    screen = tk.Label(root, bg="black", borderwidth=0)
    screen.pack()
    status = tk.Label(root, bg="#14161a", fg="white", pady=8)
    status.pack(fill="x")
    timer = None

    def draw():
        root.title(f"InstantGS    {index + 1}/{len(names)}    {names[index]}")
        status.configure(
            text="←  Previous       →  Next       Space  "
            + ("Pause" if timer is not None else "Play")
            + "       Esc  Quit"
        )
        screen.photo = ImageTk.PhotoImage(render(index))
        screen.configure(image=screen.photo)

    def advance(step):
        nonlocal index
        index = (index + step) % len(names)
        draw()

    def tick():
        nonlocal timer
        start = time.perf_counter()
        advance(1)
        elapsed = time.perf_counter() - start
        timer = root.after(max(1, round(1000 * (1 / fps - elapsed))), tick)

    def toggle(event):
        nonlocal timer
        if timer is None:
            timer = root.after(1, tick)
        else:
            root.after_cancel(timer)
            timer = None
            draw()

    root.bind("<Left>", lambda event: advance(-1))
    root.bind("<Right>", lambda event: advance(1))
    root.bind("<space>", toggle)
    root.bind("<Escape>", lambda event: root.destroy())
    draw()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="reconstruct.py output directory")
    parser.add_argument(
        "--snapshot", type=Path, help="write a PNG and exit without opening a window"
    )
    parser.add_argument(
        "--index", type=int, default=0, help="first camera, zero-based in filename order"
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="maximum render width (0 for native)"
    )
    parser.add_argument("--fps", type=float, default=10, help="target playback rate")
    args = parser.parse_args()
    if args.width < 0 or not 0 < args.fps <= 240:
        parser.error("Use a nonnegative width and a playback rate in (0, 240].")
    try:
        render, names = load(args.output, args.width)
        if not 0 <= args.index < len(names):
            parser.error(f"--index must be between 0 and {len(names) - 1}")
        if args.snapshot:
            image = render(args.index)
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            with args.snapshot.open("xb") as file:
                image.save(file, format="PNG")
            print(f"{names[args.index]} at {image.width}x{image.height} saved to {args.snapshot}")
        else:
            browse(render, names, args.index, args.fps)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
