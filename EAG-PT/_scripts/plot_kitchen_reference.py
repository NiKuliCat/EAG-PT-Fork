"""Draw a shared-exposure Kitchen reference comparison for frames 120 and 128."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from _scripts.diagnose_kitchen_relighting import Inputs, RGB, manifest, registered_name


def display(rgb):
    x = np.maximum(rgb, 0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.uint8(255 * np.clip(srgb, 0, 1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    p.add_argument("--archive", type=Path, default=Path("_data/Blender"))
    p.add_argument("--paired-root", type=Path, required=True)
    p.add_argument("--render-root", type=Path, required=True)
    p.add_argument("--ball-relit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    files = Inputs()
    cameras = manifest(files, args.dataset)
    thumb = (360, 240)
    cell_w, cell_h = 374, 268
    panel = Image.new("RGB", (4 * cell_w + 10, 3 * cell_h + 40), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((9, 6), "Kitchen | 540 x 360 | common sRGB display, exposure 0 EV | error images: mean absolute linear RGB, white = 0.25", fill="black")
    for row, (fid, scene) in enumerate(((120, 0), (120, 100), (128, 100))):
        entry, = [f for f in cameras["frames"] if int(f["file_name"].split("-")[0]) == fid]
        name = entry["file_name"]
        archive = args.archive / ("kitchen-relighted" if scene else "kitchen")
        paired = args.paired_root / ("relit" if scene else "original")
        def reference(root, subdir):
            ref = registered_name(cameras, manifest(files, root), entry)
            return files.exr(root / subdir / (ref + ".exr"), RGB)
        a = reference(archive, "Radiance-exr")
        b = reference(paired, "Image")
        folder = args.ball_relit if fid == 128 else args.render_root / f"s{scene}" / "2-pathtracing-spp64"
        pred_file, = folder.glob(f"{name}_spp64_radiance_duration*_denoised*.exr")
        prediction = files.exr(pred_file, RGB)
        error = np.uint8(255 * np.clip(np.abs(prediction - b).mean(axis=2) / .25, 0, 1))
        images = [display(a), display(b), display(prediction), Image.fromarray(error).convert("RGB")]
        titles = ["Archived Cycles", "Same-source Cycles", "A8 64 SPP, denoised", "|A8 - same-source|"]
        for col, (img, title) in enumerate(zip(images, titles)):
            x, y = 10 + col * cell_w, 33 + row * cell_h
            draw.text((x, y), f"{fid} / S{scene}    {title}", fill="black")
            panel.paste(img.resize(thumb, Image.Resampling.LANCZOS), (x, y + 17))
    with args.output.open("xb") as stream:
        panel.save(stream, format="PNG")


if __name__ == "__main__":
    main()
