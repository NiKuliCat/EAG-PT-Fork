"""Draw the four preregistered Kitchen material views before and after Metallic fitting."""
import argparse
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from _scripts.kitchen_metal_fit import load_views
from _scripts.kitchen_render_comparison import sha256
from _scripts.plot_stage1_materials import FRAMES, MASK_COLOR, display, font, heat


def main():
    import torch
    import eag_pt_tracer_optix as optix
    from libraries.classes import EmissionAwareGaussians, Differentiable_EAG_OptiX_materialpass
    from libraries.utilities import setup_torch_and_random

    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("dataset", "stage1", "run", "output"):
        cli.add_argument("--"+opt, type=Path, required=True)
    args = cli.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    trained = args.run / "metallic.ply"
    if summary["steps"] != 400 or sha256(args.stage1) != summary["source_sha256"] or sha256(trained) != summary["output_sha256"]:
        raise ValueError("Checkpoint hashes do not match the 400-step receipt")
    setup_torch_and_random()
    conf = SimpleNamespace(PBR_ENABLED=True, DATASET_IS_SYNTHETIC=True, NVS_DATASET_PATH=args.dataset,
                           DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    manifest = args.dataset / "transforms.json"
    frames = json.loads(manifest.read_text())["frames"]
    views = load_views(conf, manifest, [frames[i]["file_name"] for i in FRAMES])
    a, b = (EmissionAwareGaussians.LoadPly(path) for path in (args.stage1, trained))
    renderer = optix.SampleRenderer()
    vertices, idx = a.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vertices, idx = vertices.contiguous(), idx.contiguous()
    renderer.buildAccel(len(vertices), vertices.data_ptr(), len(idx), idx.data_ptr())
    width, height = 360, 240
    canvas = Image.new("RGB", (4 * (width + 10) + 72, 4 * (height + 14) + 110), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), "Kitchen    /    Held-out Metallic reconstruction", font=font(24), fill="#152634")
    for col, title in enumerate(("Cycles Metallic", "Stage 1 fixed Metallic", "Stage 2 fitted Metallic", "Stage 2 absolute error")):
        draw.text((62 + (width+10)*col, 54), title, font=font(17), fill="#263c4c")
    with torch.no_grad():
        for row, index in enumerate(FRAMES):
            camera, gt, mask, _ = views[frames[index]["file_name"]]
            previous, fitted = [Differentiable_EAG_OptiX_materialpass(camera, renderer, model)[2][0].cpu().numpy() for model in (a,b)]
            if not np.isfinite(fitted[mask]).all():
                raise ValueError(f"Nonfinite Metallic at {index}")
            tiles = [display(gt), display(previous), display(fitted), heat(np.abs(gt-fitted))]
            y = 81 + row*(height+14)
            draw.text((13,y+100),f"{index:03d}",font=font(16),fill="#263c4c")
            for col, rgb in enumerate(tiles):
                rgb[~mask] = MASK_COLOR
                canvas.paste(Image.fromarray(rgb).resize((width,height),Image.Resampling.LANCZOS),
                             (62 + col*(width+10),y))
    draw.text((62, 4*(height+14)+78), "Metallic: black 0, white 1. Error: dark 0, yellow 0.20 or more. Gray marks excluded pixels.",
              font=font(15),fill="#263c4c")
    with args.output.open("xb") as stream:
        canvas.save(stream, format="PNG")


if __name__ == "__main__":
    main()
