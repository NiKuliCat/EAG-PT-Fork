"""Compare the preselected original and edited lights at a common exposure on frame 40."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from _scripts.diagnose_kitchen_relighting import Inputs, manifest, render
from _scripts.plot_kitchen_reference import display
from _scripts.score_window_edit import load_gt, matched_cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("_output/kitchen-four-phase-v1"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = Inputs()
    paired = args.root / "test50"
    source, original, relit = [manifest(inputs, p) for p in (args.dataset, paired / "original", paired / "relit")]
    name, original_name, relit_name = matched_cameras(source, original, relit, "40")[40]
    gt0 = load_gt(inputs, paired / "original", original_name)["rgb"]
    gt100 = load_gt(inputs, paired / "relit", relit_name)["rgb"]
    original_pred, baseline, clipped = [render(inputs, args.root.parent / d / "2-pathtracing-spp1024", name, 1024)
                                       for d in ("fourphase-1024-s0", "fourphase-1024-s100-base", "fourphase-1024-s100-clip")]
    board = Image.new("RGB", (3 * 552, 3 * 399 + 28), "white")
    draw = ImageDraw.Draw(board)
    draw.text((8, 7), "Kitchen view 40 | 1024 SPP / 7 bounces | exposure 0 EV | all errors use the same linear scale (white = 0.10)", fill="black")
    for row, (title, gt, result) in enumerate((("Original lighting", gt0, original_pred),
                                               ("Moved light / original surfels", gt100, baseline),
                                               ("Moved light / aperture clipping", gt100, clipped))):
        pred = result["denoised"]
        error = np.abs(pred - gt).mean(axis=-1)
        error_img = Image.fromarray(np.uint8(255 * np.clip(error / .10, 0, 1))).convert("RGB")
        columns = [("Cycles reference", display(gt)), ("A8 denoised", display(pred)),
                   (f"Absolute linear error / mean {error.mean():.5f}", error_img)]
        for col, (label, img) in enumerate(columns):
            x, y = 8 + col * 552, 29 + row * 399
            draw.text((x, y), f"{title} | {label}", fill="black")
            board.paste(img, (x, y + 20))
    with args.output.open("xb") as stream:
        board.save(stream, "PNG")


if __name__ == "__main__":
    main()
