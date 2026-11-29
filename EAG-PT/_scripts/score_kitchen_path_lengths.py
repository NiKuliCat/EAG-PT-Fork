"""Compare the length of light paths in the fixed frame-120 scenario-100 diagnostic."""
import argparse
from pathlib import Path

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, LUMA, RGB, manifest, mean, registered_name, render
from _scripts.kitchen_render_comparison import save


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paired-root", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    cli.add_argument("--bounces-1", type=Path, required=True)
    cli.add_argument("--bounces-7", type=Path, required=True)
    cli.add_argument("--bounces-17", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    inp = Inputs()
    cameras = manifest(inp, args.dataset)
    entry, = [f for f in cameras["frames"] if int(f["file_name"].split("-")[0]) == 120]
    root = args.paired_root / "relit"
    name = registered_name(cameras, manifest(inp, root), entry)
    gt = inp.exr(root / "Image" / (name + ".exr"), RGB)
    values = {}
    for limit, folder in ((1, args.bounces_1), (7, args.bounces_7), (17, args.bounces_17)):
        data = render(inp, folder, entry["file_name"], 256)
        values[limit] = {k + "_luma": mean(data[k] @ LUMA)
                         for k in ("noisy", "denoised", "emission", "direct", "indirect")}
        for k in ("noisy", "denoised"):
            values[limit][k + "_rgb_mae"] = mean(np.abs(data[k] - gt))
    save(args.output, {"frame": 120, "scenario": 100, "spp": 256, "gt_luma": mean(gt @ LUMA),
                       "by_bounce_limit": values, "sha256": inp.hashes})


if __name__ == "__main__":
    main()
