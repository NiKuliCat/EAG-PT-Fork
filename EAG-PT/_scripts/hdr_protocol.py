"""Lock Kitchen training-camera strata using only registered GT, before rendering AR/ARM."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, RGB, LUMA, hit
from _scripts.kitchen_render_comparison import save, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cameras = args.dataset / "transforms.json"
    entries = json.loads(cameras.read_text(encoding="utf-8"))["frames"]
    features = {}
    inputs = Inputs()
    for i, entry in enumerate(entries):
        if i % 8 == 0:
            continue
        name = entry["file_name"]
        def pixels(layer, kind="scalar"):
            return inputs.exr(args.dataset / layer / (name + ".exr"), kind)[::4, ::4]
        mask = hit(pixels("Depth"))
        emit = pixels("Emit", "emitter") > .1
        mat = mask & ~emit
        metal = pixels("Metallic")
        rough = pixels("Roughness")
        y = pixels("Image", RGB) @ LUMA
        features[i] = dict(metal=float((mat & (metal > .5)).mean()),
                           glossy=float((mat & (rough < .25) & (y >= np.quantile(y[mat], .9))).mean()) if mat.any() else 0.,
                           diffuse=float((mat & (rough >= .5) & (metal <= .05)).mean()),
                           source=float(emit.mean()))
    selected = {}
    for role in ("metal", "glossy", "diffuse", "source"):
        pos = [k for k in features if features[k][role] > 0 and k not in selected.values()]
        q = np.quantile([features[k][role] for k in pos], .85)
        selected[role] = min(pos, key=lambda k: (abs(features[k][role] - q), k))
    ids = list(selected.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, dict(training_only=True, manifest_sha256=sha256(cameras), frames=selected,
                          features={str(k): features[k] for k in ids}, high_spp_frames=ids[:2],
                          frame_names={str(k): entries[k]["file_name"] for k in ids},
                          selection="GT-only stride-4 sample, nearest 85th percentile among positive training cameras for each successive stratum, smaller id breaks ties; test ids divisible by 8 excluded",
                          low_spp=64, high_spp=1024, seeds=[0,19], physical_bounces=7,
                          cycles_seed=0, cycles_samples=1024, original_cycles_bounces=17,
                          emitter_threshold=.1, shadow_tmin=.01, nee=True, mis=True, rr=False))
    print(selected)


if __name__ == "__main__":
    if os.getenv("OIIO_DLL_DIR"):
        dll = os.add_dll_directory(os.environ["OIIO_DLL_DIR"])
    main()

