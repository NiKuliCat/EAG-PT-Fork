"""Verify repeatability and independence of the compiled CUDA path RNG on a Kitchen frame."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _scripts.hdr_render import MODELS, EAGNvsDataset, EmissionAwareGaussians, TracerConfig, setup_torch_and_random
from _scripts.diagnose_kitchen_relighting import Inputs,render
from _scripts.kitchen_render_comparison import save,sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p = json.loads(args.protocol.read_text())
    frame = p["frame_names"][str(p["high_spp_frames"][0])]
    setup_torch_and_random()
    conf = TracerConfig(argparse.ArgumentParser())
    conf.NVS_DATASET_PATH = args.dataset
    conf.PBR_ENABLED = conf.DATASET_IS_SYNTHETIC = True
    conf.PBR_PT_USE_RUSSIAN_ROULETTE = False
    conf.PBR_PT_SHADOW_TMIN = p["shadow_tmin"]
    conf.process()
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(conf, conf.NVS_DATASET_TRANSFORMS_JSON_PATH,frame_names=[frame])
    gaussians = EmissionAwareGaussians.LoadPly(path=MODELS["arm"][0])
    samples = []
    for i,seed in enumerate((0,0,19)):
        os.environ["EAG_PT_PATH_SEED"] = str(seed)
        folder = args.output / f"trial{i}"
        folder.mkdir(parents=True, exist_ok=False)
        gaussians.savePathTracingResultsOnCameras(conf,cameras,spp=2,bounce_limit=7,folder_path=folder)
        samples.append(render(Inputs(),folder,frame,2)["noisy"])
    if not np.array_equal(samples[0], samples[1]) or np.array_equal(samples[0], samples[2]):
        raise ValueError("The compiled kernel failed the paired/independent RNG test")
    save(args.output/"seed-test.json",dict(frame=frame,seeds=[0,0,19],spp=2,
        same_max=float(np.abs(samples[0]-samples[1]).max()),
        independent_mae=float(np.abs(samples[0]-samples[2]).mean(dtype=np.float64)),
        protocol_sha256=sha256(args.protocol)))


if __name__ == "__main__":
    main()
