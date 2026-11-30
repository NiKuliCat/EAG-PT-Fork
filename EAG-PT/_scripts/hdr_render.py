"""Render the locked AR/ARM Kitchen matrix. Run from EAG-PT on the Linux training host."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.diagnose_kitchen_relighting import Inputs, render
from libraries.configs import TracerConfig
from libraries.classes import EAGNvsDataset, EmissionAwareGaussians
from libraries.kitchen_relighting import relight_kitchen
from libraries.utilities import setup_torch_and_random

MODELS = {
    "ar": ("_output/kitchen-cache-750f68b-400/render/optimized-2d-gaussians_pbr_ar.ply",
           "e57b23fc4cabef5d3c9216d1d9991e901b53ece00e3df58f652763991f00cc17"),
    "arm": ("_output/kitchen-metallic-v1-400/metallic.ply",
            "1d84d0b9528083b5a1548459b662f6433c8a5e5aa1561355ecf4caaf96403deb")}
BALL = Path("_output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--only-spp", type=int, choices=(64,1024))
    parser.add_argument("--only-seed", type=int, choices=(0,19))
    parser.add_argument("--exact-ggx", action="store_true", help="Run the single-factor ARM GGX candidate")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    setup_torch_and_random()
    os.environ["EAG_PT_EXACT_GGX"] = "1" if args.exact_ggx else "0"
    conf = TracerConfig(argparse.ArgumentParser())
    conf.NVS_DATASET_PATH = args.dataset
    conf.PBR_ENABLED = conf.DATASET_IS_SYNTHETIC = True
    conf.PBR_PT_USE_RUSSIAN_ROULETTE = False
    conf.PBR_PT_SHADOW_TMIN = protocol["shadow_tmin"]
    conf.process()
    if sha256(conf.NVS_DATASET_TRANSFORMS_JSON_PATH) != protocol["manifest_sha256"]:
        raise ValueError("Camera manifest differs from registered data")
    names = protocol["frame_names"]
    git_sha = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    matrix = [(64,0,list(protocol["frames"].values())),
              (1024,0,protocol["high_spp_frames"]), (1024,19,protocol["high_spp_frames"])]
    for spp, seed, frames in matrix:
        if ((args.only_spp and spp != args.only_spp) or
                (args.only_seed is not None and seed != args.only_seed)):
            continue
        os.environ["EAG_PT_PATH_SEED"] = str(seed)
        cameras = EAGNvsDataset.LoadBlenderTransformsJson(conf,conf.NVS_DATASET_TRANSFORMS_JSON_PATH,
                                                          frame_names=[names[str(i)] for i in frames])
        for state in (0,100):
            for model,(path,expected_hash) in MODELS.items():
                if args.exact_ggx and model != "arm":
                    continue
                dest = args.output / f"{model}-s{state}-n{spp}-seed{seed}"
                receipt = dest / "hdr-render.json"
                if receipt.exists():
                    done = json.loads(receipt.read_text())
                    if (done["protocol_sha256"] != sha256(args.protocol) or done["model_sha256"] != expected_hash
                            or done["code"] != git_sha or done.get("exact_ggx",False) != args.exact_ggx):
                        raise ValueError(f"Incompatible completed run in {dest}")
                    continue
                if sha256(Path(path)) != expected_hash:
                    raise ValueError(f"Incorrect input model {path}")
                gaussians = EmissionAwareGaussians.LoadPly(path=path)
                if state == 100:
                    conf.kitchen_source_count = gaussians.count
                    gaussians = relight_kitchen(gaussians,EmissionAwareGaussians.LoadPly(path=BALL),
                                                conf.PBR_KITCHEN_LIGHTBALL_CENTER)
                dest.mkdir(parents=True,exist_ok=True)
                torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                gaussians.savePathTracingResultsOnCameras(tracer_config=conf, cameras=cameras, spp=spp,
                                                         bounce_limit=7, folder_path=dest)
                inputs = Inputs()
                for frame in frames:
                    render(inputs,dest,names[str(frame)],spp)
                save(receipt,dict(code=git_sha, frames=frames, protocol_sha256=sha256(args.protocol),
                                  model_sha256=expected_hash, ball_sha256=sha256(BALL) if state else None,
                                  state=state, seed=seed, spp=spp, bounces=7, exact_ggx=args.exact_ggx,
                                  seconds=time.monotonic()-t0,
                                  gpu=torch.cuda.get_device_name(), torch_peak_allocated=torch.cuda.max_memory_allocated(),
                                  exr_sha256=inputs.hashes))
                print("HDR_RENDER", dest, flush=True)
                del gaussians


if __name__ == "__main__":
    main()
