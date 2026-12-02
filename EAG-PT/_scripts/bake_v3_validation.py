"""Evaluate locked exports against independently rendered Cycles GT on the v3 poses."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

import torch

from _scripts.bake_acceptance_worker import registered_cameras
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.roadmap_bake import measure
from _scripts.run_baking_quality import read
from libraries.bake_teachers import teacher_paths
from libraries.classes import EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.utilities import setup_torch_and_random, UTILITIES_IO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","out","edited"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--arm")
    p.add_argument("--scenario",type=int,required=True)
    args = p.parse_args()
    setup_torch_and_random()
    run, out = args.run, args.out
    ref = run/"reference"
    lock = read(run/"candidate-lock.json")
    if lock["poses"]!=sha256(ref/"transforms.json") or lock["edited"]!=sha256(args.edited):
        raise ValueError("Locked inputs changed")
    cams = registered_cameras(read(ref/"transforms.json"))
    if len(cams)!=50 or len({c.name for c in cams})!=50:
        raise ValueError("Invalid cohort")
    out.mkdir(parents=True,exist_ok=False)
    receipt = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   poses=lock["poses"],lock=sha256(run/"candidate-lock.json"),device=torch.cuda.get_device_name(),
                   edited=lock["edited"],arm=args.arm)
    if args.arm is None:
        cfg = TracerConfig(parser=argparse.ArgumentParser())
        cfg.OUTPUT_FOLDER_PATH = out
        cfg.PBR_ENABLED = cfg.RENDER_FOR_LIGHT_BAKING = True
        cfg.PBR_PT_SHADOW_TMIN = .01
        cfg.PBR_PT_USE_RUSSIAN_ROULETTE = False
        cfg.I_SCENE_EDITING_SCENARIO = args.scenario
        cfg.bake_manifest_split = "v3-fresh50"
        shutil.copyfile(args.edited,out/"edited.ply")
        EmissionAwareGaussians.LoadPly(args.edited).savePathTracingResultsOnCameras(
            cfg,cams,spp=64,bounce_limit=7,folder_path=out)
        receipt["teachers"] = sha256(out/"teachers.json")
    else:
        gt = read(ref/"gt-index.json")
        model = lock["exports"][args.arm]
        if (sha256(Path(model["path"]))!=model["sha256"] or gt["poses_sha256"]!=lock["poses"]
                or set(gt["images"])!={c.name for c in cams}
                or gt["source"]!=read(ref/"pose-lock.json")["blend_sha256"]):
            raise ValueError("Model or independent GT mismatch")
        manifest = read(run/"fresh64/teachers.json")
        if (manifest["spp"],manifest["bounces"],manifest["scenario"])!=(64,7,args.scenario):
            raise ValueError("Teacher configuration changed")
        files = teacher_paths(run/"fresh64",cams,args.edited,require_manifest=True,split="v3-fresh50")
        images = []
        for camera, path in zip(cams,files,strict=True):
            frame = ref/"Image"/(camera.name+".exr")
            if sha256(frame)!=gt["images"][camera.name]:
                raise ValueError(f"Changed GT at {camera.name}")
            rgb, teacher = [UTILITIES_IO.ReadExrImage(f).cpu()[:3] for f in (frame,path)]
            if any(tuple(im.shape)!=(3,360,540) or not torch.isfinite(im).all() for im in (rgb,teacher)):
                raise ValueError(f"Invalid RGB at {camera.name}")
            camera.gt_image_radiance_rgb_linear_premultiplied = rgb
            images.append(teacher)
        result = measure(EmissionAwareGaussians.LoadPly(Path(model["path"])),cams,images,out)
        pids = {int(row.split(",")[0]) for row in result["other_gpu_process_check"]}
        if pids!={os.getpid()} or result["end_to_end"]["samples"]!=500:
            raise ValueError(f"Invalid timing process set {pids}")
        save(out/"evaluation.json",result)
        receipt.update(model=model["sha256"],gt=sha256(ref/"gt-index.json"),teachers=sha256(run/"fresh64/teachers.json"))
    save(out/"receipt.json",receipt)


if __name__=="__main__":
    main()
