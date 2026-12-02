"""Lock the development decision, render fresh teachers, or score paired exports on sealed poses."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from libraries.bake_teachers import digest, teacher_paths
from libraries.classes import EAGCamera, EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.utilities import UTILITIES_IO, setup_torch_and_random
from _scripts.kitchen_render_comparison import save
from _scripts.roadmap_bake import measure
from _scripts.run_baking_quality import freeze, read
from _scripts.run_metal_studio import execute


def registered_cameras(doc):
    cameras = []
    for f in doc["frames"]:
        pose = torch.tensor(f["transform_matrix"],dtype=torch.float32)
        extrinsic = pose.clone()
        extrinsic[:3,1:3] *= -1
        cameras.append(EAGCamera(540,360,doc["fx"],doc["cx"],doc["fy"],doc["cy"],
                                  pose[:3,:3],pose[:3,3],torch.linalg.inv(extrinsic),f["file_name"]))
    return cameras


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("lock","teachers","score","generate","evaluate"))
    p.add_argument("--scene",choices=("kitchen","metal-studio"),required=True)
    for k in ("baseline","run"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=("baseline","candidate"))
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    run = args.run.resolve()/args.scene
    old = args.baseline.resolve()/("baking-"+args.scene)
    original = old/"fit/baked.ply"
    candidate = run/"lr001-fit/baked.ply"
    inputs = read(run/"inputs.json")
    edited = old/"train64/edited.ply"
    if digest(old/"result.json") != inputs["baseline"] or digest(edited) != read(old/"result.json")["inputs"]["edited_model"]:
        raise ValueError("Original scene identity changed")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if args.mode=="lock":
        dev = {k:read(run/(label+"-dev/evaluation.json")) for k,label in
               (("baseline","baseline"),("candidate","lr001"))}
        means = {k:v["means"]["baked"] for k,v in dev.items()}
        a,b = means["candidate"],means["baseline"]
        selected = "candidate" if a["srgb_psnr"]>b["srgb_psnr"] and a["local_mae"]<b["local_mae"] else "baseline"
        models = {"baseline":digest(original),"candidate":digest(candidate)}
        if (any(models[k]!=v["baked"] for k,v in dev.items()) or
                any(v["names"]!=inputs["dev"] for v in dev.values()) or
                dev["candidate"]["teachers"]!=dev["baseline"]["teachers"]):
            raise ValueError("Unpaired development receipts")
        freeze(run/"candidate-lock.json",dict(models=models,selected=selected,development=means,
            factor="Adam lr 0.01 to 0.001",poses_sha256=inputs["holdout_poses_sha256"],
            evaluation_code=digest(Path(__file__)),measure_code=digest(Path(__file__).with_name("roadmap_bake.py")),
            locked_at_commit=commit))
        return
    lock = read(run/"candidate-lock.json")
    if lock["evaluation_code"]!=digest(Path(__file__)) or lock["measure_code"]!=digest(Path(__file__).with_name("roadmap_bake.py")):
        raise ValueError("Scoring implementation differs from the lock")
    root = run/"reference"
    if digest(root/"transforms.json") != lock["poses_sha256"]:
        raise ValueError("Sealed camera fingerprint changed")
    if args.mode in ("teachers","score"):
        base = [sys.executable,"-m","_scripts.accept_bake"]
        flags = ["--scene",args.scene,"--run",args.run.resolve(),"--baseline",args.baseline.resolve()]
        if args.mode=="teachers":
            execute(run,run/"fresh64",["teachers.json","receipt.json"],lambda out:base+["generate",*flags,"--out",out])
        else:
            for arm in ("baseline","candidate"):
                execute(run,run/("fresh-"+arm),["evaluation.json","receipt.json"],lambda out:
                    base+["evaluate",*flags,"--arm",arm,"--out",out])
        return
    setup_torch_and_random()
    os.environ["EAG_PT_PATH_SEED"] = "0"
    doc = read(root/"transforms.json")
    cams = registered_cameras(doc)
    if len(cams)!=50 or len(set(c.name for c in cams))!=50:
        raise ValueError("Invalid held-out camera identities")
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    if args.mode=="generate":
        cfg = TracerConfig(parser=argparse.ArgumentParser())
        cfg.OUTPUT_FOLDER_PATH = out
        cfg.PBR_ENABLED = cfg.RENDER_FOR_LIGHT_BAKING = True
        cfg.PBR_PT_SHADOW_TMIN = .01
        cfg.PBR_PT_USE_RUSSIAN_ROULETTE = False
        cfg.I_SCENE_EDITING_SCENARIO = read(old/"result.json")["inputs"]["scenario"]
        cfg.bake_manifest_split = "fresh50"
        shutil.copyfile(edited,out/"edited.ply")
        EmissionAwareGaussians.LoadPly(edited).savePathTracingResultsOnCameras(cfg,cams,spp=64,bounce_limit=7,folder_path=out)
    else:
        model = {"candidate":candidate,"baseline":original}[args.arm]
        if digest(model) != lock["models"][args.arm]:
            raise ValueError("Model changed after selection")
        images = teacher_paths(run/"fresh64",cams,edited,require_manifest=True,split="fresh50")
        gt = read(root/"gt-index.json")
        if gt["poses_sha256"]!=lock["poses_sha256"] or set(gt["images"])!={c.name for c in cams}:
            raise ValueError("GT registration differs from pose lock")
        teachers = []
        for c,image in zip(cams,images,strict=True):
            path = root/"Image"/(c.name+".exr")
            if digest(path)!=gt["images"][c.name]:
                raise ValueError(f"GT file changed for {c.name}")
            c.gt_image_radiance_rgb_linear_premultiplied = UTILITIES_IO.ReadExrImage(path).cpu()[:3]
            teachers.append(UTILITIES_IO.ReadExrImage(image).cpu()[:3])
            for rgb in (teachers[-1],c.gt_image_radiance_rgb_linear_premultiplied):
                if tuple(rgb.shape)!=(3,360,540) or not torch.isfinite(rgb).all():
                    raise ValueError(f"Invalid EXR for {c.name}")
        summary = measure(EmissionAwareGaussians.LoadPly(model),cams,teachers,out)
        other = [s for s in summary["other_gpu_process_check"] if s.split(",")[0].strip()!=str(os.getpid())]
        if other or not summary["other_gpu_process_check"] or summary["end_to_end"]["samples"]!=500:
            raise ValueError(f"Invalid timing session, processes={summary['other_gpu_process_check']}")
        save(out/"evaluation.json",summary)
    save(out/"receipt.json",dict(commit=commit,mode=args.mode,arm=args.arm,device=torch.cuda.get_device_name(),
        model_sha256=lock["models"].get(args.arm),candidate_lock=digest(run/"candidate-lock.json"),
        poses=digest(root/"transforms.json"),edited=digest(edited),gt_index=digest(root/"gt-index.json") if args.arm else None,
        teachers=digest((run/"fresh64" if args.arm else out)/"teachers.json")))


if __name__=="__main__":
    main()
