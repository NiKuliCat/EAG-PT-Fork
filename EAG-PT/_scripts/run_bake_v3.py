"""Run matched Kitchen training, freeze development decisions, and score sealed v3 cameras."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from _scripts.kitchen_render_comparison import sha256
from _scripts.run_baking_quality import freeze, read
from _scripts.run_metal_studio import execute


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "lock", "teachers", "score"))
    for k in ("baseline", "previous", "run"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--scene", required=True, choices=("kitchen", "metal-studio"))
    args = p.parse_args()
    v1, v2, root = (x.resolve() for x in (args.baseline, args.previous, args.run))
    if any(root == p or root.is_relative_to(p) or p.is_relative_to(root) for p in (v1,v2)):
        raise ValueError("Use an independent output root")
    if [sha256(p/"completed.json") for p in (v1,v2)] != [
            "e2d3bf53d8ab07eac41bde949c28155ffa069937ada477444fd808e292a48179",
            "a22f5b9c3bbd704795a2be351235b9819b113123aa9e8ac36a85129da75319c1"]:
        raise ValueError("Historical receipt changed")
    scene = args.scene
    old, prev, run = v1/("baking-"+scene), v2/scene, root/scene
    models = read(prev/"candidate-lock.json")["models"]
    inputs = read(old/"result.json")["inputs"]
    edited, control = old/"train64/edited.ply", prev/"lr001-fit/baked.ply"
    diag = read(run/"diagnosis/residuals.json")
    if (sha256(edited)!=inputs["edited_model"] or sha256(control)!=models["candidate"]
            or diag["models"]!={"original":models["baseline"],"lr001":models["candidate"]}):
        raise ValueError("Model or diagnostic identity mismatch")
    os.environ["EAG_PT_PATH_SEED"] = "0"
    if args.stage == "fit":
        if scene != "kitchen":
            raise ValueError("No full directional fit passed the registered Metal pilot")
        flags = ["--dataset",inputs["dataset"],"--edited",edited,"--manifest",v1/"benchmark-kitchen/split.json",
                 "--scenario",inputs["scenario"]]
        for name, subset, teachers in (("smoke","smoke","pilot64"),("fit","train","train64")):
            execute(run, run/name, ["baked.ply","bake.json","receipt.json"], lambda out:
                    [sys.executable,"-m","_scripts.roadmap_bake","fit",*flags,"--subset",subset,"--teachers",
                     old/teachers,"--lr",.001,"--scale-hdr-step","--out",out])
            ref = read(prev/("lr001-"+name)/"bake.json")
            fit = read(run/name/"bake.json")
            if ([r[:2] for r in fit["camera_sequence_and_loss"]] != [r[:2] for r in ref["camera_sequence_and_loss"]]
                    or fit["frozen_fields"]!=ref["frozen_fields"] or fit["edited_sha256"]!=ref["edited_sha256"]):
                raise ValueError("Unmatched fit")
        for split in ("train","dev"):
            execute(run, run/split, ["evaluation.json"], lambda out:
                    [sys.executable,"-m","_scripts.baking_diagnosis","--split",split,"--scene",scene,
                     "--dataset",inputs["dataset"],"--edited",edited,"--baked",run/"fit/baked.ply",
                     "--teachers",old/"train64" if split=="train" else prev/"dev64",
                     "--names",prev/(split+".json"),"--out",out])
        return
    if args.stage == "lock":
        poses = read(run/"reference/pose-lock.json")
        if (poses["excluded_sha256"] != sha256(prev/"reference/transforms.json") or
                poses["original_sha256"] != inputs["geometry_cameras"] or
                poses["poses_sha256"] != sha256(run/"reference/transforms.json") or poses["strata"] != 50):
            raise ValueError("Fresh cohort identity mismatch")
        exports = {"control":old/"fit/baked.ply"}
        selected = "control"
        if scene == "kitchen":
            exports = {"control":control,"candidate":run/"fit/baked.ply"}
            a,b = [read(f/"evaluation.json") for f in (prev/"lr001-dev",run/"dev")]
            if (a["names"]!=b["names"] or a["teachers"]!=b["teachers"] or
                    [a["baked"],b["baked"]] != [sha256(f) for f in exports.values()]):
                raise ValueError("Mismatched development receipts")
            a,b = [d["means"]["baked"] for d in (a,b)]
            passed = (b["linear_mae"]<a["linear_mae"] and b["local_mae"]<=1.05*a["local_mae"]
                      and b["srgb_psnr"]>=a["srgb_psnr"]-.2)
            selected = "candidate" if passed else "control"
            decision = dict(control=a,candidate=b,passed=passed)
        else:
            angular = diag["angular"]
            m = angular["means"]
            if len(angular["points"])>=20 and m["first_order_dev_mae"]<m["fixed_dev_mae"]:
                raise ValueError("Metal pilot passed; fit a candidate before lock")
            if sha256(exports["control"]) != models["baseline"]:
                raise ValueError("Metal control differs from prior lock")
            decision = dict(pilot_points=len(angular["points"]), **m)
        freeze(run/"candidate-lock.json",dict(scene=scene,selected=selected,decision=decision,
               exports={k:dict(path=str(f),sha256=sha256(f)) for k,f in exports.items()},
               diagnosis=sha256(run/"diagnosis/residuals.json"),poses=poses["poses_sha256"],
               edited=sha256(edited),commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
        return
    lock = read(run/"candidate-lock.json")
    arms = [None] if args.stage=="teachers" else list(lock["exports"])
    for arm in arms:
        target = run/("fresh-"+arm if arm else "fresh64")
        execute(run,target,["receipt.json","evaluation.json" if arm else "teachers.json"],lambda out:
                [sys.executable,"-m","_scripts.bake_v3_validation","--run",run,"--out",out,"--edited",edited,
                 "--scenario",inputs["scenario"],*(["--arm",arm] if arm else [])])


if __name__=="__main__":
    main()
