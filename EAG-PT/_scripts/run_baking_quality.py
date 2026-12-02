"""Run the paired train/development bake investigation in an isolated directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.run_metal_studio import execute, frozen_transport
from libraries.camera_splits import load_camera_split


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Changed experiment input: {path}")
    else:
        save(path,value)


def run_scene(old, root, scene, phase):
    previous = old/("baking-"+scene)
    result = read(previous/"result.json")
    if sha256(previous/"result.json") != read(old/"completed.json")["fixed_lights"][scene]["sha256"]:
        raise ValueError("Invalid original result")
    dataset = Path(result["inputs"]["dataset"])
    edited, original = previous/"train64/edited.ply", previous/"fit/baked.ply"
    manifest = old/("benchmark-kitchen/split.json" if scene=="kitchen" else "metal-studio-v1/cameras-and-lights.json")
    if [sha256(p) for p in (edited,original,manifest,dataset/"transforms.json")] != [
            result["inputs"]["edited_model"],result["baked_sha256"],result["inputs"]["split"],
            result["inputs"]["geometry_cameras"]]:
        raise ValueError("Baseline model or cameras changed")
    run = root/scene
    run.mkdir(exist_ok=True)
    train,dev = load_camera_split(manifest,dataset/"transforms.json","dev")
    ordered = sorted(train)
    sampled = [ordered[round(i*(len(ordered)-1)/15)] for i in range(16)]
    dev_sample = read(manifest).get("smoke_dev",dev)
    if not set(dev_sample) <= set(dev) or len(set(dev_sample)) != (8 if scene=="kitchen" else 10):
        raise ValueError("Unexpected development identities")
    freeze(run/"train.json",sampled)
    freeze(run/"dev.json",dev_sample)
    freeze(run/"inputs.json",dict(baseline=sha256(previous/"result.json"),train=sha256(run/"train.json"),
        dev=sha256(run/"dev.json"),holdout_poses_sha256={
            "kitchen":"7753ccdd80c79ea746f832426308625189f6a4b02788d8b9b0ec67569576ee4d",
            "metal-studio":"74828b25ad57a28fe4abc24ac52473094bfe409fbb9918a09bdd08dc8467c34d"}[scene]))
    bake = [sys.executable,"-m","_scripts.roadmap_bake"]
    flags = ["--dataset",dataset,"--edited",edited,"--manifest",manifest,"--scenario",result["inputs"]["scenario"]]
    if phase=="baseline":
        execute(run,run/"dev64",["teachers.json","receipt.json"],lambda out:
            bake+["teacher",*flags,"--subset","dev","--dev-names",run/"dev.json","--out",out])
        model = original
    else:
        if not (run/"baseline-dev/evaluation.json").is_file():
            raise ValueError("Diagnose the baseline before choosing a candidate")
        for label,subset,teachers in [("smoke","smoke","pilot64"),("fit","train","train64")]:
            execute(run,run/(phase+"-"+label),["bake.json","baked.ply","receipt.json"],lambda out:
                bake+["fit",*flags,"--subset",subset,"--teachers",previous/teachers,"--lr",.001,"--out",out])
        model = run/(phase+"-fit")/"baked.ply"
        control = read(previous/"fit/bake.json")["camera_sequence_and_loss"]
        candidate = read(run/(phase+"-fit")/"bake.json")["camera_sequence_and_loss"]
        if [r[:2] for r in candidate] != [r[:2] for r in control]:
            raise ValueError("Unpaired camera sequence")
    for split,teachers in [("train",previous/"train64"),("dev",run/"dev64")]:
        execute(run,run/(phase+"-"+split),["evaluation.json"],lambda out:
            [sys.executable,"-m","_scripts.baking_diagnosis","--split",split,"--scene",scene,"--dataset",dataset,
             "--edited",edited,"--baked",model,"--teachers",teachers,"--names",run/(split+".json"),"--out",out])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scene",nargs="+",choices=("kitchen","metal-studio"),required=True)
    p.add_argument("--phase",choices=("baseline","lr001"),required=True)
    args = p.parse_args()
    old,root = args.baseline.resolve(),args.run.resolve()
    if root.is_relative_to(old) or old.is_relative_to(root):
        raise ValueError("Use a separate experiment root")
    if sha256(old/"completed.json") != "e2d3bf53d8ab07eac41bde949c28155ffa069937ada477444fd808e292a48179":
        raise ValueError("Previous roadmap completion fingerprint differs")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen_transport(root,old/"kitchen-hdr/freeze.json")
        os.environ["EAG_PT_PATH_SEED"] = "0"
        for scene in args.scene:
            run_scene(old,root,scene,args.phase)


if __name__ == "__main__":
    main()
