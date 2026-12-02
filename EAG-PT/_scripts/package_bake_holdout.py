"""Verify a same-pose replay or package registered fresh RGB from Blender for Linux."""
import argparse
import json
from pathlib import Path
import tarfile
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_kitchen_source_pair import sha256, write_config


def rgb(path):
    image = bpy.data.images.load(str(path.resolve()),check_existing=False)
    try:
        if tuple(image.size)!=(540,360):
            raise ValueError(f"Unexpected dimensions for {path}")
        data = np.empty(len(image.pixels),dtype=np.float32)
        image.pixels.foreach_get(data)
        result = data.reshape(360,540,-1)[...,:3].copy()
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite reference {path}")
        return result
    finally:
        bpy.data.images.remove(image)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("replay","package"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--archived",type=Path)
    p.add_argument("--replayed",type=Path)
    p.add_argument("--render",type=Path)
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.root
    if args.mode=="replay":
        a,b = rgb(args.archived),rgb(args.replayed)
        mae = float(np.abs(a-b).mean(dtype=np.float64))
        if mae > .001:
            raise ValueError(f"Same-pose Cycles replay linear RGB MAE={mae}")
        write_config(root/"replay-check.json",dict(frame=args.archived.stem,linear_mae=mae,
            archived_sha256=sha256(args.archived),replayed_sha256=sha256(args.replayed)))
        print("Replay MAE",mae)
        return
    poses = json.loads((root/"transforms.json").read_text())
    actual = json.loads((args.render/"transforms.json").read_text())
    if actual!=poses:
        raise ValueError("Rendered cameras differ from the preregistration")
    lock = json.loads((root/"pose-lock.json").read_text())
    if sha256(root/"transforms.json")!=lock["poses_sha256"]:
        raise ValueError("Changed pose document")
    files = {}
    for frame in poses["frames"]:
        name = frame["file_name"]
        path = args.render/"Image"/(name+".exr")
        rgb(path)
        receipt = json.loads((args.render/(name+".json")).read_text())
        files[name] = sha256(path)
        if files[name] != (receipt["sha256"] if "sha256" in receipt else receipt["outputs"]["Image/"+name+".exr"]):
            raise ValueError(f"Reference checksum differs for {name}")
    write_config(root/"gt-index.json",dict(poses_sha256=lock["poses_sha256"],source=lock["blend_sha256"],
        replay=json.loads((root/"replay-check.json").read_text()),images=files))
    archive = root/"reference-images.tar"
    with tarfile.open(archive.with_suffix(".partial"),"w") as bundle:
        bundle.add(root/"gt-index.json",arcname="gt-index.json")
        for name in files:
            bundle.add(args.render/"Image"/(name+".exr"),arcname="Image/"+name+".exr")
    archive.with_suffix(".partial").replace(archive)


if __name__=="__main__":
    main()
