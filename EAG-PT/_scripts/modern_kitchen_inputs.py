"""Package strictly the Modern Kitchen A/B train and dev data used by the first round."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROLES = ("A_train", "B_train", "A_dev", "B_dev")
DIAGNOSTIC = ("0000-0184", "0016-0184")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def add_json(tar, name, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def pack(root, output):
    checksums = json.loads((root/"checksums.json").read_text(encoding="utf-8"))
    release = json.loads((root/"release.json").read_text(encoding="utf-8"))
    hashes, blobs, splits, poses = {}, {}, {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial")
    with tarfile.open(partial, "w:gz", compresslevel=1) as tar:
        def add(path, name, expected):
            digest = sha(path)
            if digest != expected:
                raise ValueError(f"Release digest mismatch: {name}")
            if digest in blobs:
                info = tarfile.TarInfo(name)
                info.type, info.linkname = tarfile.LNKTYPE, blobs[digest]
                tar.addfile(info)
            else:
                tar.add(path, arcname=name, recursive=False)
                blobs[digest] = name
            hashes[name] = digest
        for role in ROLES:
            state, split = role.split("_")
            base = root/"loaders"/role
            prefix = "loaders/"+role+"/"
            pose = json.loads((base/"transforms.json").read_text(encoding="utf-8"))
            canonical = json.loads((root/state/("transforms_"+split+".json")).read_text(encoding="utf-8"))
            if pose != canonical or pose != poses.setdefault(split, pose):
                raise ValueError("Unpaired transforms")
            names = [f["file_name"] for f in pose["frames"]]
            if len(set(names)) != {"train":32,"dev":8}[split] or names != splits.setdefault(split,names):
                raise ValueError("Split mismatch")
            add_json(tar, prefix+"transforms.json", pose)
            fields = ["Image","Normal","Depth","Emit"]
            if split=="dev":
                fields += ["BaseColor","Metallic","Roughness","Valid","DiffCol"]
            for cam in names:
                for field in fields:
                    rel = field+"/"+cam+".exr"
                    folder = state if field in ("Image","Emit") else "A"
                    add(base/rel, prefix+rel, checksums[folder+"/"+rel])
            if role=="A_train":
                add(base/"points3d.ply",prefix+"points3d.ply",release["points"]["sha256"])
                for cam in DIAGNOSTIC:
                    if cam not in names: raise ValueError("Diagnostic view is not a training camera")
                    for field in ("Metallic","Valid"):
                        rel=field+"/"+cam+".exr"
                        add(base/rel,"diagnostics/A_train/"+rel,checksums["A/"+rel])
        if set(splits["train"]) & set(splits["dev"]): raise ValueError("Overlapping splits")
        add_json(tar, "splits.json", splits)
        panels = [
            dict(name="Window softbox",group="cool",center=[-3.86,8.50,5.52],size=[2.42,.93],axes=["x","z"]),
            dict(name="Front daylight",group="cool",center=[0,-11.75,6.15],size=[6.4,4.1],axes=["x","z"]),
            dict(name="Island overhead",group="warm",center=[2.85,-2.6,9.63],size=[4.5,2.2],axes=["x","y"])]
        add_json(tar, "panels.json", dict(panels=panels,colors=dict(cool=[.83,.92,1.],warm=[1.,.84,.68]),
            strengths=dict(A=dict(cool=11,warm=10),B=dict(cool=4,warm=22))))
        add_json(tar, "ab-inputs.json", dict(files=hashes,distinct_payloads=len(blobs),
            splits=splits,source_release_sha256=sha(root/"release.json"),roles=ROLES,diagnostic_train_cameras=DIAGNOSTIC))
    partial.replace(output)
    print(json.dumps(dict(archive=output.name,sha256=sha(output),bytes=output.stat().st_size,files=len(hashes))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    args=p.parse_args()
    pack(args.dataset,args.archive)
