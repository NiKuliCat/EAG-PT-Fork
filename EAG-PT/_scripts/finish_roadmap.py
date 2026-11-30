"""Combine the completed scene studies, then bake the registered two lights in sequence."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.roadmap_cross_scene import aggregate


def execute(cmd):
    subprocess.run([str(v) for v in cmd],check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    args = p.parse_args()
    root = args.root.resolve()
    case = lambda name:root/("benchmark-"+name)
    cross = root/"cross-scene"/"five-scene.json"
    if not cross.exists():
        execute([sys.executable,"-m","_scripts.roadmap_cross_scene","--root",root,"--out",cross.parent])
    else:
        current = aggregate(root)
        if json.loads(cross.read_text()) != current:
            raise ValueError("Published cross-scene evidence differs from current inputs")
    studio = root/"metal-studio-fit-v1"
    report64 = json.loads((studio/"score64/summary.json").read_text())
    report1024 = json.loads((studio/"score1024/summary.json").read_text())
    if not report64["lock_sha256"] == report1024["lock_sha256"] == sha256(studio/"frozen/lock.json"):
        raise ValueError("Stage 2 scores have different model locks")
    def published(scene):
        path = case(scene)
        split = path/"split.json"
        registered = json.loads(split.read_text())
        return (scene,100 if scene=="kitchen" else 110, Path("_data/Blender")/scene,
                Path(registered["edited_gt"]),split,path/"aov_pbr/edited/B/edited.ply")
    scenes = [published("kitchen")]
    if report64["decision"]["adopted"]:
        source = root/"metal-studio-v1"
        edited = studio/"frozen/arm/L2.ply"
        if sha256(edited)!=json.loads((studio/"frozen/lock.json").read_text())["models"]["arm"]["L2"]:
            raise ValueError("Metal Studio L2 edited model differs from its lock")
        scenes.append(("metal-studio",2,source/"L0",source/"L2",source/"cameras-and-lights.json",edited))
    else:
        scenes.append(published("livingroom"))
    results = {}
    for name,scenario,data,gt,split,edited in scenes:
        run = root/("baking-"+name)
        execute([sys.executable,"-m","_scripts.run_roadmap_baking","--dataset",data,"--ground-truth",gt,
                 "--manifest",split,"--edited",edited,"--run",run,"--cross-scene",cross,
                 "--transport",root/"kitchen-hdr/freeze.json","--scenario",scenario])
        results[name] = {"path":str(run/"result.json"),"sha256":sha256(run/"result.json")}
    save(root/"completed.json",{"independent_scene_material":report64["decision"],"cross_scene_sha256":sha256(cross),
                                 "fixed_lights":results})


if __name__ == "__main__":
    main()
