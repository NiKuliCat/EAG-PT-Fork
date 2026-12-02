"""Render the frozen Metal Studio L2 light-group reference at explicit poses in Blender."""
import argparse
import json
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix

sys.path.insert(0,str(Path(__file__).resolve().parent))
from create_metal_studio import LIGHTS, mix, output
from render_kitchen_source_pair import sha256, write_config, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cameras",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",type=int,nargs="+")
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    scene = bpy.context.scene
    poses = json.loads(args.cameras.read_text())
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    write_config(root/"transforms.json",poses)
    write_config(root/"source.json",dict(source_sha256=sha256(Path(bpy.data.filepath)),
        poses_sha256=sha256(args.cameras),blender=bpy.app.version_string,light="L2",
        samples=scene.cycles.samples,seed=scene.cycles.seed,light_groups={k:list(v) for k,v in LIGHTS.items()}))
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    passes = tree.nodes.new("CompositorNodeRLayers")
    parts = [mix(tree,"MULTIPLY",passes.outputs["Combined_"+g],r/s)
             for g,r,s in zip(("A","B"),LIGHTS["L2"],LIGHTS["L0"])]
    node = output(tree,root,passes,"Image",mix(tree,"ADD",*parts))
    for i in (args.frames if args.frames is not None else range(len(poses["frames"]))):
        item = poses["frames"][i]
        name = item["file_name"]
        receipt = root/(name+".json")
        image = root/"Image"/(name+".exr")
        if receipt.exists():
            if sha256(image) != json.loads(receipt.read_text())["sha256"]:
                raise ValueError(f"Corrupt published image {name}")
            continue
        scene.camera.matrix_world = Matrix(item["transform_matrix"])
        node.file_slots[0].path = name.split("-")[0]+"-"
        start = time.perf_counter()
        bpy.ops.render.render()
        write_json(receipt,dict(name=name,sha256=sha256(image),seconds=time.perf_counter()-start))
        print("DONE L2",name,flush=True)


if __name__=="__main__":
    main()
