"""Build and render the frozen Alloy Gallery controlled material comparison in Blender 4.2."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from create_metal_studio import FIELDS, box, material, output
from render_kitchen_source_pair import write_config

W,H,F=540,360,385.
LIGHTS={"A":(12.,6.),"B":(4.,18.),"C":(20.,2.)}
LEVELS=(.12,.44)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.render.engine="CYCLES"
    sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=W,H,100
    sc.cycles.samples,sc.cycles.seed,sc.cycles.max_bounces=128,1205,7
    sc.cycles.diffuse_bounces=sc.cycles.glossy_bounces=7
    sc.cycles.use_denoising=sc.cycles.use_adaptive_sampling=False
    sc.cycles.filter_width=.01
    sc.view_settings.view_transform="Standard"
    sc.world=bpy.data.worlds.new("Dark room")
    sc.world.color=(0.,0.,0.)
    vl=bpy.context.view_layer
    for field in FIELDS:
        a=vl.aovs.add()
        a.name=field
        a.type="COLOR" if field=="BaseColor" else "VALUE"
    vl.use_pass_normal=vl.use_pass_z=vl.use_pass_emit=vl.use_pass_diffuse_color=True
    matte=material("Neutral matte",(.32,.32,.32),0.,.8)
    box("Floor",(0,0,-.1),(8,8,.2),matte)
    box("Back wall",(0,2.4,1.7),(8,.12,3.4),matte)
    box("Left wall",(-3.4,0,1.7),(.12,6,3.4),matte)
    box("Display shelf",(0,0,.42),(3.05,1.1,.16),matte,.045)
    box("Shadow divider",(0,.67,.89),(.11,.32,.87),matte,.025)
    base=(.58,.39,.23)
    parts=[]
    for i,(metal,rough) in enumerate(((1.,LEVELS[0]),(0.,LEVELS[0]),(1.,LEVELS[1]),(0.,LEVELS[1]))):
        name=f"Collar {i}"
        x=(i-1.5)*.69
        bpy.ops.mesh.primitive_torus_add(major_segments=64,minor_segments=32,location=(x,0,.81),
                                        major_radius=.218,minor_radius=.082,rotation=(math.radians(77),0,0))
        obj=bpy.context.object
        obj.name=name
        obj.data.materials.append(material(name+" finish",base,metal,rough))
        for face in obj.data.polygons: face.use_smooth=True
        parts.append(dict(name=name,metallic=metal,roughness=rough,basecolor=base))
    for i,(center,dims) in enumerate((((-1.3,-.5,1.94),(.28,1.26,.035)),((1.0,.6,2.0),(1.04,.3,.035)))):
        mat=bpy.data.materials.new("Panel "+str(i));mat.use_nodes=True
        tree=mat.node_tree
        node=tree.nodes.new("ShaderNodeEmission")
        node.inputs["Strength"].default_value=LIGHTS["A"][i]
        tree.links.new(node.outputs[0],tree.nodes.get("Material Output").inputs["Surface"])
        box("Panel "+str(i),center,dims,mat)
    cam=bpy.data.objects.new("Calibrated camera",bpy.data.cameras.new("Optics"))
    sc.collection.objects.link(cam);sc.camera=cam
    cam.data.sensor_fit="HORIZONTAL"
    cam.data.angle=2*math.atan(W/(2*F))
    cam.data.clip_start=.01
    frames=[]; splits={"train":[],"dev":[],"test":[]}
    for i in range(48):
        az=math.radians(-58+116*(i%12)/11)
        radius=2.68+.13*(i//12)
        center=Vector((radius*math.sin(az),-radius*math.cos(az),.98+.28*(i//12)))
        pose=Matrix.Translation(center)@(Vector((0,0,.83))-center).to_track_quat("-Z","Y").to_matrix().to_4x4()
        name=f"{i:04d}-0001"
        frames.append(dict(file_name=name,transform_matrix=[list(r) for r in pose]))
        slot=(i+2*(i//12))%6
        splits["test" if slot==5 else "dev" if slot==2 else "train"].append(name)
    for state in LIGHTS:
        (root/state).mkdir()
        write_config(root/state/"transforms.json",dict(fx=F,fy=F,cx=W/2,cy=H/2,frames=frames))
    cam.matrix_world=Matrix(frames[0]["transform_matrix"])
    bpy.ops.wm.save_as_mainfile(filepath=str(root/"source.blend"),compress=True)
    write_config(root/"protocol.json",dict(splits=splits,lights=LIGHTS,materials=parts,scene_sha256=sha(root/"source.blend"),
        blender=bpy.app.version_string,spp=128,bounces=7,seed=1205,dimensions=[W,H],native_cycles=True,
        training="A only for single-light comparison; B available for declared dual-light comparison; C held out",
        primary="paired linear HDR MAE on true metallic pixels; dielectric controls and full-image MAE reported",
        coverage="all predeclared cameras; include diffuse room, shadows and both color-matched dielectric objects"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--action",choices=("prepare","render"),required=True)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    root=a.output.resolve()
    if a.action=="prepare":
        root.mkdir(parents=True,exist_ok=False);build(root);return
    protocol=json.loads((root/"protocol.json").read_text())
    if sha(root/"source.blend")!=protocol["scene_sha256"]: raise ValueError("Source changed")
    bpy.ops.wm.open_mainfile(filepath=str(root/"source.blend"))
    sc=bpy.context.scene
    sc.render.threads_mode="FIXED";sc.render.threads=10
    sc.render.use_persistent_data=True
    sc.use_nodes=True
    for state,energy in LIGHTS.items():
        for i,value in enumerate(energy):
            bpy.data.materials["Panel "+str(i)].node_tree.nodes.get("Emission").inputs["Strength"].default_value=value
        tree=sc.node_tree;tree.nodes.clear()
        passes=tree.nodes.new("CompositorNodeRLayers")
        fields=(*FIELDS,"Image","Depth","Normal","Emit","DiffCol") if state=="A" else ("Image",)
        nodes=[output(tree,root/state,passes,k,None) for k in fields]
        for f in json.loads((root/state/"transforms.json").read_text())["frames"]:
            name=f["file_name"]
            receipt=root/state/(name+".json")
            paths={k:root/state/k/(name+".exr") for k in fields}
            if receipt.exists():
                if json.loads(receipt.read_text())!={k:sha(v) for k,v in paths.items()}: raise ValueError(name)
                continue
            sc.camera.matrix_world=Matrix(f["transform_matrix"])
            for node in nodes: node.file_slots[0].path=name.split("-")[0]+"-"
            bpy.ops.render.render()
            write_config(receipt,{k:sha(v) for k,v in paths.items()})
            print("GALLERY",state,name,flush=True)


if __name__=="__main__":
    main()
