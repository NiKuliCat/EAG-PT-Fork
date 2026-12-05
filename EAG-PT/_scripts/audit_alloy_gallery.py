"""Decode native GT and verify labeled surfaces against independent center rays before release."""
import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix,Vector
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from create_alloy_gallery import F,H,W,sha
from render_kitchen_source_pair import write_config


def image(path):
    im=bpy.data.images.load(str(path),check_existing=False)
    try:
        im.colorspace_settings.name="Non-Color"
        if tuple(im.size)!=(W,H): raise ValueError(str(path))
        a=np.empty(len(im.pixels),dtype="f4")
        im.pixels.foreach_get(a)
        a=a.reshape(H,W,-1)[::-1,:,:3].copy()
        if not np.isfinite(a).all(): raise ValueError(str(path))
        return a
    finally:
        bpy.data.images.remove(im)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    root=args.output.resolve()
    protocol=json.loads((root/"protocol.json").read_text())
    groups=protocol["splits"]
    doc=json.loads((root/"A/transforms.json").read_text())
    if (list(map(len,[groups[k] for k in ("train","dev","test")]))!=[32,8,8] or
        len({x for v in groups.values() for x in v})!=48 or sha(root/"source.blend")!=protocol["scene_sha256"]):
        raise ValueError("Invalid split or scene")
    bpy.ops.wm.open_mainfile(filepath=str(root/"source.blend"))
    sc=bpy.context.scene; graph=bpy.context.evaluated_depsgraph_get()
    rows,cloud,audits={},[],[]
    example=groups["dev"][0]
    frames=doc["frames"]
    if any(json.loads((root/k/"transforms.json").read_text())!=doc for k in ("B","C")): raise ValueError("Pose mismatch")
    preview=[]
    for f in frames:
        n=f["file_name"]
        pose=np.array(f["transform_matrix"])
        gt={}
        for state in ("A","B","C"):
            hashes=json.loads((root/state/(n+".json")).read_text())
            fields=("Image","Depth","Normal","Emit","DiffCol","BaseColor","Metallic","Roughness","Valid") if state=="A" else ("Image",)
            if set(hashes)!=set(fields): raise ValueError("Missing field")
            for field in fields:
                path=root/state/field/(n+".exr")
                if sha(path)!=hashes[field]: raise ValueError(str(path))
                rgb=image(path)
                gt[(state,field)]=rgb if field in ("Image","BaseColor","Emit") else rgb[...,0]
        valid=gt["A","Valid"]>.99
        metal=gt["A","Metallic"]
        rough=gt["A","Roughness"]
        coverage={f"{m}/{r}":int((valid&(np.abs(metal-m)<.01)&(np.abs(rough-r)<.015)).sum())
                  for m in (0,1) for r in (.12,.44)}
        if min(coverage.values())<8: raise ValueError(f"Object coverage {n} {coverage}")
        rows[n]=dict(coverage=coverage,emitter_pixels=int((gt["A","Emit"].max(-1)>.1).sum()),
                     mean_light_change=float(np.abs(gt["C","Image"]-gt["A","Image"]).mean()))
        depth=gt["A","Depth"]
        if n in groups["dev"]:
            hits=agree=0; depth_errors=[]
            for y in range(12,H-12,18):
                for x in range(12,W-12,18):
                    direction=pose[:3,:3]@[(x+.5-W/2)/F,(H/2-y-.5)/F,-1]
                    hit,loc,_,_,obj,_=sc.ray_cast(graph,Vector(pose[:3,3]),Vector(direction).normalized())
                    if not hit or not obj.name.startswith("Collar "): continue
                    props=protocol["materials"][int(obj.name.split()[-1])]
                    hits+=1
                    agree+=int(abs(metal[y,x]-props["metallic"])<.02 and abs(rough[y,x]-props["roughness"])<.02)
                    depth_errors.append(abs(depth[y,x]+((np.array(loc)-pose[:3,3])@pose[:3,2])))
            if not hits or agree/hits<.9 or np.median(depth_errors)>.025: raise ValueError(f"Ray audit {n} {hits} {agree} {np.median(depth_errors)}")
            audits.append(dict(name=n,hits=hits,agreed=agree,median_depth_error=float(np.median(depth_errors))))
        if n in groups["train"]:
            ys,xs=np.where((depth>0)&(depth<20))
            idx=np.random.default_rng(1205+int(n[:4])).choice(len(xs),6250,replace=False)
            y,x=ys[idx],xs[idx];z=depth[y,x]
            xyz=np.stack(((x+.5-W/2)/F*z,(H/2-y-.5)/F*z,-z),axis=-1)@pose[:3,:3].T+pose[:3,3]
            c=np.clip(gt["A","Image"][y,x],0,1)
            cloud_part=np.empty(len(z),dtype=[("xyz","<f4",3),("rgb","u1",3)])
            cloud_part["xyz"]=xyz
            cloud_part["rgb"]=np.rint(255*np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055))
            cloud.append(cloud_part)
        if n==example:
            preview=[gt["A","Image"],gt["B","Image"],gt["C","Image"],np.stack((metal,rough,valid*.3),-1)]
    data=np.concatenate(cloud)
    path=root/"A/points3d.ply"
    header=f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    with path.with_suffix(".partial").open("wb") as f:
        f.write(header.encode("ascii"));data.tofile(f)
    path.with_suffix(".partial").replace(path)
    # A/B/C and material channels on one predeclared development view.
    pix=np.concatenate([np.clip(x/(1+np.maximum(x,0)),0,1) for x in preview],axis=1)
    im=bpy.data.images.new("Gallery development",W*4,H,alpha=True,float_buffer=True)
    im.pixels.foreach_set(np.concatenate((pix,np.ones((*pix.shape[:2],1),dtype="f4")),axis=-1)[::-1].astype("f4").ravel())
    im.filepath_raw=str(root/"development.png");im.file_format="PNG";im.save()
    write_config(root/"release.json",dict(views=48,images=144,exr=48*11,protocol=sha(root/"protocol.json"),
        split_sizes={k:len(v) for k,v in groups.items()},point_cloud=dict(count=len(data),sha256=sha(path),input="32 A training RGBD frames"),
        development_center_ray_checks=audits,coverage=rows,preview_camera=example))
    print("GALLERY RELEASE",len(rows),len(data))


if __name__=="__main__": main()
