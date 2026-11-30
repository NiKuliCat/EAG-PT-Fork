"""Isolate train-fitted L0 incident-cache gain from frozen materials and multi-bounce transport."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from _scripts.fit_pbr_cache import fit
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import PROTOCOL, make_renderer, read
from _scripts.metal_studio_eval import locked

CACHE_PROTOCOL = PROTOCOL.with_name("metal-studio-cache-protocol.json")


def aggregate(rows):
    names=list(rows)
    samples=np.array([rows[n]["channels"] for n in names])
    draws=np.random.default_rng(0).integers(len(names),size=(2000,len(names)))
    result={}
    for key in ("linear","pq"):
        off,on=[np.array([rows[n][mode][key] for n in names]) for mode in ("off","on")]
        d=on-off
        pool=lambda a:float(np.average(a,weights=samples))
        dist=(d*samples)[draws].sum(1)/samples[draws].sum(1)
        result[key]={"off":pool(off),"on":pool(on),"delta":pool(d),"relative_delta":pool(d)/pool(off) if pool(off) else None,
                     "on_minus_off_ci95":np.quantile(dist,[.025,.975]).tolist(),
                     "worst":sorted(names,key=lambda n:rows[n]["on"][key]-rows[n]["off"][key],reverse=True)[:5]}
    return result


def main():
    import torch
    from libraries.classes import EmissionAwareGaussians, EAGNvsDataset, Differentiable_EAG_OptiX_singlebounce
    from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IO
    from libraries.pbr_cache_calibration import calibrated_radiance, load_cache_gain
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset","run","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    info=locked(args.dataset,args.run)
    cfg=read(CACHE_PROTOCOL)
    if sha256(CACHE_PROTOCOL)!=info["cache_protocol_sha256"]:
        raise ValueError("Single-bounce protocol changed after model lock")
    key="arm" if info["metal_promoted"] else "ar"
    model_path=args.run/"frozen"/key/"L0.ply"
    model_hash=info["models"][key]["L0"]
    if sha256(model_path)!=model_hash:
        raise ValueError("Changed input PLY before cache fitting")
    args.output.mkdir(parents=True,exist_ok=False)
    data=args.dataset/"L0"
    calibration=fit(SimpleNamespace(dataset=data,initial=model_path,views=cfg["fit"]["views"],spp=cfg["fit"]["spp"],
                                    seed=cfg["fit"]["seed"],camera_split=args.dataset/"cameras-and-lights.json"))
    names=info["test"]
    if len(names)!=cfg["test"]["views"] or set(calibration["train_frames"])&set(names):
        raise ValueError("Calibration and test splits overlap or are incomplete")
    gain_path=args.output/"fit.json"
    save(gain_path,calibration)
    gain=load_cache_gain(gain_path)
    model=EmissionAwareGaussians.LoadPly(model_path)
    renderer=make_renderer(model)
    input_config=SimpleNamespace(PBR_ENABLED=True,DATASET_IS_SYNTHETIC=True,NVS_DATASET_PATH=data,
                                 DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    rows={}
    with torch.no_grad():
        for start in range(0,len(names),8):
            cams=EAGNvsDataset.LoadBlenderTransformsJson(input_config,data/"transforms.json",frame_names=names[start:start+8])
            for cam in cams:
                target=cam.gt_image_radiance_rgb_linear_premultiplied[:3].cuda().flatten(1).T
                depth=cam.gt_image_depth[0].cuda().flatten()
                emission=cam.gt_image_emission_rgb[:3].cuda().abs().amax(0).flatten()
                mask=depth.isfinite()&(depth>0)&(emission<=1e-6)&target.isfinite().all(1)
                if not mask.any():
                    raise ValueError(f"Empty single-bounce score support for {cam.name}")
                raw,_=Differentiable_EAG_OptiX_singlebounce(cam,cfg["test"]["spp"],renderer,model,fixed_proposal=True)
                calibrated=calibrated_radiance(cam,renderer,model,raw,gain)
                rows[cam.name]={"channels":int(mask.sum())*3,"input_sha256":{
                    k:sha256(data/k/(cam.name+".exr")) for k in ("Image","Depth","Emit")}}
                gt=target[mask]
                gt_pq=UTILITIES_COLOUR.LinearToPq(gt)
                for mode,value in (("off",raw),("on",calibrated)):
                    if not value.isfinite().all():
                        raise ValueError(f"Nonfinite single-bounce RGB for {cam.name}/{mode}")
                    selected=value[mask]
                    rows[cam.name][mode]={"linear":(selected-gt).abs().double().mean().item(),
                        "pq":(UTILITIES_COLOUR.LinearToPq(selected)-gt_pq).abs().double().mean().item()}
                    image=value.T.reshape(3,cam.image_height,cam.image_width)
                    UTILITIES_IO.SaveExrImage(image,args.output/mode/(cam.name+".exr"))
    if set(rows)!=set(names) or sha256(model_path)!=model_hash:
        raise ValueError("Incomplete held-out sample or modified frozen PLY")
    save(args.output/"frames.json",rows)
    audit=read(args.dataset/"aov-audit.json")
    save(args.output/"summary.json",{"checkpoint":key,"checkpoint_sha256":model_hash,"gain":gain,
         "train":calibration["train_frames"],"fit_sha256":sha256(gain_path),"test":names,"metrics":aggregate(rows),
         "test_rows_sha256":sha256(args.output/"frames.json"),"lock_sha256":sha256(args.run/"frozen/lock.json"),
         "cache_protocol_sha256":sha256(CACHE_PROTOCOL),"data_release_sha256":sha256(args.dataset/"aov-audit.json"),
         "cycles_reference":{"independent_native_rerender_vs_light_group":audit["native_light_checks"],
                             "max_abs_L0_minus_0.25L1_minus_0.5L2":audit["group_reconstruction_max_abs"]}})


if __name__=="__main__":
    main()
