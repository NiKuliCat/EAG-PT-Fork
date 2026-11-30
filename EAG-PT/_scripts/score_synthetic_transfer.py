"""Score the two-light published benchmark against pose-registered GT, including scene material coverage."""
import argparse
from pathlib import Path
import time
import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs,RGB,hit
from _scripts.kitchen_render_comparison import save,sha256
from _scripts.metal_studio_fit import read
from _scripts.metal_studio_score import rendered
from _scripts.score_real_scene_transfer import assess,bootstrap
from _scripts.synthetic_transfer import SCENES,VARIANTS,gt,legacy


def material_scores(scene,run,split,inputs):
    """Use existing valid native GT; store label coverage separately from RGB camera coverage."""
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_materialpass as materialpass,EmissionAwareGaussians
    from _scripts.metal_studio_fit import make_renderer
    from _scripts.real_scene_transfer import camera_set
    names=split["splits"]["test"]
    if scene=="livingroom":
        label_root=Path("_output/fourphase-livingroom-v1/principled-358")
        selected=[n for n in names if (label_root/(n+".json")).is_file()]
    else:
        label_root=Path("_output/kitchen-metallic-v1-dataset")
        selected=names
    cameras=camera_set(legacy(scene),selected)
    models={"b0":run/"b0/fit/iter400-plys/optimized-2d-gaussians_iter400.ply",
            "rgb_arm":run/"rgb_arm/fit/model.ply","rgb_lambert":run/"rgb_lambert/fit/model.ply",
            "aov_pbr":SCENES[scene]["aov"]}
    results={}
    for v,path in models.items():
        model=EmissionAwareGaussians.LoadPly(path)
        renderer=make_renderer(model)
        rows={}
        for name in selected:
            registered=split["published_to_release"]["A"][name]
            if scene=="kitchen":
                depth=inputs.exr(label_root/"Depth"/(registered+".exr"),"scalar")
                emit=inputs.exr(label_root/"Emit"/(registered+".exr"),"emitter")
                valid=hit(depth)&(emit<=1e-6)
                label=registered
            else:
                label=name
                rec=read(label_root/(name+".json"))
                for field in ("Valid","Depth","BaseColor","Roughness","Metallic"):
                    rel=f"{field}/{name}.exr"
                    if sha256(label_root/rel)!=rec["outputs"][rel]:
                        raise ValueError(f"Changed Livingroom material evidence {rel}")
                covered=inputs.exr(label_root/"Valid"/(name+".exr"),"scalar")>.5
                depth=inputs.exr(label_root/"Depth"/(name+".exr"),"scalar")
                arch=inputs.exr(legacy(scene)/"Depth-exr"/(name+".exr"),"scalar")
                emit=inputs.exr(legacy(scene)/"Emissive-exr"/(name+".exr"),"emitter")
                valid=covered&hit(depth)&(np.abs(arch-depth)<=.02)&(emit<=1e-6)
            target=[inputs.exr(label_root/k/(label+".exr"),RGB if i==0 else "scalar")
                    for i,k in enumerate(("BaseColor","Roughness","Metallic"))]
            ambiguous=0
            if scene=="kitchen":
                # This historical export lacks a material-validity plane. Match the previously
                # verified Kitchen material mask while counting visible ambiguous all-zero triples.
                supported=np.maximum(np.abs(target[0]).max(axis=-1),np.maximum(np.abs(target[1]),np.abs(target[2])))>=1e-6
                ambiguous=int((valid&~supported).sum())
                valid &= supported
            with torch.no_grad():
                prediction=materialpass(cameras[name],renderer,model)
            out=dict(pixels=int(valid.sum()),ambiguous_all_zero_pixels=ambiguous)
            for k,p,t in zip(("basecolor","roughness","metallic"),prediction,target):
                a=p.detach().cpu().numpy()
                a=a.transpose(1,2,0) if k=="basecolor" else a[0]
                if not np.isfinite(a).all():
                    raise ValueError(f"Nonfinite {v} material at {name}")
                err=np.abs(a-t)
                out[k]=float(err[valid].mean(dtype=np.float64)) if valid.any() else None
                if k=="metallic":
                    pos,neg=valid&(t>.5),valid&(t<=.5)
                    out["gt_metal_pixels"]=int(pos.sum())
                    out["gt_nonmetal_pixels"]=int(neg.sum())
                    out["metal_tp"]=int((pos&(a>.5)).sum())
                    out["metal_fp"]=int((neg&(a>.5)).sum())
                    out["metal_fn"]=int((pos&(a<=.5)).sum())
                    for zone,mask in (("metal_positive",pos),("metal_negative",neg)):
                        out[zone]=float(err[mask].sum(dtype=np.float64))
            rows[name]=out
        n=sum(r["pixels"] for r in rows.values())
        if not n:
            raise ValueError("No valid native material pixels")
        avg={k:sum(r["pixels"]*(r[k] or 0) for r in rows.values())/n for k in ("basecolor","roughness","metallic")}
        npix=sum(r["gt_metal_pixels"] for r in rows.values())
        negpix=n-npix
        avg["metal_balanced_mae"]=(sum(r["metal_positive"] for r in rows.values())/npix+
            sum(r["metal_negative"] for r in rows.values())/negpix)/2 if npix and negpix else None
        union=sum(r["metal_tp"]+r["metal_fp"]+r["metal_fn"] for r in rows.values())
        avg["metal_iou"]=sum(r["metal_tp"] for r in rows.values())/union if union else None
        results[v]=dict(aggregate=avg,pixels=n,gt_metal_pixels=npix,per_camera=rows,
                        optimized_channels=({"b0":"albedo","rgb_lambert":"BaseColor","rgb_arm":"BaseColor/Roughness/Metallic",
                                             "aov_pbr":SCENES[scene]["aov_channels"]})[v])
    return dict(labels=len(selected),evaluation_cameras=len(names),results=results,mask=(
        "Historical Kitchen nonemissive depth and nonzero joint material support; all-zero triples are ambiguous and counted per frame."
        if scene=="kitchen" else "Source Valid material AOV, nonemissive, with native-to-archived depth agreement <= 0.02."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=SCENES,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    run,scene=args.run,args.scene
    split=read(run/"split.json")
    hashes=read(run/"model-lock.json")
    inputs=Inputs()
    raw,summary,contrasts,receipts={},{},{},{}
    for spp in (64,1024):
        names=split["splits"]["test"] if spp==64 else split["representatives"]
        for v in VARIANTS:
            for light in ("A","B"):
                folder=run/v/f"spp{spp}"/light
                r=read(folder/"receipt.json")
                if r["frames"]!=names or r["spp"]!=spp:
                    raise ValueError(f"Registered evaluation differs at {folder}")
                receipts[f"{spp}/{v}/{light}"]=sha256(folder/"receipt.json")
            for name in names:
                before={}
                for light in ("A","B"):
                    folder,layer=gt(scene,light)
                    n=split["published_to_release"][light][name]
                    target=inputs.exr(folder/layer/(n+".exr"),RGB)
                    path=run/v/f"spp{spp}"/light
                    for mode in ("noisy","denoised"):
                        pred=inputs.exr(rendered(path,name,spp,mode),RGB)
                        rec=assess(pred,target,mode=="denoised")
                        delta=pred-target
                        if light=="A":
                            before[mode]=delta
                        else:
                            rec["light_delta_mae"]=float(np.abs(delta-before[mode]).mean(dtype=np.float64))
                        raw.setdefault(f"{spp}/{v}/{light}/{mode}",{})[name]=rec
        for v,baseline in (("rgb_arm","rgb_lambert"),("aov_pbr","aov_lambert"),("rgb_arm","b0")):
            for light in ("A","B"):
                for mode in ("noisy","denoised"):
                    a,b=[raw[f"{spp}/{x}/{light}/{mode}"] for x in (v,baseline)]
                    for metric in a[names[0]]:
                        contrasts[f"{spp}/{v}-{baseline}/{light}/{mode}/{metric}"]=bootstrap(
                            [a[n][metric]-b[n][metric] for n in names])
    for key,rows in raw.items():
        summary[key]={metric:float(np.mean([r[metric] for r in rows.values()])) for metric in next(iter(rows.values()))}
    from libraries.utilities import setup_torch_and_random
    setup_torch_and_random()
    mat=material_scores(scene,run,split,inputs)
    save(args.output/"per-view.json",raw)
    save(args.output/"materials.json",mat)
    save(args.output/"input-sha256.json",inputs.hashes)
    save(args.output/"results.json",dict(scene=scene,models=hashes,split_sha256=sha256(run/"split.json"),receipts=receipts,
        metrics=summary,paired_view_differences=contrasts,
        material_cameras=mat["labels"],material_metrics={k:v["aggregate"] for k,v in mat["results"].items()},
        historical_test_ids=split["historical_diagnostic_test_ids"],light_edit=SCENES[scene]["edit"],window_clip=False,
        training="342 registered L0 frames; 8 former geometry-training views reserved for development; 50 published evaluation cameras. RGB fits use the same schedule, label budget and Stage0. The AOV pair shares a supervised model. B0 uses its own historical 256-SPP optimizer and integrator."))


if __name__=="__main__":
    main()
