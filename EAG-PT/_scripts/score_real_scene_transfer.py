"""Re-score registered real-capture HDR EXRs in their published exposure."""
import argparse
from pathlib import Path

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.inspect_real_capture import photo_alignment
from _scripts.metal_studio_fit import read
from _scripts.metal_studio_score import rendered
from _scripts.real_scene_transfer import dataset, SPLITS
from _scripts.score_window_edit import perceptual_scores, psnr, srgb


def assess(prediction, target, perceptual):
    mask=np.ones(target.shape[:2],dtype=bool)
    result={"linear_mae":float(np.abs(prediction-target).mean(dtype=np.float64)),
            "psnr":psnr((srgb(prediction)-srgb(target))**2,mask)}
    if perceptual:
        result.update(perceptual_scores(prediction,target))
    return result


def bootstrap(deltas):
    d=np.asarray(deltas,dtype=np.float64)
    indices=np.random.default_rng(0).integers(len(d),size=(2000,len(d)))
    return {"mean":float(d.mean()),"ci95":np.quantile(d[indices].mean(1),[.025,.975]).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","run","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scene",choices=("classroom","conference","lectureroom"),required=True)
    p.add_argument("--condition",choices=("A","AB"),required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config=read(SPLITS/(args.scene+".json"))
    lights=("A","B","C") if args.scene=="lectureroom" else ("A",)
    base=args.run/args.condition
    variants=(["b0"] if args.condition=="A" else [])+["rgb_lambert","rgb_arm"]
    lock=read(base/"model-lock.json")
    inp=Inputs()
    summaries, raw, contrasts, trace, photo={}, {}, {}, {}, {}
    for spp in (64,1024):
        names=config["splits"]["test"] if spp==64 else config["representatives"]
        for v in variants:
            for light in lights:
                folder=base/v/f"spp{spp}"/light
                info=read(folder/"receipt.json")
                if list(info["frames"])!=names or info["spp"]!=spp:
                    raise ValueError(f"Unexpected frame order or SPP in {folder}")
                trace[str(folder)] = sha256(folder/"receipt.json")
            for name in names:
                original_residual={}
                for light in lights:
                    gt=inp.exr(dataset(args.root,args.scene,light)/"Radiance-exr"/(name+".exr"),RGB)
                    if light=="A":
                        original_gt=gt
                    elif f"{name}/{light}" not in photo:
                        photo[f"{name}/{light}"]=photo_alignment(original_gt,gt)
                    folder=base/v/f"spp{spp}"/light
                    for mode in ("noisy","denoised"):
                        pred=inp.exr(rendered(folder,name,spp,mode),RGB)
                        data=assess(pred,gt,mode=="denoised")
                        if light=="A":
                            original_residual[mode]=pred-gt
                        else:
                            data["light_delta_mae"]=float(np.abs((pred-gt)-original_residual[mode]).mean(dtype=np.float64))
                        raw.setdefault(f"{spp}/{v}/{light}/{mode}",{})[name]=data
        for light in lights:
            for mode in ("noisy","denoised"):
                paired=[raw[f"{spp}/{v}/{light}/{mode}"] for v in ("rgb_arm","rgb_lambert")]
                for metric in paired[0][names[0]]:
                    d=[paired[0][name][metric]-paired[1][name][metric] for name in names]
                    contrasts[f"{spp}/{light}/{mode}/{metric}"]=bootstrap(d)
    for key,rows in raw.items():
        summaries[key]={m:float(np.mean([r[m] for r in rows.values()])) for m in next(iter(rows.values()))}
    cross_condition={}
    if args.condition=="AB":
        single_path=args.run/"A/scores/per-view.json"
        single=read(single_path)
        for key,rows in raw.items():
            prior=single[key]
            if set(prior)!=set(rows):
                raise ValueError(f"Single- and dual-light holdout identities differ in {key}")
            cross_condition[key]={m:bootstrap([r[m]-prior[n][m] for n,r in rows.items()])
                                  for m in next(iter(rows.values()))}
        trace[str(single_path)]=sha256(single_path)
    save(args.output/"per-view.json",raw)
    save(args.output/"input-sha256.json",inp.hashes)
    save(args.output/"results.json",{"scene":args.scene,"training":args.condition,"material_gt":False,
        "relight_gt":len(lights)>1,"exposure":"as-captured linear EXR, no evaluation exposure fit",
        "models":lock["models"],"receipts":trace,"metrics":summaries,"pbr_minus_lambert":contrasts,
        "dual_minus_single":cross_condition,"capture_edge_alignment":photo})


if __name__=="__main__":
    main()
