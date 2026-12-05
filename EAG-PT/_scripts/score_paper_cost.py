"""Audit existing relighting evidence and measure quality versus warmed render cost."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from _scripts.diagnose_kitchen_relighting import Inputs, RGB, hit
from _scripts.kitchen_render_comparison import sha256, save
from _scripts.metal_studio_score import rendered
from _scripts.real_scene_transfer import dataset
from _scripts.run_baking_quality import read
from _scripts.score_real_scene_transfer import bootstrap, assess
from _scripts.score_window_edit import srgb
from _scripts.synthetic_transfer import gt

ARMS=("b0","rgb_lambert","rgb_arm","rgb_arm_rr")
LUMA=np.array([.2126,.7152,.0722])


def target(cam,scene,old,split,inp):
    if scene=="lectureroom":
        return inp.exr(dataset(old/"real-data",scene,"C")/"Radiance-exr"/(cam+".exr"),RGB),{}
    folder,layer=gt(scene,"B")
    name=split["published_to_release"]["B"][cam]+".exr"
    rgb=inp.exr(folder/layer/name,RGB)
    if scene!="kitchen": return rgb,{}
    root=Path("_output/kitchen-metallic-v1-dataset")
    original=split["published_to_release"]["A"][cam]+".exr"
    metal=inp.exr(root/"Metallic"/original,"scalar")
    d0=inp.exr(root/"Depth"/original,"scalar"); d1=inp.exr(folder/"Depth"/name,"scalar")
    valid=hit(d0)&hit(d1)&(np.abs(d0-d1)<=.02)&(inp.exr(folder/"Emit"/name,"emitter")<=1e-6)
    mask=valid&(metal>.5)
    if not mask.any(): return rgb,{"metal":mask,"metal_highlight":mask}
    lum=rgb@LUMA
    return rgb,{"metal":mask,"metal_highlight":mask&(lum>=np.quantile(lum[mask],.9))}


def regions(a,b,masks):
    err=np.abs(a-b).mean(-1)
    return {k:dict(pixels=int(m.sum()),error_sum=float(err[m].sum(dtype=np.float64)),
                   luma_bias_sum=float((a[m]-b[m]).sum(axis=0,dtype=np.float64)@LUMA)) for k,m in masks.items()}


def pooled(rows):
    keys=next(iter(rows.values())).keys()
    result={}
    for k in keys:
        n=sum(x[k]["pixels"] for x in rows.values())
        result[k]=dict(pixels=n,mae=sum(x[k]["error_sum"] for x in rows.values())/n if n else None,
                       luma_bias=sum(x[k]["luma_bias_sum"] for x in rows.values())/n if n else None)
    return result


def means(rows,fields):
    return {k:float(np.mean([v[k] for v in rows.values()])) for k in fields}


def kitchen_metal_review(old, coverage, out):
    """Select representative metal crops using only reference coverage, before reading any predictions."""
    base = old / "benchmark-kitchen"
    split = read(base / "split.json")
    ranked = sorted((row["metal"]["pixels"], name) for name, row in coverage.items() if row["metal"]["pixels"])
    if len(ranked) < 3:
        raise ValueError("At least three metal-positive cameras required")
    quantiles = (.25, .50, .75)
    labels = ("GT / crop", "GT metal / highlight", "GT", "Official B0", "RGB Lambert", "RGB PBR", "AOV Lambert", "AOV PBR")
    methods = ("b0", "rgb_lambert", "rgb_arm", "aov_lambert", "aov_pbr")
    width, height = 240, 168
    canvas = Image.new("RGB", (width * len(labels), (height+48) * len(quantiles)))
    draw = ImageDraw.Draw(canvas)
    inputs = Inputs()
    metadata = {}
    for index, q in enumerate(quantiles):
        count, name = ranked[round(q*(len(ranked)-1))]
        ref, masks = target(name, "kitchen", old, split, inputs)
        mask = masks["metal"]
        if int(mask.sum()) != count:
            raise ValueError(f"Reference coverage mismatch for {name}")
        # Highest support in a fixed-size crop. Tuple ordering resolves ties by upper-left position.
        support, y, x = min((-int(mask[y:y+112, x:x+160].sum()), y, x)
                            for y in range(0, mask.shape[0]-111, 8) for x in range(0, mask.shape[1]-159, 8))
        crop = np.s_[y:y+112, x:x+160]
        if support >= 0:
            raise ValueError(f"Empty metal crop for {name}")
        metal = mask[crop]
        highlight = masks["metal_highlight"][crop]
        def display(a):
            return Image.fromarray(np.rint(255*srgb(a)).astype(np.uint8))
        overview = display(ref)
        ImageDraw.Draw(overview).rectangle((x,y,x+159,y+111), outline="yellow", width=3)
        key = np.zeros((*metal.shape,3), dtype=np.uint8)
        key[metal] = (232,232,232)
        key[highlight] = (255,158,45)
        tiles = [overview, Image.fromarray(key), display(ref[crop])]
        details = [name, f"{-support} metal px", "linear GT"]
        values = {}
        for arm in methods:
            pred = inputs.exr(rendered(base/arm/"spp64"/"B", name, 64, "denoised"), RGB)[crop]
            values[arm] = float(np.abs(pred[metal]-ref[crop][metal]).mean(dtype=np.float64))
            tiles.append(display(pred))
            details.append(f"metal MAE {values[arm]:.4f}")
        y0 = index*(height+48)
        for j, (label, tile, detail) in enumerate(zip(labels, tiles, details)):
            x0 = width*j
            draw.text((x0+4,y0+4),label,fill="white")
            if j == 0:
                tile.thumbnail((width,height))
            else:
                tile = tile.resize((width,height), Image.Resampling.NEAREST)
            canvas.paste(tile,(x0,y0+24))
            draw.text((x0+4,y0+height+28),detail,fill="white")
        metadata[name] = dict(coverage_quantile=q,full_metal_pixels=count,xywh=[x,y,160,112],
                              crop_metal_pixels=-support,crop_highlight_pixels=int(highlight.sum()),linear_mae=values)
    canvas.save(out/"kitchen-metal.webp",quality=95)
    save(out/"crops.json", dict(cameras=metadata,inputs=inputs.hashes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("baseline","run","output"): p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--metal-review-only",action="store_true")
    args=p.parse_args()
    old,run,out=args.baseline.resolve(),args.run.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if args.metal_review_only:
        coverage=read(run/"report/kitchen-regions.json")["64/b0/B/denoised"]
        kitchen_metal_review(old,coverage,out)
        return
    if sha256(old/"cross-scene/five-scene.json")!="db219d711f2fa2bf77f79813e736b48e02ee5888eee94459d81663309ade1ab5":
        raise ValueError("Historical benchmark identity")
    history,raw,hist_masks,curves,pairs,targets={},{},{},{},{},{}
    all_hashes={}
    for scene in ("kitchen","livingroom","lectureroom","classroom","conference"):
        real=scene not in ("kitchen","livingroom")
        base=old/("benchmark-"+scene)
        split=None if real else read(base/"split.json")
        base=base/"A" if real else base
        light="C" if scene=="lectureroom" else "A" if real else "B"
        published=read(base/"scores/per-view.json")
        summary=read(base/"scores/results.json")
        inp=Inputs()
        history[scene]={"type":"relit" if light!="A" else "original only","light":light,
                       "source_sha256":sha256(base/"scores/results.json"),"views":{},"means":{}}
        for spp in (64,1024):
            arms=ARMS[:3] if real else (*ARMS[:3],"aov_lambert","aov_pbr")
            for arm in arms:
                key=f"{spp}/{arm}/{light}/denoised"
                frames=published[key]
                path=base/arm/f"spp{spp}"/light
                receipt=path/"receipt.json"
                ref=str(path) if real else f"{spp}/{arm}/{light}"
                if sha256(receipt)!=summary["receipts"][ref] or set(frames)!=set(read(receipt)["frames"]):
                    raise ValueError(f"Unbound receipt {key}")
                hist=history[scene]
                hist["views"][key]=frames
                hist["means"][key]=means(frames,next(iter(frames.values())).keys())
                for m,val in hist["means"][key].items():
                    if abs(val-summary["metrics"][key][m])>1e-8: raise ValueError(f"Mismatch {key}/{m}")
                if scene=="kitchen":
                    rows={}
                    for name in frames:
                        b,masks=target(name,scene,old,split,inp)
                        a=inp.exr(rendered(path,name,spp,"denoised"),RGB)
                        rows[name]=regions(a,b,masks)
                        pa=base/arm/f"spp{spp}"/"A"
                        orig,layer=gt(scene,"A")
                        b0=inp.exr(orig/layer/(split["published_to_release"]["A"][name]+".exr"),RGB)
                        a0=inp.exr(rendered(pa,name,spp,"denoised"),RGB)
                        delta_regions=regions(a-a0,b-b0,masks)
                        rows[name].update({"light_delta_"+k:v for k,v in delta_regions.items()})
                    hist_masks[key]=rows
                    hist["means"][key]["regions"]=pooled(rows)
        if scene=="kitchen":
            for pair in (("rgb_arm","rgb_lambert"),("rgb_arm","b0"),("aov_pbr","aov_lambert")):
                curves_by_arm=[hist_masks[f"64/{a}/B/denoised"] for a in pair]
                left,right=curves_by_arm
                for region in ("metal","metal_highlight","light_delta_metal"):
                    names=list(left)
                    weights=np.array([left[n][region]["pixels"] for n in names],dtype=float)
                    diff=np.array([left[n][region]["error_sum"]-right[n][region]["error_sum"] for n in names])
                    ix=np.random.default_rng(1205).integers(len(names),size=(5000,len(names)))
                    denominator=weights[ix].sum(1)
                    valid=denominator>0
                    ci=np.percentile(diff[ix].sum(1)[valid]/denominator[valid],[2.5,97.5]).tolist() if valid.any() else None
                    history[scene].setdefault("metal_pairs",{})["/".join((*pair,region))]=dict(
                        delta=float(diff.sum()/weights.sum()) if weights.sum() else None,ci95=ci,
                        support=int(weights.sum()),views=int((weights>0).sum()))
        if scene in ("classroom","conference"): continue
        curves[scene],raw[scene],pairs[scene],targets[scene]={},{},{},{}
        reference_names=None
        for arm in ARMS:
            folder=run/scene/arm
            receipt=read(folder/"timing.json")
            if reference_names is None: reference_names=receipt["names"]
            if receipt["names"]!=reference_names: raise ValueError("Unpaired subset")
            if len(receipt["rows"])!=24: raise ValueError("Missing repeat")
            for spp in (4,16,64):
                rows={}
                for n in reference_names:
                    b,m=target(n,scene,old,split,inp)
                    a=inp.exr(rendered(folder,n,spp,"denoised"),RGB)
                    noisy=inp.exr(rendered(folder,n,spp,"noisy"),RGB)
                    t=[r["seconds"] for r in receipt["rows"] if r["name"]==n and r["spp"]==spp]
                    if len(t)!=2 or min(t)<=0: raise ValueError("Missing times")
                    rows[n]=dict(**assess(a,b,True),noisy_mae=float(np.abs(noisy-b).mean(dtype=np.float64)),
                                 regions=regions(a,b,m),raw_seconds=t,seconds=float(np.median(t)))
                k=f"{arm}/{spp}"
                raw[scene][k]=rows
                curves[scene][k]=dict(**means(rows,("seconds","linear_mae","psnr","lpips","hdr_flip","noisy_mae")),
                                       regions=pooled({n:r["regions"] for n,r in rows.items()}))
                if spp==64 and arm in ARMS[:3]:
                    original=published[f"64/{arm}/{light}/denoised"]
                    curves[scene][k]["max_abs_archived_mae_difference"]=max(abs(rows[n]["linear_mae"]-original[n]["linear_mae"]) for n in rows)
        for arm,control in (("rgb_arm","rgb_lambert"),("rgb_arm","b0"),("rgb_arm_rr","rgb_arm")):
            for spp in (4,16,64):
                a,b=[raw[scene][f"{k}/{spp}"] for k in (arm,control)]
                pairs[scene][f"{arm}-{control}/{spp}"]={m:bootstrap([a[n][m]-b[n][m] for n in a])
                                                        for m in ("seconds","linear_mae","psnr")}
        for basearm in ARMS[:3]:
            target_row=curves[scene][basearm+"/64"]
            choices={}
            for arm in ARMS:
                eligible=[(r["seconds"],k) for k,r in curves[scene].items() if k.split("/")[0]==arm
                          and r["linear_mae"]<=target_row["linear_mae"]]
                best=min(eligible) if eligible else None
                choices[arm]=dict(point=best[1],speedup=target_row["seconds"]/best[0]) if best else None
            targets[scene][basearm]=dict(target=target_row["linear_mae"],choices=choices)
        # Pick by fixed camera index, before considering quality.
        n=reference_names[1]
        b,_=target(n,scene,old,split,inp)
        pics=[b,*[inp.exr(rendered(run/scene/a,n,64,"denoised"),RGB) for a in ARMS]]
        canvas=Image.new("RGB",(360*len(pics),264)); draw=ImageDraw.Draw(canvas)
        for j,(pic,label) in enumerate(zip(pics,("GT",*ARMS))):
            thumb=Image.fromarray(np.uint8(np.rint(srgb(pic)*255)))
            thumb.thumbnail((360,240))
            canvas.paste(thumb,(j*360,24))
            draw.text((j*360+3,4),f"{scene} {n} {label}",fill="white")
        canvas.save(out/(scene+".webp"),quality=91)
        all_hashes[scene]=inp.hashes
        if scene=="kitchen":
            kitchen_metal_review(old,hist_masks["64/b0/B/denoised"],out)
    save(out/"input-sha256.json",all_hashes)
    save(out/"metal-pairs.json",history["kitchen"]["metal_pairs"])
    save(out/"existing-per-view.json",history)
    save(out/"kitchen-regions.json",hist_masks)
    save(out/"timed-per-view.json",raw)
    save(out/"results.json",dict(curves=curves,paired=pairs,targets=targets,
         history={s:h["means"] for s,h in history.items()},protocol=sha256(run/"protocol.json")))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,(scene,table) in zip(axs,curves.items()):
        for arm in ARMS:
            points=[table[f"{arm}/{s}"] for s in (4,16,64)]
            ax.plot([x["seconds"] for x in points],[x["linear_mae"] for x in points],marker="o",label=arm)
        ax.set(xlabel="Seconds / denoised frame",ylabel="Linear HDR MAE (lower is better)",title=scene)
        ax.grid(alpha=.25)
    axs[-1].legend(fontsize=8)
    fig.savefig(out/"quality-time.png",dpi=150)


if __name__=="__main__":
    main()
