"""Matched RGB-only material transfer to the three real scenes in the published EAG-PT data."""
import argparse
from copy import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256


SPLITS = Path(__file__).resolve().parents[1]/"_docs"/"roadmap-real-splits"
LIGHTS = {"A":"", "B":"-relighted-B-front", "C":"-relighted-C-back"}
ROWS = ((2.7,3.3),(1.2,1.7),(-.4,.1),(-2.,-1.6))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset(root, scene, light="A"):
    if scene == "lectureroom" and light in LIGHTS:
        return root/"SelfCaptured"/(scene+LIGHTS[light])
    if scene in ("classroom","conference") and light == "A":
        return root/"FR"/scene
    raise ValueError(f"Unknown scene/light: {scene}/{light}")


def camera_set(data, names, train=False):
    from libraries.classes import EAGNvsDataset
    cfg = SimpleNamespace(NVS_DATASET_PATH=data, PBR_ENABLED=False, DATASET_IS_SYNTHETIC=False,
                          DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    cameras = {}
    for start in range(0, len(names), 8):
        for cam in EAGNvsDataset.LoadBlenderTransformsJson(cfg,data/"transforms.json",frame_names=names[start:start+8]):
            if train:
                cam.gt_image_normal = None
                if cam.gt_image_emissive is None:
                    raise ValueError(f"Missing measured emitter mask {data}/{cam.name}")
            cameras[cam.name] = cam
    if set(cameras) != set(names):
        raise ValueError(f"Loader failed to produce locked split for {data}")
    return cameras


def source_rows(model):
    # Exact supports in the official editing-and-rendering.py scenarios 301/302.
    xyz = model.positions
    valid = (xyz[:,0]>-3.) & (xyz[:,0]<2.7) & (model.emissives[:,0]>.1)
    return [valid & (xyz[:,2]>lo) & (xyz[:,2]<hi) for lo,hi in ROWS]


def light_model(model, light, gains=None):
    result = copy(model)
    if light != "A":
        rows = source_rows(model)
        active = (0,1) if light=="B" else (2,3)
        inactive = [r for i,r in enumerate(rows) if i not in active]
        if any(int(rows[i].sum())==0 for i in active) or not any(r.any() for r in inactive):
            raise ValueError("Known LectureRoom lamp rows missing from reconstructed emitter support")
        result.opacities = model.opacities.clone()
        for r in inactive:
            result.opacities[r]=0.
        if gains:
            result.radiances = model.radiances.clone()
            for i in active:
                result.radiances[rows[i]] *= float(gains[str(i)])
    return result


def calibrate_b(model, renderer, views_a, views_b):
    """Calibrate each still-on row from matched direct emitter observations in training only."""
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_materialpass
    rows = source_rows(model)
    tag = copy(model)
    tag.albedos = torch.zeros_like(model.albedos)
    for i in (0,1):
        tag.albedos[rows[i],i] = 1.
    ratios = {0:[],1:[]}
    per_frame = {}
    with torch.no_grad():
        for n, a in views_a.items():
            b = views_b[n]
            ids, _, _ = Differentiable_EAG_OptiX_materialpass(a,renderer,tag)
            x,y = (cam.gt_image_radiance_rgb_linear_premultiplied[:3].mean(0).cuda() for cam in (a,b))
            support = (a.gt_image_emissive[0].cuda()>.5) & (b.gt_image_emissive[0].cuda()>.5)
            per_frame[n] = {}
            for i in (0,1):
                mask = support & (ids[i]>.9) & (x>1e-4) & torch.isfinite(x+y) & (y>=0)
                v = (y[mask]/x[mask]).cpu().numpy()
                per_frame[n][str(i)] = int(v.size)
                if len(v):
                    ratios[i].append(v)
    gains, support = {}, {}
    for i in (0,1):
        if sum(map(len,ratios[i]))<100:
            raise ValueError(f"Too few training pixels for LectureRoom front lamp row {i}")
        v = np.concatenate(ratios[i])
        p10, median, p90 = np.quantile(v,[.1,.5,.9]).tolist()
        if not np.isfinite(median) or median<=0:
            raise ValueError("Unsupported train-only source calibration")
        gains[str(i)]=median
        support[str(i)]=dict(pixels=len(v),views=len(ratios[i]),ratio_p10=p10,ratio_p90=p90)
    return dict(gains=gains,support=support,per_view_counts=per_frame)


def real_loss(camera, model, renderer, spp):
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_singlebounce
    from libraries.utilities import UTILITIES_COLOUR
    p,_ = Differentiable_EAG_OptiX_singlebounce(camera,spp,renderer,model,fixed_proposal=True)
    pred = p.T.reshape(3,camera.image_height,camera.image_width)
    target = camera.gt_image_radiance_rgb_linear_premultiplied[:3].cuda()
    mask = torch.isfinite(target).all(0) & (camera.gt_image_alpha[0].cuda()>.5)
    mask &= camera.gt_image_emissive[0].cuda()<=.5
    if not mask.any() or not pred[:,mask].isfinite().all():
        raise ValueError(f"Invalid real RGB fit support/prediction in {camera.name}")
    pred, target = pred[:,mask], target[:,mask]
    return (UTILITIES_COLOUR.LinearToPq(pred)-UTILITIES_COLOUR.LinearToPq(target)).abs(), (pred-target).abs()


def condition_schedule(names, steps, dual):
    from _scripts.metal_studio_rgbfit import rgb_schedule
    seq = rgb_schedule(names,steps)
    # Interleaving keeps the total optimization budget and the paired camera sequence fixed.
    return [(n, "B" if dual and (j%steps)%2 else "A") for j,n in enumerate(seq)]


def fit(args, spec, split):
    from _scripts.metal_studio_rgbfit import fit_rgb_inputs
    names = split["splits"]["train"]
    states = ("A","B") if args.dual else ("A",)
    views = {l: camera_set(dataset(args.root,args.scene,l),names,train=True) for l in states}
    seq = condition_schedule(names,spec["steps_per_phase"],args.dual)
    calibration = None
    if args.dual:
        calibration = read(args.calibration)
        if calibration["checkpoint_sha256"]!=sha256(args.checkpoint) or calibration["split"]!=sha256(SPLITS/(args.scene+".json")):
            raise ValueError("Mismatched training-only B calibration")
    by_light = {}
    def loss(step, entry, model, renderer, spp):
        name, light = entry
        if light not in by_light:
            by_light[light] = light_model(model,light,calibration["gains"] if light=="B" else None)
        state = by_light[light]
        state.albedos, state.roughnesses, state.metallics = model.albedos, model.roughnesses, model.metallics
        return real_loss(views[light][name],state,renderer,spp)
    fit_rgb_inputs(args.checkpoint,args.output,args.variant,seq,spec,loss,
                   {"scene":args.scene,"training_lights":states,"split_sha256":sha256(SPLITS/(args.scene+".json")),
                    "supervision":"finite archive RGB, alpha > .5, native emissive mask <= .5; material GT unavailable",
                    "cache":"frozen Stage 0 non-emitter radiance; per-condition source opacity/strength only",
                    "B_calibration_sha256":sha256(args.calibration) if args.dual else None})


def render(args, split):
    import torch
    from libraries.classes import EmissionAwareGaussians
    from libraries.configs import TracerConfig
    names = split["splits"]["test"] if args.spp==64 else split["representatives"]
    folder = dataset(args.root,args.scene,args.light)
    model = EmissionAwareGaussians.LoadPly(args.checkpoint)
    gains = read(args.calibration)["gains"] if args.dual and args.light=="B" else None
    model = light_model(model,args.light,gains)
    args.output.mkdir(parents=True,exist_ok=False)
    path = args.output/"edited.ply"
    model.savePly(path)
    if args.variant == "b0":
        return save(args.output/"receipt.json",{"input_sha256":sha256(args.checkpoint),"edited_sha256":sha256(path)})
    cameras = camera_set(folder,names)
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.PBR_ENABLED, cfg.PBR_USE_LEGACY_DATASET, cfg.DATASET_IS_SYNTHETIC = True,True,False
    cfg.NVS_DATASET_PATH=folder
    cfg.PBR_PT_LAMBERT_SHADING=args.variant=="rgb_lambert"
    cfg.PBR_PT_USE_RUSSIAN_ROULETTE=False
    cfg.PBR_PT_SHADOW_TMIN=.01
    cfg.PBR_PT_USE_NEE=cfg.PBR_PT_USE_MIS=True
    cfg.PBR_PT_SAVE_DECOMPOSITION=False
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    model.savePathTracingResultsOnCameras(cfg,[cameras[n] for n in names],args.spp,7,args.output)
    save(args.output/"receipt.json",{"input_sha256":sha256(args.checkpoint),"edited_sha256":sha256(path),
        "peak_allocated":torch.cuda.max_memory_allocated(),"seconds":time.monotonic()-start,"frames":names,
        "source_edit":{"A":0,"B":301,"C":302}[args.light],"gain":gains,"spp":args.spp,"bounces":7})


def main():
    from _scripts.metal_studio_fit import PROTOCOL, make_renderer
    from libraries.classes import EmissionAwareGaussians
    from libraries.utilities import setup_torch_and_random
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output","checkpoint"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--scene",choices=("classroom","conference","lectureroom"),required=True)
    p.add_argument("--mode",choices=("calibrate","fit","render"),required=True)
    p.add_argument("--variant",choices=("rgb_arm","rgb_lambert","b0"))
    p.add_argument("--dual",action="store_true")
    p.add_argument("--calibration",type=Path)
    p.add_argument("--light",choices=tuple(LIGHTS),default="A")
    p.add_argument("--spp",choices=(64,1024),type=int,default=64)
    args=p.parse_args()
    if args.dual and (args.scene!="lectureroom" or args.calibration is None):
        p.error("Dual training requires LectureRoom and its train-only calibration")
    setup_torch_and_random()
    split=read(SPLITS/(args.scene+".json"))
    if args.mode=="calibrate":
        names=split["splits"]["train"]
        model=EmissionAwareGaussians.LoadPly(args.checkpoint)
        result=calibrate_b(model,make_renderer(model),*(camera_set(dataset(args.root,args.scene,l),names,True) for l in ("A","B")))
        args.output.mkdir(parents=True,exist_ok=False)
        save(args.output/"receipt.json",{**result,"checkpoint_sha256":sha256(args.checkpoint),"split":sha256(SPLITS/(args.scene+".json"))})
    elif args.mode=="fit":
        if args.variant not in ("rgb_arm","rgb_lambert"):
            p.error("RGB fit needs a matched material variant")
        fit(args,read(PROTOCOL)["rgb_only"],split)
    else:
        render(args,split)


if __name__=="__main__":
    main()
