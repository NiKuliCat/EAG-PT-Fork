"""Prepare registered benchmark cases and fit/edit models for Kitchen and Livingroom."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from _scripts.diagnose_kitchen_relighting import registered_name
from _scripts.kitchen_render_comparison import save,sha256
from _scripts.metal_studio_fit import read


SCENES = {
    "kitchen": dict(stage0=Path("../../EAG-PT-Fork/EAG-PT/_output/pbr-stage0-full/iter30000-plys/optimized-2d-gaussians.ply"),
                    geometry_sha256="fdfac8e0eb3390807e5d59ac1cfcb619687413b93494eff6e92a88ed94364fa6",
                    aov=Path("_output/kitchen-metallic-v1-400/metallic.ply"),aov_channels="BaseColor, Roughness, Metallic",
                    aov_sha256="1d84d0b9528083b5a1548459b662f6433c8a5e5aa1561355ecf4caaf96403deb",
                    edit=100,center="1,0,2.25",gt=Path("_output/kitchen-four-phase-v1/test50")),
    "livingroom": dict(stage0=Path("_output/fourphase-livingroom-stage0/iter30000-plys/optimized-2d-gaussians.ply"),
                       geometry_sha256="2e04376e4d52eed73032e29f8fc60c49d462e00c4ee2e8ae73ceafca73f08098",
                       aov=Path("_output/fourphase-livingroom-native-v1/principled/material.ply"),aov_channels="Principled BaseColor and Roughness on supported pixels",
                       aov_sha256="a7f390fd02a045a982cba4e087bc53c840052416325b4965243af71244921981",
                       edit=110,center="-1.6745,-3.9433,2.3537")}
BALL=Path("_output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply")
DEV_IDS=(25,89,153,217,261,282,341,389)
VARIANTS=("b0","rgb_lambert","rgb_arm","aov_lambert","aov_pbr")


def legacy(scene):
    return Path("_data/Blender")/scene


def gt(scene,light):
    if scene=="kitchen":
        return SCENES[scene]["gt"]/("original" if light=="A" else "relit"),"Image"
    return legacy(scene+("" if light=="A" else "-relighted")),"Radiance-exr"


def prepare(scene,run):
    from plyfile import PlyData
    spec=SCENES[scene]
    source=read(legacy(scene)/"transforms.json")
    names=[f["file_name"] for f in source["frames"]]
    if len(names)!=400 or len(set(names))!=400 or any(int(n.split("-")[0])!=i for i,n in enumerate(names)):
        raise ValueError("Benchmark needs the 400 original, ordered camera identities")
    test=[n for i,n in enumerate(names) if i%8==0]
    dev=[names[i] for i in DEV_IDS]
    split={"train":[n for n in names if n not in set(dev+test)],"dev":dev,"test":test}
    if list(map(len,split.values()))!=[342,8,50]:
        raise ValueError("Invalid split")
    archived={}
    for light in ("A","B"):
        folder,_=gt(scene,light)
        reference=read(folder/"transforms.json")
        archived[light]={entry["file_name"]:registered_name(source,reference,entry)
                         for entry in source["frames"] if entry["file_name"] in test}
    for f,h in (("stage0","geometry_sha256"),("aov","aov_sha256")):
        if sha256(spec[f])!=spec[h]:
            raise ValueError(f"Unexpected {scene} {f} model")
    original,supervised=[PlyData.read(spec[k])["vertex"].data for k in ("stage0","aov")]
    frozen={}
    for k in original.dtype.names:
        if k.startswith("albedos") or k in ("roughnesses","metallics"):
            continue
        x,y=original[k],supervised[k]
        if k in ("x","y","z") and not np.array_equal(x,y):
            raise ValueError(f"Historical AOV used different geometry: {scene}/{k}")
        np.testing.assert_allclose(x,y,rtol=2.e-6,atol=1.e-6,err_msg=f"{scene}/{k}")
        frozen[k]=float(np.abs(x-y).max())
    old = [24,48,136,176,208,304,336,376] if scene=="kitchen" else [
        int(x.split("-")[0]) for x in read(Path("_docs/livingroom-stage1-a8-results.json"))["runtime"]["a8_render_records"]["0"]["frame_ids"]]
    output=dict(scene=scene,splits=split,representatives=[test[12],test[36]],published_to_release=archived,
       stage0_original_train_count=350,dev_previously_seen_by_geometry=True,
       historical_diagnostic_test_ids=old,
       original_gt=str(gt(scene,"A")[0]),edited_gt=str(gt(scene,"B")[0]),source_manifest_sha256=sha256(legacy(scene)/"transforms.json"),
       gt_manifest_sha256={s:sha256(gt(scene,s)[0]/"transforms.json") for s in ("A","B")},
       source_sha256=spec["geometry_sha256"],aov_sha256=spec["aov_sha256"],ball_sha256=sha256(BALL),
       stage0_to_archived_aov_max_abs=frozen,
       synthetic_lights={"A":0,"B":spec["edit"]},ball_translation=spec["center"],window_clip=False,
       note="Historical geometry and AOV model reused. Development cameras are excluded from RGB material fitting. The 50 evaluation cameras follow the published holdout; earlier experiments inspected some or all of them. The exact camera match and image identity of each reference is recorded.")
    run.mkdir(parents=True,exist_ok=True)
    path=run/"split.json"
    if path.exists() and read(path)!=output:
        raise ValueError("Benchmark data changed since split registration")
    if not path.exists():
        save(path,output)


def fit(args,split):
    from _scripts.metal_studio_rgbfit import fit_rgb_inputs,rgb_schedule,rgb_views
    from _scripts.metal_studio_fit import PROTOCOL
    from libraries.classes import singlebounce_rgb_errors
    data=legacy(args.scene)
    spec=read(PROTOCOL)["rgb_only"]
    names=split["splits"]["train"]
    seq=rgb_schedule(names,spec["steps_per_phase"])
    views=rgb_views(data,names)
    def loss(step,name,model,renderer,spp):
        return singlebounce_rgb_errors(views[name],renderer,model,spp)
    fit_rgb_inputs(args.checkpoint,args.output,args.variant,seq,spec,loss,
                   dict(scene=args.scene,split_sha256=sha256(args.run/"split.json"),
                        supervision="Published L0 linear RGB, depth and emitter mask only; material labels excluded",
                        source_manifest_sha256=split["source_manifest_sha256"]))


def edited(args):
    from libraries.classes import EmissionAwareGaussians
    from libraries.kitchen_relighting import relight_kitchen
    model=EmissionAwareGaussians.LoadPly(args.checkpoint)
    if args.variant=="rgb_lambert":
        # Shading stays Lambert. Only the fixed A8 proposal receives the same roughness/metal class as RGB-ARM.
        proposal=EmissionAwareGaussians.LoadPly(args.run/"rgb_arm/fit/model.ply")
        if not np.array_equal(model.positions.detach().cpu().numpy(),proposal.positions.detach().cpu().numpy()):
            raise ValueError("RGB models have different geometry")
        model.roughnesses,model.metallics=proposal.roughnesses,proposal.metallics
    if args.light=="B":
        model=relight_kitchen(model,EmissionAwareGaussians.LoadPly(BALL),SCENES[args.scene]["center"])
    args.output.mkdir(parents=True,exist_ok=False)
    dest=args.output/"edited.ply"
    model.savePly(dest)
    save(args.output/"receipt.json",dict(source_sha256=sha256(args.checkpoint),edited_sha256=sha256(dest),
        gaussians=model.count,scene=args.scene,light=args.light,window_clip=False,
        scenario=0 if args.light=="A" else SCENES[args.scene]["edit"],
        ball_sha256=sha256(BALL) if args.light=="B" else None,
        proposal_ply_sha256=sha256(args.run/"rgb_arm/fit/model.ply") if args.variant=="rgb_lambert" else None))


def render(args,split):
    import torch
    from _scripts.real_scene_transfer import camera_set
    from libraries.classes import EmissionAwareGaussians
    from libraries.configs import TracerConfig
    from libraries.utilities import UTILITIES_IO
    names=split["splits"]["test"] if args.spp==64 else split["representatives"]
    data=legacy(args.scene)
    cameras=camera_set(data,names)
    gt_folder,gt_layer=gt(args.scene,args.light)
    for name,cam in cameras.items():
        registered=split["published_to_release"][args.light][name]
        cam.gt_image_radiance_rgb_linear_premultiplied=UTILITIES_IO.ReadExrImage(
            gt_folder/gt_layer/(registered+".exr"))[:3].cpu()
    cfg=TracerConfig(argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH=data
    cfg.PBR_ENABLED,cfg.PBR_USE_LEGACY_DATASET=True,True
    cfg.PBR_PT_LAMBERT_SHADING=args.variant.endswith("lambert")
    cfg.PBR_PT_USE_RUSSIAN_ROULETTE=False
    cfg.PBR_PT_USE_NEE=cfg.PBR_PT_USE_MIS=True
    cfg.PBR_PT_SHADOW_TMIN=.01
    cfg.PBR_PT_SAVE_DECOMPOSITION=False
    cfg.PBR_KITCHEN_WINDOW_CLIP=False
    args.output.mkdir(parents=True,exist_ok=False)
    model=EmissionAwareGaussians.LoadPly(args.checkpoint)
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    model.savePathTracingResultsOnCameras(cfg,[cameras[n] for n in names],args.spp,7,args.output)
    save(args.output/"receipt.json",dict(frames=names,spp=args.spp,bounces=7,seed=0,nee=True,mis=True,rr=False,
        window_clip=False,tmin=.01,brdf="Lambert" if cfg.PBR_PT_LAMBERT_SHADING else "Disney",
        exact_ggx=os.getenv("EAG_PT_EXACT_GGX","0")=="1",input_sha256=sha256(args.checkpoint),split_sha256=sha256(args.run/"split.json"),
        seconds=time.monotonic()-t,torch_peak_allocated=torch.cuda.max_memory_allocated(),
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",choices=SCENES,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--mode",choices=("prepare","fit","edit","render"),required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--light",choices=("A","B"),default="A")
    p.add_argument("--variant",choices=VARIANTS)
    p.add_argument("--spp",type=int,choices=(64,1024))
    args=p.parse_args()
    if args.mode=="prepare":
        return prepare(args.scene,args.run)
    if not args.output or not args.checkpoint or not args.variant:
        p.error("Model, output and variant are required")
    from libraries.utilities import setup_torch_and_random
    setup_torch_and_random()
    split=read(args.run/"split.json")
    if args.mode=="fit":
        fit(args,split)
    elif args.mode=="edit":
        edited(args)
    else:
        render(args,split)


if __name__=="__main__":
    main()
