"""Measure warmed camera-to-denoised-image latency of released models on exactly the same cameras."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _scripts.official_diffuse_reference import COMMIT, digest, manifest_subset


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", choices=("kitchen", "livingroom", "lectureroom"), required=True)
    p.add_argument("--arm", choices=("b0", "rgb_lambert", "rgb_arm", "rgb_arm_rr", "rgb_arm_as_lambert"), required=True)
    p.add_argument("--confirmation", action="store_true",help="One warm 16-SPP pass on all other registered test cameras")
    p.add_argument("--shader64-views", nargs="+", help="Fixed test camera names for the 64-SPP same-PLY check")
    args = p.parse_args()
    root, scene, arm, out = args.baseline.resolve(), args.scene, args.arm, args.output
    base = root/("benchmark-"+scene)
    real = scene == "lectureroom"
    base = base/"A" if real else base
    light = "C" if real else "B"
    shader_only = arm == "rgb_arm_as_lambert"
    if shader_only and args.confirmation:
        p.error("The shader-only arm uses all cameras")
    if args.shader64_views and not shader_only:
        p.error("64-SPP check requires the frozen RGB model with Lambert shading")
    refarm = "rgb_arm" if arm == "rgb_arm_rr" or shader_only else arm
    official = arm == "b0"
    archived = base/refarm/"spp64"/light
    registered = read(archived/"receipt.json")
    b0run = base/"b0/spp64"/light
    launch = read(b0run.resolve().parent/"launch.json")["command"]
    data = Path(launch[launch.index("--dataset")+1]).resolve()
    split = Path(launch[launch.index("--split")+1])
    bundle = root/"official-b0"
    model_path = archived/"edited.ply" if real and not official else base/refarm/"edited"/light/"edited.ply"
    expected = registered["checkpoint_sha256" if official else ("edited_sha256" if real else "input_sha256")]
    if digest(model_path)!=expected or read(split)["splits"]["test"]!=registered["frames"]:
        raise ValueError("Released model or split differs")
    test = registered["frames"]
    names = [test[round(i*(len(test)-1)/3)] for i in range(4)]
    if args.shader64_views:
        names=args.shader64_views
        if not set(names).issubset(test) or len(set(names))!=len(names):
            raise ValueError("Invalid 64-SPP test camera list")
    elif shader_only:
        names=test
    elif args.confirmation:
        names=[n for n in test if n not in names]
    if official:
        if (bundle/"source-commit.txt").read_text().strip()!=COMMIT:
            raise ValueError("Unexpected official source")
        sys.path[:0]=[str(bundle/"lib"),str(bundle/"EAG-PT")]
    import torch
    import eag_pt_tracer_optix as native
    from libraries.classes import EAGNvsDataset, EmissionAwareGaussians
    from libraries.configs import TracerConfig
    from libraries.utilities import UTILITIES_IMAGE, UTILITIES_IO, setup_torch_and_random
    npath=Path(native.__file__).resolve()
    if official and digest(npath)!=registered["native_sha256"]:
        raise ValueError("Official native module differs")
    if not official and npath.parent!=(root/"tracer-matched").resolve():
        raise ValueError("Matched tracer required")
    setup_torch_and_random()
    out.mkdir(parents=True,exist_ok=False)
    cfg=TracerConfig(parser=argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH=data
    cfg.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.
    cfg.DATASET_IS_SYNTHETIC=not real if official else False
    cams=EAGNvsDataset.LoadBlenderTransformsJson(cfg, manifest_subset(data,out,names,"cameras"))
    if [c.name for c in cams]!=names: raise ValueError("Camera order differs")
    model=EmissionAwareGaussians.LoadPly(model_path)
    renderer=native.SampleRenderer()
    v,i=model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    v,i=v.contiguous(),i.contiguous()
    renderer.buildAccel(len(v),v.data_ptr(),len(i),i.data_ptr())
    attrs=[t.contiguous() for t in (model.positions,model.scales,model.quaternions,model.opacities,
                                    model.radiances,model.emissives,model.albedos)]
    options=[]
    if not official:
        renderer.setPbrLambertShading(arm=="rgb_lambert" or shader_only)
        emit=[t.contiguous() for t in model.buildEmitterSamplingDistribution(emissive_threshold=cfg.PBR_PT_EMITTER_THRESHOLD)]
        options=[cfg.PBR_PT_USE_DISNEY_SAMPLING,True,True,cfg.PBR_PT_EXCLUDE_SHADOW_SOURCE,
                 cfg.PBR_PT_EXCLUDE_SHADOW_TARGET,arm=="rgb_arm_rr",3,cfg.PBR_PT_LIGHT_SAMPLES,.01]
        attrs.extend([model.roughnesses.contiguous(),model.metallics.contiguous()])
    pointers=[t.data_ptr() for t in attrs]
    if not official: pointers.extend([emit[0].numel(),*[t.data_ptr() for t in emit]])
    def render(cam,spp):
        torch.cuda.synchronize()
        start=time.perf_counter()
        h,w=cam.image_height,cam.image_width
        rays=cam.generateRays()
        o,d=rays.origins.contiguous(),rays.directions.contiguous()
        rgb=torch.zeros((h*w,3),device="cuda")
        outputs=[rgb]
        if not official:
            outputs.extend([torch.zeros_like(rgb) for _ in range(3)])
            outputs.append(torch.zeros((h*w,1),device="cuda"))
        renderer.pathtracing(h,w,7,spp,*options,*pointers,o.data_ptr(),d.data_ptr(),*[t.data_ptr() for t in outputs])
        raw=rgb.T.reshape(3,h,w)
        clean=UTILITIES_IMAGE.Denoise(image=raw)
        torch.cuda.synchronize()
        return raw,clean,time.perf_counter()-start
    rows=[]
    with torch.no_grad():
        render(cams[0],4)
        budgets=((16,),) if args.confirmation or shader_only else ((4,16,64),(64,16,4))
        if args.shader64_views:
            budgets=((64,),)
        for repeat,settings in enumerate(budgets):
            for spp in settings:
                for c in (cams if repeat==0 else reversed(cams)):
                    raw,den,elapsed=render(c,spp)
                    if not torch.isfinite(den).all() or not torch.isfinite(raw).all(): raise ValueError("Nonfinite")
                    rows.append(dict(name=c.name,spp=spp,repeat=repeat,seconds=elapsed,width=c.image_width,height=c.image_height))
                    if repeat==0:
                        for mode,im in (("noisy",raw),("denoised",den)):
                            UTILITIES_IO.SaveExrImage(im,out/f"{c.name}_spp{spp}_radiance_{mode}.exr")
    pids=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).split()
    if set(pids)!={str(os.getpid())}: raise RuntimeError(f"Timing contention: {pids}")
    (out/"timing.json").write_text(json.dumps(dict(scene=scene,arm=arm,light=light,names=names,model=expected,
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),native=digest(npath),
        registered=digest(archived/"receipt.json"),split=digest(split),confirmation=args.confirmation,device=torch.cuda.get_device_name(),rows=rows),indent=2))


if __name__=="__main__":
    main()
