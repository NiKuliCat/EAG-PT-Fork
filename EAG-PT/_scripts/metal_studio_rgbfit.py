"""Fit paired PBR/Lambert models from original RGB, depth and emitter masks without material labels."""
import argparse
from pathlib import Path
import random
from types import SimpleNamespace
import time
import subprocess

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import PROTOCOL, make_renderer, read, release, verify_frozen


def rgb_views(root, names):
    from libraries.classes import EAGNvsDataset
    from libraries.utilities import UTILITIES_IO

    config = SimpleNamespace(NVS_DATASET_PATH=root,PBR_ENABLED=False,DATASET_IS_SYNTHETIC=False,
                             DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    result = {}
    for start in range(0,len(names),8):
        batch = EAGNvsDataset.LoadBlenderTransformsJson(config,root/"transforms.json",frame_names=names[start:start+8])
        for cam in batch:
            # The original-layout loader is used with synthetic depth/DiffCol loading disabled.
            # Load just depth. L0 valid-material, BaseColor, Roughness, Metallic and DiffCol never enter this fit.
            cam.gt_image_depth = UTILITIES_IO.ReadExrDepthFromBlender(root/"Depth-exr"/(cam.name+".exr"))[:1].cpu()
            if cam.gt_image_emissive is None:
                raise ValueError(f"Missing official emitter mask for train view {cam.name}")
            cam.gt_image_emission_rgb = cam.gt_image_emissive
            cam.gt_image_normal = cam.gt_image_alpha = None
            result[cam.name] = cam
    if set(result) != set(names):
        raise ValueError("Missing RGB training views")
    return result


def main():
    import torch
    from libraries.classes import EmissionAwareGaussians, singlebounce_rgb_errors
    from libraries.utilities import setup_torch_and_random

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset","legacy","checkpoint","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--variant",choices=("rgb_arm","rgb_lambert"),required=True)
    args = p.parse_args()
    split = release(args.dataset)
    if read(args.legacy/"receipt.json")["release_sha256"] != sha256(args.dataset/"aov-audit.json"):
        raise ValueError("Legacy inputs do not match the accepted dataset")
    args.output.mkdir(parents=True,exist_ok=False)
    setup_torch_and_random()
    names = split["train"]
    views = rgb_views(args.legacy,names)
    spec = read(PROTOCOL)["rgb_only"]
    sequence = []
    rng = random.Random(0)
    while len(sequence)<spec["steps_per_phase"]:
        bucket = list(names)
        rng.shuffle(bucket)
        sequence.extend(bucket)
    sequence = sequence[:spec["steps_per_phase"]]*2
    source = sha256(args.checkpoint)
    model = EmissionAwareGaussians.LoadPly(args.checkpoint)
    renderer = make_renderer(model)
    lambert = args.variant=="rgb_lambert"
    renderer.setPbrLambertShading(lambert)
    fields = {f"albedos_{i}" for i in range(3)}
    fields_phase1 = fields if lambert else fields|{"roughnesses"}
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for i,name in enumerate(sequence):
        if i==0:
            active = [model.albedos] if lambert else [model.albedos,model.roughnesses]
        elif i==spec["steps_per_phase"]:
            for t in active:
                t.requires_grad_(False)
            intermediate = args.output/"phase1.ply"
            model.savePly(intermediate)
            verify_frozen(args.checkpoint,intermediate,fields_phase1)
            if not lambert:
                model.metallics.fill_(.05)
            active = [model.albedos] if lambert else [model.metallics]
        if i in (0,spec["steps_per_phase"]):
            for t in active:
                t.requires_grad_()
            optimizer = torch.optim.Adam(active,lr=spec["lr"])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        pq, linear = singlebounce_rgb_errors(views[name],renderer,model,spec["spp"])
        loss = pq.mean()
        optimizer.zero_grad()
        loss.backward()
        gradients = [t.grad.norm().item() for t in active]
        if not torch.isfinite(loss) or not all(torch.isfinite(t.grad).all() for t in active):
            raise ValueError(f"Nonfinite RGB-only gradient or loss at {i+1} {name}")
        optimizer.step()
        with torch.no_grad():
            for t in active:
                t.clamp_(0.,1.)
        torch.cuda.synchronize()
        steps.append({"step":i+1,"camera":name,"pq":float(loss.detach()),"linear":float(linear.detach().mean()),
                      "grad_l2":gradients,"seconds":time.perf_counter()-tick})
    for t in active:
        t.requires_grad_(False)
    for phase in (steps[:spec["steps_per_phase"]],steps[spec["steps_per_phase"]:]):
        if any(max(s["grad_l2"][j] for s in phase)==0 for j in range(len(phase[0]["grad_l2"]))):
            raise ValueError("A requested RGB-only material never received a nonzero gradient")
    output = args.output/"model.ply"
    model.savePly(output)
    frozen = verify_frozen(intermediate,output,fields if lambert else {"metallics"})
    save(args.output/"steps.json",steps)
    save(args.output/"receipt.json",{"variant":args.variant,"sequence":sequence,"release_sha256":sha256(args.dataset/"aov-audit.json"),
         "protocol_sha256":sha256(PROTOCOL),"source_sha256":source,"phase1_sha256":sha256(intermediate),
         "output_sha256":sha256(output),"frozen_phase2":frozen,"gaussians":model.count,
         "seconds_training":sum(s["seconds"] for s in steps),"peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),
         "device":torch.cuda.get_device_name(),"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


if __name__=="__main__":
    main()
