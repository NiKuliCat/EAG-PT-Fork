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


def rgb_schedule(names, steps_per_phase):
    sequence = []
    rng = random.Random(0)
    if not names or steps_per_phase < 1:
        raise ValueError("At least one training view and step are required")
    while len(sequence)<steps_per_phase:
        bucket = list(names)
        rng.shuffle(bucket)
        sequence.extend(bucket)
    return sequence[:steps_per_phase]*2


def fit_rgb_inputs(checkpoint, output, variant, sequence, spec, loss_for_step, metadata):
    """Run the same two-optimizer protocol on single- or multi-light RGB observations.

    The loss callback accepts (zero_based_step, camera_entry, model, renderer, spp) and
    returns PQ and linear errors. It may supply edited lighting using the model's material
    tensors; the original model's frozen fields are checked on disk after each phase.
    """
    import torch
    from plyfile import PlyData
    from libraries.classes import EmissionAwareGaussians
    if variant not in ("rgb_arm","rgb_lambert") or len(sequence) != 2*spec["steps_per_phase"]:
        raise ValueError("RGB-only fit requires a supported BRDF and two equal camera budgets")
    output.mkdir(parents=True,exist_ok=False)
    source = sha256(checkpoint)
    model = EmissionAwareGaussians.LoadPly(checkpoint)
    original = PlyData.read(checkpoint)["vertex"].data
    if not {"roughnesses","metallics"}.issubset(original.dtype.names):
        # The historical baseline PLY predates these material channels. Preserve every source
        # property and publish the loader's explicit default Roughness/Metallic initialization.
        checkpoint = output/"canonical-input.ply"
        model.savePly(checkpoint)
        canonical = PlyData.read(checkpoint)["vertex"].data
        if not all(k in canonical.dtype.names and original[k].tobytes()==canonical[k].tobytes()
                   for k in original.dtype.names):
            raise ValueError("Historical input normalization changed an existing PLY field")
    renderer = make_renderer(model)
    lambert = variant=="rgb_lambert"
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
            intermediate = output/"phase1.ply"
            model.savePly(intermediate)
            verify_frozen(checkpoint,intermediate,fields_phase1)
            if not lambert:
                model.metallics.fill_(.05)
            active = [model.albedos] if lambert else [model.metallics]
        if i in (0,spec["steps_per_phase"]):
            for t in active:
                t.requires_grad_()
            optimizer = torch.optim.Adam(active,lr=spec["lr"])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        pq, linear = loss_for_step(i,name,model,renderer,spec["spp"])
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
    final = output/"model.ply"
    model.savePly(final)
    frozen = verify_frozen(intermediate,final,fields if lambert else {"metallics"})
    save(output/"steps.json",steps)
    save(output/"receipt.json",{**metadata,"variant":variant,"sequence":sequence,
         "source_sha256":source,"canonical_source_sha256":sha256(checkpoint),"phase1_sha256":sha256(intermediate),
         "output_sha256":sha256(final),"frozen_phase2":frozen,"gaussians":model.count,
         "seconds_training":sum(s["seconds"] for s in steps),"peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),
         "device":torch.cuda.get_device_name(),"code_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


def main():
    from libraries.classes import singlebounce_rgb_errors
    from libraries.utilities import setup_torch_and_random
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset","legacy","checkpoint","output"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--variant",choices=("rgb_arm","rgb_lambert"),required=True)
    args = p.parse_args()
    split = release(args.dataset)
    release_hash = sha256(args.dataset/"aov-audit.json")
    if read(args.legacy/"receipt.json")["release_sha256"] != release_hash:
        raise ValueError("Legacy inputs do not match the accepted dataset")
    setup_torch_and_random()
    views = rgb_views(args.legacy,split["train"])
    spec = read(PROTOCOL)["rgb_only"]
    sequence = rgb_schedule(split["train"],spec["steps_per_phase"])
    def loss_for_step(step, name, model, renderer, spp):
        return singlebounce_rgb_errors(views[name],renderer,model,spp)
    fit_rgb_inputs(args.checkpoint,args.output,args.variant,sequence,spec,loss_for_step,
                   {"release_sha256":release_hash,"protocol_sha256":sha256(PROTOCOL)})


if __name__=="__main__":
    main()
