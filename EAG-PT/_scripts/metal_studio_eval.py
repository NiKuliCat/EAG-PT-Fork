"""Prepare legacy inputs, lock models, and render the preregistered independent scene."""
import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from _scripts.kitchen_metal_fit import gate
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import PROTOCOL, evaluate, load_views, make_renderer, read, release


def prepare_legacy(root, output):
    """Adapt file layout only. Convert radiometric emission to the official binary label."""
    from _scripts.diagnose_kitchen_relighting import Inputs
    import OpenImageIO as oiio
    split = release(root)
    output.mkdir(parents=True, exist_ok=False)
    aliases = {"Radiance-exr": "Image", "Depth-exr": "Depth", "Normal-exr": "Normal", "DiffCol": "DiffCol"}
    for name, target in aliases.items():
        (output / name).symlink_to((root / "L0" / target).resolve(), target_is_directory=True)
    for name in ("points3d.ply", "transforms.json"):
        (output / name).symlink_to((root / "L0" / name).resolve())
    emissive_dir = output / "Emissive-exr"
    emissive_dir.mkdir()
    inp, labels = Inputs(), Inputs()
    for name in split["train"] + split["dev"]:
        emission = inp.exr(root / "L0/Emit" / (name + ".exr"), "emitter")
        binary = np.ascontiguousarray((emission > 1e-6).astype(np.float32)[...,None])
        path = str(emissive_dir / (name + ".exr"))
        out = oiio.ImageOutput.create(path)
        if not out.open(path, oiio.ImageSpec(binary.shape[1], binary.shape[0], 1, oiio.FLOAT)):
            raise ValueError(f"Cannot open {path}")
        try:
            if not out.write_image(binary):
                raise ValueError(f"Cannot write {path}")
        finally:
            if not out.close():
                raise ValueError(f"Cannot finish {path}")
        restored = labels.exr(Path(path),"scalar")
        if not np.array_equal(restored,binary[...,0]):
            raise ValueError(f"Binary emissive mask write/read mismatch in {name}")
    save(output / "receipt.json", {"release_sha256": sha256(root / "aov-audit.json"),
         "adapter_version":"verified-hwc-1","verified_masks":len(labels.hashes),
         "emission_inputs":inp.hashes,"emission_mask_sha256":labels.hashes})


def edit_light(model, source, target):
    import torch
    base = {s["name"]: s for s in source["emitters"]}
    lamps = sorted(target["emitters"], key=lambda s: s["name"])
    if len(lamps) != 2 or set(base) != {s["name"] for s in lamps}:
        raise ValueError("Expected the two released static source lamps")
    scale, centers = [], []
    for lamp in lamps:
        orig = base[lamp["name"]]
        if (lamp["center"],lamp["radius"]) != (orig["center"],orig["radius"]):
            raise ValueError("Strength edit cannot move or resize emitters")
        centers.append(orig["center"])
        scale.append(np.array(lamp["color"]) * lamp["strength"] / (np.array(orig["color"]) * orig["strength"]))
    active = model.emissives[:, 0] > .1
    if not active.any():
        raise ValueError("Stage0 has no surfaces labeled as light")
    distances = torch.cdist(model.positions[active], model.positions.new_tensor(centers))
    radius, nearest = distances.min(dim=1)
    weights = model.radiances.new_tensor(np.array(scale))
    model.radiances[active] *= weights[nearest]
    audit = {}
    for i, lamp in enumerate(lamps):
        d = radius[nearest == i]
        if not len(d):
            raise ValueError(f"No learned source surfel assigned to emitter {lamp['name']}")
        audit[lamp["name"]] = {"points":len(d), "scale_rgb":scale[i].tolist(), "distance_p95":float(d.quantile(.95)),
                               "distance_max":float(d.max())}
    return audit


def lock(root, run, output):
    from libraries.classes import EmissionAwareGaussians
    split = release(root)
    manifest = read(root / "cameras-and-lights.json")
    protocol = read(PROTOCOL)
    trained = ["ar","lambert","metal30"]
    promoted = read(run/"metal30/receipt.json")["passed"]
    if promoted:
        trained.append("metal400")
    trained.extend(["rgb_arm","rgb_lambert"])
    fits = {k: read(run/k/"receipt.json") for k in trained+["official-fit"]}
    paths = {k: run/k/"model.ply" for k in trained}
    paths["official-fit"] = run/"official-fit/iter400-plys/optimized-2d-gaussians_iter400.ply"
    hashes = {k: sha256(p) for k,p in paths.items()}
    if promoted and fits["metal400"]["screen_sha256"] != sha256(run/"metal30/receipt.json"):
        raise ValueError("400-step candidate lacks its passed training-screen receipt")
    if any(fits[k]["output_sha256"] != hashes[k] for k in trained):
        raise ValueError("Fitted model changed before lock")
    if any(fits[k]["protocol_sha256"] != sha256(PROTOCOL) or
           fits[k]["release_sha256"] != sha256(root/"aov-audit.json") for k in trained):
        raise ValueError("Fitted model did not use the locked protocol and data release")
    if not (fits["ar"]["source_sha256"] == fits["lambert"]["source_sha256"] == fits["official-fit"]["checkpoint_sha256"]
            and fits["metal30"]["source_sha256"] == hashes["ar"]
            and (not promoted or fits["metal400"]["source_sha256"] == hashes["ar"])):
        raise ValueError("Candidate stages have different sources")
    if (fits["lambert"]["sequence"] != fits["ar"]["sequence"] * 2 or
        fits["metal30"]["sequence"] != fits["ar"]["sequence"][:30] or
        (promoted and fits["ar"]["sequence"] != fits["metal400"]["sequence"])):
        raise ValueError("Training budgets were not paired")
    if (fits["rgb_arm"]["sequence"] != fits["rgb_lambert"]["sequence"] or
        fits["rgb_arm"]["source_sha256"] != fits["rgb_lambert"]["source_sha256"] or
        fits["rgb_arm"]["source_sha256"] != fits["ar"]["source_sha256"]):
        raise ValueError("The RGB-only arms have different cameras or geometry")
    output.mkdir(parents=True, exist_ok=False)
    sources = {"ar":"ar", "constant":"ar", "lambert":"metal400" if promoted else "ar", "b0":"official-fit"}
    if promoted:
        sources.update(arm="metal400",arm_lambert="metal400")
    sources.update(rgb_arm="rgb_arm",rgb_lambert="rgb_arm")
    model_hashes, edits = {}, {}
    for variant, source in sources.items():
        model_hashes[variant], edits[variant] = {}, {}
        for light in protocol["render"]["lights"]:
            g = EmissionAwareGaussians.LoadPly(paths[source])
            if variant == "constant":
                g.roughnesses.fill_(fits["ar"]["train_mean_roughness"])
            if variant in ("lambert","rgb_lambert"):
                b = EmissionAwareGaussians.LoadPly(paths[variant])
                if not (g.positions == b.positions).all():
                    raise ValueError("Matched Lambert and ARM geometry differs")
                g.albedos = b.albedos
            edits[variant][light] = edit_light(g, manifest["lights"]["L0"], manifest["lights"][light])
            path = output / variant / (light + ".ply")
            g.savePly(path)
            model_hashes[variant][light] = sha256(path)
    test = split["test"]
    save(output / "lock.json", {"source_hashes": hashes, "metal_promoted":promoted, "release":sha256(root/"aov-audit.json"),
         "transport_sha256":sha256(run/"transport-decision.json"),
         "cache_protocol_sha256":sha256(PROTOCOL.with_name("metal-studio-cache-protocol.json")),
         "protocol":sha256(PROTOCOL), "commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "models":model_hashes, "edits":edits, "train_mean_roughness":fits["ar"]["train_mean_roughness"],
         "test":test,"representatives":[test[i] for i in protocol["render"]["representative_test_indices"]]})


def locked(root, run):
    info = read(run/"frozen/lock.json")
    if info["protocol"] != sha256(PROTOCOL) or info["release"] != sha256(root/"aov-audit.json"):
        raise ValueError("Dataset or registered protocol changed after model lock")
    if info["transport_sha256"] != sha256(run/"transport-decision.json"):
        raise ValueError("Transport decision changed after model lock")
    return info


def paired_material(candidate, baseline):
    """Camera bootstrap of pooled supported pixels; each camera is sampled as a whole."""
    names = list(candidate)
    draws = np.random.default_rng(0).integers(0,len(names),size=(2000,len(names)))
    result = {}
    for metric in ("basecolor_linear_mae","roughness_mae","roughness_boundary_mae","roughness_interior_mae",
                   "mae_gt_positive","mae_gt_negative"):
        count, numerators, per_frame = [], [], {}
        for n in names:
            a,b=candidate[n],baseline[n]
            if metric.startswith("mae_gt"):
                group=metric.removeprefix("mae_gt_")
                counts=[x["metal"]["gt_"+group+"_pixels"] for x in (a,b)]
                difference=a["metal"]["absolute_error_"+group]-b["metal"]["absolute_error_"+group]
            else:
                counts=[x["material_samples"][metric] for x in (a,b)]
                difference=(a[metric]-b[metric])*counts[0] if counts[0] else 0.
            if counts[0]!=counts[1]:
                raise ValueError(f"Different material support for {n} {metric}")
            count.append(counts[0])
            numerators.append(difference)
            if counts[0]:
                per_frame[n]=difference/counts[0]
        count, numerators = np.asarray(count),np.asarray(numerators)
        weights=count[draws].sum(axis=1)
        supported=weights>0
        if not count.sum():
            result[metric]=None
            continue
        distribution=numerators[draws].sum(axis=1)[supported]/weights[supported]
        result[metric]={"pooled_delta":float(numerators.sum()/count.sum()),
                        "ci95":np.quantile(distribution,[.025,.975]).tolist(),
                        "worst":sorted(per_frame,key=per_frame.get,reverse=True)[:5],"per_frame":per_frame}
    return result


def material(root, run, output):
    import torch
    from libraries.classes import EmissionAwareGaussians
    info = locked(root, run)
    output.mkdir(parents=True, exist_ok=False)
    views = load_views(root, info["test"])
    results, all_rows = {}, {}
    keys = ["ar","init005","constant","lambert","b0","rgb_arm","rgb_lambert"]
    if info["metal_promoted"]:
        keys.append("arm")
    for key in keys:
        variant = "ar" if key == "init005" else key
        p = run/"frozen"/variant/"L0.ply"
        if sha256(p) != info["models"][variant]["L0"]:
            raise ValueError(f"Changed locked material file {p}")
        model = EmissionAwareGaussians.LoadPly(p)
        if key == "init005":
            model.metallics = torch.full_like(model.metallics, .05)
        summary, rows = evaluate(views, model, make_renderer(model), full=True)
        results[key] = summary
        all_rows[key] = rows
        save(output/(key+"-per-view.json"), rows)
    adoption = {"passed":False,"reason":"Training screen did not promote Metallic."}
    if info["metal_promoted"]:
        adoption = gate(results["init005"]["metal"],results["arm"]["metal"],.05)
        adoption["recall_positive"] = results["arm"]["metal"]["recall"] > 0
        adoption["passed"] &= adoption["recall_positive"]
    pairs = [(a,b) for a,b in (("arm","init005"),("arm","ar"),("arm","rgb_arm"),("ar","constant")) if a in all_rows]
    estimates={a+"-"+b:paired_material(all_rows[a],all_rows[b]) for a,b in pairs}
    save(output/"material-paired.json",estimates)
    save(output/"results.json", {"models":results,"adoption":adoption,"lock":sha256(run/"frozen/lock.json"),
                                 "paired_material_sha256":sha256(output/"material-paired.json"),
                                 "b0_note":"Only BaseColor was optimized; its R/M are loader defaults.",
                                 "lambert_note":"Only BaseColor fitted; R/M used by sampler come from ARM."})


def render(root, run, output, variant, light, spp):
    import torch
    from libraries.configs import TracerConfig
    from libraries.classes import EmissionAwareGaussians, EAGNvsDataset
    from libraries.utilities import UTILITIES_IO
    protocol = read(PROTOCOL)["render"]
    info = locked(root, run)
    if variant not in info["models"] or variant == "b0" or light not in protocol["lights"]:
        raise ValueError("Unsupported A8 variant or light")
    p = run/"frozen"/variant/(light+".ply")
    if sha256(p) != info["models"][variant][light]:
        raise ValueError("Frozen input PLY changed")
    output.mkdir(parents=True, exist_ok=False)
    names = info["test"] if spp == protocol["spp"] else info["representatives"]
    start = time.perf_counter()
    config = TracerConfig(parser=argparse.ArgumentParser())
    config.PBR_ENABLED, config.DATASET_IS_SYNTHETIC, config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = True, True, 1.
    config.NVS_DATASET_PATH = root / "L0"
    config.PBR_PT_LAMBERT_SHADING = variant in ("arm_lambert","lambert","rgb_lambert")
    config.PBR_PT_USE_RUSSIAN_ROULETTE, config.PBR_PT_SHADOW_TMIN = protocol["rr"], protocol["tmin"]
    config.PBR_PT_SAVE_DECOMPOSITION = False
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(config, root/"L0/transforms.json",frame_names=names)
    original, edited = [read(root/s/"transforms.json") for s in ("L0",light)]
    for key in ("fx","fy","cx","cy"):
        if original[key] != edited[key]:
            raise ValueError(f"Intrinsics mismatch in {light}: {key}")
    poses = [{e["file_name"]: e["transform_matrix"] for e in m["frames"]} for m in (original,edited)]
    for cam in cameras:
        if not np.allclose(poses[0][cam.name],poses[1][cam.name],rtol=0,atol=1e-8):
            raise ValueError(f"Unregistered {light} camera {cam.name}")
        cam.gt_image_radiance_rgb_linear_premultiplied = UTILITIES_IO.ReadExrImage(
            root/light/"Image"/(cam.name+".exr"))[:3].cpu()
    model = EmissionAwareGaussians.LoadPly(p)
    torch.cuda.reset_peak_memory_stats()
    model.savePathTracingResultsOnCameras(config,cameras,spp,protocol["bounces"],output)
    if not (output/"_records.py").exists():
        raise RuntimeError("Incomplete native render records")
    save(output/"receipt.json", {"variant":variant,"light":light,"spp":spp,"frames":names,
         "lock_sha256":sha256(run/"frozen/lock.json"),"input_sha256":sha256(p),"device":torch.cuda.get_device_name(),
         "elapsed_seconds":time.perf_counter()-start,"peak_allocated":torch.cuda.max_memory_allocated()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("legacy","lock","material","render"),required=True)
    for arg in ("dataset","run","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    for arg in ("variant","light"):
        parser.add_argument("--"+arg)
    parser.add_argument("--spp",type=int,choices=(64,1024),default=64)
    args = parser.parse_args()
    if args.mode == "legacy":
        return prepare_legacy(args.dataset,args.output)
    from libraries.utilities import setup_torch_and_random
    setup_torch_and_random()
    if args.mode == "lock":
        lock(args.dataset,args.run,args.output)
    elif args.mode == "material":
        material(args.dataset,args.run,args.output)
    else:
        render(args.dataset,args.run,args.output,args.variant,args.light,args.spp)


if __name__ == "__main__":
    main()
