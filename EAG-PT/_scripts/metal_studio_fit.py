"""Fit the independent metallic scene using its explicit camera split and material mask."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from _scripts.kitchen_metal_fit import gate, group_for, schedule, summarize
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.plot_stage1_materials import metal_counts


PROTOCOL = Path(__file__).resolve().parents[1] / "_docs/metal-studio-protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def release(root):
    receipt = read(root / "aov-audit.json")
    if receipt["status"] != "passed" or receipt["release"] != "full":
        raise ValueError("Stage 1 full data acceptance is required")
    manifest = root / "cameras-and-lights.json"
    if sha256(manifest) != receipt["manifest_sha256"]:
        raise ValueError("Released camera and light manifest changed")
    if sha256(root / "L0/points3d.ply") != receipt["point_cloud"]["sha256"]:
        raise ValueError("Released train-only reconstruction seed changed")
    splits = read(manifest)["splits"]
    names = [name for split in ("train", "dev", "test") for name in splits[split]]
    if [len(splits[s]) for s in ("train", "dev", "test")] != [320, 30, 50] or len(set(names)) != 400:
        raise ValueError("Expected disjoint 320/30/50 identities")
    return splits


def load_views(root, names):
    from libraries.classes import EAGNvsDataset
    from libraries.utilities import UTILITIES_IO

    data = root / "L0"
    config = SimpleNamespace(PBR_ENABLED=True, DATASET_IS_SYNTHETIC=True, NVS_DATASET_PATH=data,
                             DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    views = {}
    for start in range(0, len(names), 8):
        cameras = EAGNvsDataset.LoadBlenderTransformsJson(config, data / "transforms.json",
                                                          frame_names=names[start:start + 8])
        for cam in cameras:
            base, rough, metal = cam.gt_image_basecolor[:3], cam.gt_image_roughness[0], cam.gt_image_metallic[0]
            valid = UTILITIES_IO.ReadExrDepthFromBlender(data / "Valid" / (cam.name + ".exr"))[0].cpu()
            depth, emit = cam.gt_image_depth[0], cam.gt_image_emission_rgb[:3]
            mask = (valid > .5) & (depth > 0) & (depth < 1e8) & (emit.abs().amax(0) <= 1e-6)
            if not mask.any() or not all(np.isfinite(v.numpy()).all() for v in (base, rough, metal, valid, depth, emit)):
                raise ValueError(f"Invalid material reference in {cam.name}")
            for key in vars(cam):
                if key.startswith("gt_image_"):
                    setattr(cam, key, None)
            views[cam.name] = (cam, base, rough, metal, mask)
    if set(views) != set(names):
        raise ValueError("Camera loader did not return the requested identities")
    return views


def strata(views):
    fractions = {name: float((metal[mask] > .5).double().mean()) for name, (_, _, _, metal, mask) in views.items()}
    positive = [v for v in fractions.values() if v > 0]
    if not positive or min(fractions.values()) >= 1:
        raise ValueError("No metal or no dielectric supervision in training")
    cutoff = float(np.median(positive))
    return {n: group_for(v, cutoff) for n, v in fractions.items()}, fractions, cutoff


def make_renderer(model):
    import eag_pt_tracer_optix as optix

    renderer = optix.SampleRenderer()
    verts, idx = model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    verts, idx = verts.contiguous(), idx.contiguous()
    renderer.buildAccel(len(verts), verts.data_ptr(), len(idx), idx.data_ptr())
    return renderer


def evaluate(views, model, renderer, full=False):
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_materialpass as materialpass

    metric = importlib.import_module("_scripts.evaluate-pbr-stage1")
    counts, sums, sizes, rows = Counter(), Counter(), Counter(), {}
    coverage = 0
    with torch.no_grad():
        for name, (cam, base, rough, metal, mask) in views.items():
            bc, r, m = materialpass(cam, renderer, model)
            mask = mask.numpy()
            coverage += mask.size
            pred = m[0].cpu().numpy()
            if not np.isfinite(pred[mask]).all():
                raise ValueError(f"Nonfinite Metallic prediction on {name}")
            local = metal_counts(pred, metal.numpy(), mask)
            counts.update(local)
            rows[name] = {"metal": summarize(local), "supported": int(mask.sum()), "pixels": mask.size}
            if full:
                groups = metric.roughness_masks(rough.numpy(), mask)
                measurements = metric.measure_materials(bc.cpu().numpy(), r[0].cpu().numpy(), base.numpy(),
                                                         rough.numpy(), mask, groups)
                rows[name]["material_samples"] = {k: size for k, (_, size) in measurements.items()}
                for k, (total, size) in measurements.items():
                    sums[k] += total
                    sizes[k] += size
                    rows[name][k] = total / size if size else None
    out = {"metal": summarize(counts), "coverage": sum(v["supported"] for v in rows.values()) / coverage,
           "materials": {k: sums[k] / sizes[k] if sizes[k] else None for k in sums}, "samples": dict(sizes)}
    return out, rows


def verify_frozen(before, after, allowed):
    from plyfile import PlyData

    a, b = (PlyData.read(p)["vertex"].data for p in (before, after))
    if a.dtype != b.dtype or len(a) != len(b):
        raise ValueError("Gaussian count or source field schema changed")
    for key in a.dtype.names:
        if not np.isfinite(b[key]).all():
            raise ValueError(f"Nonfinite checkpoint field {key}")
        if key in allowed:
            if b[key].min() < 0 or b[key].max() > 1:
                raise ValueError(f"Out-of-range fitted {key}")
        elif a[key].tobytes() != b[key].tobytes():
            raise ValueError(f"Frozen checkpoint field changed: {key}")
    return [k for k in a.dtype.names if k not in allowed]


def fit(args, splits):
    import torch
    from torch.nn.functional import smooth_l1_loss
    from libraries.classes import EmissionAwareGaussians, Differentiable_EAG_OptiX_materialpass as materialpass

    spec = read(PROTOCOL)
    metal_only = args.mode.startswith("metal")
    source = {"source_sha256": sha256(args.checkpoint), "protocol_sha256": sha256(PROTOCOL),
              "release_sha256": sha256(args.dataset / "aov-audit.json")}
    if args.mode == "metal400":
        screen = read(args.screen)
        if not screen["passed"] or screen["mode"] != "metal30" or any(screen[k] != v for k,v in source.items()):
            raise ValueError("30-step screen for this dataset and AR did not pass")
    model = EmissionAwareGaussians.LoadPly(args.checkpoint)
    views = load_views(args.dataset, splits["train"])
    groups, fractions, cutoff = strata(views)
    budget = spec["metal"]["screen_steps"] if args.mode == "metal30" else spec["ar"]["steps"]
    sequence = schedule(groups, budget, spec["seed"])
    renderer = make_renderer(model)
    if model.metallics.abs().max().item() > 2e-6:
        raise ValueError("Expected frozen near-zero input Metallic")
    baseline = None
    if metal_only:
        model.metallics = torch.full_like(model.metallics, spec["metal"]["initial"])
        baseline, initial_rows = evaluate(views, model, renderer)
        save(args.output / "init-train.json", initial_rows)
        active, fields = [model.metallics], {"metallics"}
    else:
        active, fields = [model.albedos], {f"albedos_{i}" for i in range(3)}
        if args.mode == "ar":
            active.append(model.roughnesses)
            fields.add("roughnesses")
    if args.mode == "lambert":
        sequence += list(sequence)
    lr = spec["metal" if metal_only else "ar"]["lr"]
    for tensor in active:
        tensor.requires_grad_()
    setup = {**source, "sequence": sequence, "mode": args.mode, "fractions": fractions, "cutoff": cutoff,
             "strata": dict(Counter(groups.values())), "gaussians": model.count,
             "code_commit": subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
             "device": torch.cuda.get_device_name(), "learning_rate": lr,
             "screen_sha256": sha256(args.screen) if args.screen else None}
    save(args.output / "setup.json", setup)
    rough_sum = sum(float(rough[mask].double().sum()) for _, _, rough, _, mask in views.values())
    count = sum(int(mask.sum()) for *_, mask in views.values())
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for i, name in enumerate(sequence):
        if i == 0 or (args.mode == "lambert" and i == budget):
            optimizer = torch.optim.Adam(active, lr=lr)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        cam, base, rough, metal, mask = views[name]
        mask = mask.cuda()
        bc, r, m = materialpass(cam, renderer, model)
        if metal_only:
            target = metal.cuda()
            losses = [smooth_l1_loss(m[0][region], target[region])
                      for region in (mask & (target > .5), mask & (target <= .5)) if region.any()]
            loss = torch.stack(losses).mean()
        else:
            loss = smooth_l1_loss(bc[:, mask], base.cuda()[:, mask])
            if args.mode == "ar":
                loss = loss + .5 * smooth_l1_loss(r[0][mask], rough.cuda()[mask])
        optimizer.zero_grad()
        loss.backward()
        gradients = [float(t.grad.norm()) for t in active]
        if not torch.isfinite(loss) or not np.isfinite(gradients).all():
            raise ValueError(f"Nonfinite loss/gradient at {args.mode} {i+1} {name}")
        optimizer.step()
        with torch.no_grad():
            for t in active:
                t.clamp_(0., 1.)
        torch.cuda.synchronize()
        steps.append({"step": i+1, "camera": name, "loss": float(loss.detach()), "grad_l2": gradients,
                      "seconds": time.perf_counter()-tick})
    if any(max(s["grad_l2"][j] for s in steps) == 0 for j in range(len(active))):
        raise ValueError("A fitted material did not receive a gradient")
    save(args.output / "steps.json", steps)
    for t in active:
        t.requires_grad_(False)
    path = args.output / "model.ply"
    model.savePly(path)
    frozen = verify_frozen(args.checkpoint, path, fields)
    model = EmissionAwareGaussians.LoadPly(path)
    fitted, rows = evaluate(views, model, renderer, full=not metal_only)
    save(args.output / "train-views.json", rows)
    receipt = dict(setup, output_sha256=sha256(path), frozen_bitwise=frozen, fitted=fitted, init=baseline,
                   train_mean_roughness=rough_sum / count, seconds_training=sum(s["seconds"] for s in steps),
                   peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
    if metal_only:
        receipt.update(gate(baseline["metal"], fitted["metal"], .05))
    save(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "checkpoint", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("ar","lambert","metal30","metal400"))
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    if (args.mode == "metal400") != (args.screen is not None):
        parser.error("--screen is required only for metal400")
    from libraries.utilities import setup_torch_and_random
    setup_torch_and_random()
    splits = release(args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    fit(args, splits)


if __name__ == "__main__":
    main()
