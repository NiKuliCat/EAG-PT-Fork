"""Run one independent budget of the preregistered Kitchen Metallic-only experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.plot_stage1_materials import metal_counts, metal_scores


PROTOCOL = Path(__file__).resolve().parents[1] / "_docs" / "kitchen-stage2-metallic-protocol.json"
STRATA = ("zero", "low", "high")


def group_for(fraction, cutoff):
    if fraction == 0:
        return "zero"
    return "low" if fraction <= cutoff else "high"


def schedule(groups, steps, seed):
    rng = random.Random(seed)
    order = []
    while len(order) < steps:
        buckets = {k: [name for name in groups if groups[name] == k] for k in STRATA}
        for bucket in buckets.values():
            rng.shuffle(bucket)
        while any(buckets.values()):
            for key in STRATA:
                if buckets[key]:
                    order.append(buckets[key].pop())
    return order[:steps]


def load_views(config, manifest, names):
    from libraries.classes import EAGNvsDataset

    views = {}
    for start in range(0, len(names), 8):
        cameras = EAGNvsDataset.LoadBlenderTransformsJson(config, manifest, frame_names=names[start:start + 8])
        for cam in cameras:
            target = cam.gt_image_metallic[0].numpy()
            depth, emit = cam.gt_image_depth[0].numpy(), cam.gt_image_emission_rgb[:3].numpy()
            base, rough = cam.gt_image_basecolor[:3].numpy(), cam.gt_image_roughness[0].numpy()
            visible = (depth > 0) & (depth < 1e8) & (np.abs(emit).max(axis=0) <= 1e-6)
            if not all(np.isfinite(v).all() for v in (target, depth, emit, base, rough)):
                raise ValueError(f"Nonfinite target in {cam.name}")
            support = visible & (np.maximum(np.abs(base).max(axis=0), np.maximum(abs(rough), abs(target))) >= 1e-6)
            pixels = int(support.sum())
            if not pixels:
                raise ValueError(f"No supported material in {cam.name}")
            positive = int((support & (target > .5)).sum())
            for key in vars(cam):
                if key.startswith("gt_image_"):
                    setattr(cam, key, None)
            views[cam.name] = (cam, np.ascontiguousarray(target), support, positive / pixels)
    if set(views) != set(names):
        raise ValueError("Camera selection did not match the requested split")
    return views


def summarize(counts):
    metrics = metal_scores(counts)
    pos, neg = metrics["mae_gt_positive"], metrics["mae_gt_negative"]
    metrics["balanced_mae"] = .5 * (pos + neg) if pos is not None and neg is not None else None
    n = metrics["gt_positive_pixels"] + metrics["gt_negative_pixels"]
    metrics["mae"] = (counts["absolute_error_positive"] + counts["absolute_error_negative"]) / n if n else None
    return metrics


def summarize_views(rows, names, groups):
    total, buckets = Counter(), {k: Counter() for k in STRATA}
    for name in names:
        total.update(rows[name])
        buckets[groups[name]].update(rows[name])
    return {"aggregate": summarize(total), "strata": {k: summarize(c) for k, c in buckets.items()}}


def gate(baseline, trained, limit):
    balanced = trained["balanced_mae"] - baseline["balanced_mae"]
    negative = trained["mae_gt_negative"] - baseline["mae_gt_negative"]
    return {"balanced_mae_delta": balanced, "negative_mae_delta": negative,
            "max_negative_mae_increase": limit, "passed": balanced < 0 and negative <= limit}


def frozen_fields(before, after):
    from plyfile import PlyData

    a, b = [PlyData.read(p)["vertex"].data for p in (before, after)]
    if a.dtype != b.dtype or len(a) != len(b):
        raise ValueError("Changed PLY schema or Gaussian count")
    fields = [k for k in a.dtype.names if k != "metallics"]
    if any(a[k].tobytes() != b[k].tobytes() for k in fields):
        raise ValueError("Frozen fields in saved Metallic checkpoint differ")
    if not np.all((b["metallics"] >= 0.) & (b["metallics"] <= 1.)):
        raise ValueError("Nonfinite or out-of-range metallics")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, choices=(30, 400), required=True)
    parser.add_argument("--screen", type=Path, help="Passed 30-step training-gate receipt, required for 400")
    args = parser.parse_args()
    if (args.screen is not None) != (args.steps == 400):
        parser.error("Supply --screen path/to/train-gate.json only for the independent 400-step budget")
    from libraries.classes import Differentiable_EAG_OptiX_materialpass as materialpass, EmissionAwareGaussians
    from libraries.utilities import setup_torch_and_random
    import torch
    import eag_pt_tracer_optix as optix

    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    started = time.perf_counter()
    manifest = args.dataset / "transforms.json"
    source_hash, manifest_hash, protocol_hash = [sha256(p) for p in (args.checkpoint, manifest, PROTOCOL)]
    release_hash = sha256(args.dataset / "dataset-release.json")
    identity = {"source_sha256": source_hash, "camera_sha256": manifest_hash,
                "protocol_sha256": protocol_hash, "dataset_release_sha256": release_hash}
    if args.screen:
        screening = json.loads(args.screen.read_text(encoding="utf-8"))
        if not screening["passed"] or screening["steps"] != 30 or any(
                screening.get(k) != v for k, v in identity.items()):
            raise ValueError("The 30-step training gate did not pass for this checkpoint, dataset and protocol")
    args.output.mkdir(parents=True, exist_ok=False)
    frames = [f["file_name"] for f in json.loads(manifest.read_text(encoding="utf-8"))["frames"]]
    if len(set(frames)) != 400 or len(frames) != 400:
        raise ValueError("Expected 400 distinct Kitchen views")
    train_names, test_names = [n for i, n in enumerate(frames) if i % 8], frames[::8]
    setup_torch_and_random()
    config = SimpleNamespace(PBR_ENABLED=True, DATASET_IS_SYNTHETIC=True, NVS_DATASET_PATH=args.dataset,
                             DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    train = load_views(config, manifest, train_names)
    fractions = [record[3] for record in train.values() if record[3] > 0]
    cutoff = float(np.median(fractions))
    groups = {n: group_for(v[3], cutoff) for n, v in train.items()}
    if set(groups.values()) != set(STRATA):
        raise ValueError(f"Training set does not support all material strata (cutoff={cutoff})")
    sequence = schedule(groups, args.steps, spec["seed"])
    model = EmissionAwareGaussians.LoadPly(args.checkpoint)
    if not ((model.metallics >= 0) & (model.metallics <= 2e-6)).all():
        raise ValueError("Expected the fixed near-zero Stage 1 Metallic source")
    renderer = optix.SampleRenderer()
    verts, idx = model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    verts, idx = verts.contiguous(), idx.contiguous()
    renderer.buildAccel(len(verts), verts.data_ptr(), len(idx), idx.data_ptr())

    def evaluate(views):
        out = {}
        with torch.no_grad():
            for name, (camera, gt, mask, _) in views.items():
                pred = materialpass(camera, renderer, model)[2][0].cpu().numpy()
                out[name] = metal_counts(pred, gt, mask)
        return out

    source_metal = model.metallics
    train_rows = {"stage1": evaluate(train)}
    model.metallics = torch.full_like(source_metal, spec["initial_metallic"])
    train_rows["init_005"] = evaluate(train)
    model.metallics.requires_grad_()
    optimizer = torch.optim.Adam([model.metallics], lr=spec["learning_rate"])
    setup = {"steps": args.steps, **identity, "code_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), "checkpoint": str(args.checkpoint),
        "dataset": str(args.dataset), "gaussians": model.count, "cutoff": cutoff, "strata": groups,
        "sequence": sequence, "screen_sha256": sha256(args.screen) if args.screen else None,
        "train_positive_fractions": {n: data[3] for n, data in train.items()},
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    save(args.output / "setup.json", setup)
    steps = []
    torch.cuda.reset_peak_memory_stats()
    for i, name in enumerate(sequence):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        camera, gt, mask, _ = train[name]
        target = torch.from_numpy(gt).cuda()
        mask = torch.from_numpy(mask).cuda()
        pred = materialpass(camera, renderer, model)[2][0]
        class_losses = []
        for group in (mask & (target > .5), mask & (target <= .5)):
            if group.any():
                class_losses.append(torch.nn.functional.smooth_l1_loss(pred[group], target[group]))
        loss = torch.stack(class_losses).mean()
        optimizer.zero_grad()
        loss.backward()
        gradient = model.metallics.grad
        if not (torch.isfinite(loss) and torch.isfinite(gradient).all()):
            raise ValueError(f"Nonfinite Metallic gradient or loss at step {i+1} {name}")
        optimizer.step()
        with torch.no_grad():
            model.metallics.clamp_(0., 1.)
        gradient_norm = float(gradient.norm())
        torch.cuda.synchronize()
        steps.append({"step": i+1, "camera": name, "stratum": groups[name], "loss": float(loss),
                      "gradient_l2": gradient_norm, "seconds": time.perf_counter()-tick,
                      "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()})
        if (i+1) % 25 == 0:
            print(f"Metallic step {i+1}/{args.steps}: {name} loss={float(loss):.6f}", flush=True)
    if not any(s["gradient_l2"] > 0 for s in steps):
        raise ValueError("Metallic never received a nonzero gradient")
    save(args.output / "steps.json", steps)
    model.metallics.requires_grad_(False)
    checkpoint = args.output / "metallic.ply"
    model.savePly(checkpoint)
    frozen = frozen_fields(args.checkpoint, checkpoint)
    model = EmissionAwareGaussians.LoadPly(checkpoint)
    fitted = model.metallics
    train_rows["fitted"] = evaluate(train)
    train_summary = {k: summarize_views(rows, train_names, groups) for k, rows in train_rows.items()}
    decision = gate(train_summary["init_005"]["aggregate"], train_summary["fitted"]["aggregate"],
                    spec["screen"]["maximum_absolute_negative_mae_increase"])
    save(args.output / "train-gate.json", {**identity, "steps": args.steps, **decision})
    # The gate is recorded before any held-out camera is loaded.
    del train
    test = load_views(config, manifest, test_names)
    test_groups = {n: group_for(v[3], cutoff) for n, v in test.items()}
    subset = [frames[i] for i in spec["heldout"]["subset"]]
    if not set(subset).issubset(test):
        raise ValueError("Rendering subset is outside the test split")
    test_summary, test_subset, test_rows = {}, {}, {}
    for label, values in (("stage1", source_metal), ("init_005", torch.full_like(fitted, spec["initial_metallic"])),
                          ("fitted", fitted)):
        model.metallics = values
        rows = evaluate(test)
        test_rows[label] = {n: summarize(c) for n, c in rows.items()}
        test_summary[label] = summarize_views(rows, test_names, test_groups)
        test_subset[label] = summarize_views(rows, subset, test_groups)
    save(args.output / "per-view.json", {"train": {k: {n: summarize(c) for n, c in rows.items()}
         for k, rows in train_rows.items()}, "test": test_rows, "test_strata": test_groups})
    material_decision = gate(test_summary["init_005"]["aggregate"], test_summary["fitted"]["aggregate"],
                             spec["adoption"]["maximum_absolute_negative_mae_increase"])
    material_decision["recall_above_minimum"] = (
        test_summary["fitted"]["aggregate"]["recall"] > spec["adoption"]["minimum_recall_strict"])
    material_decision["passed"] &= material_decision["recall_above_minimum"]
    if sha256(args.checkpoint) != source_hash:
        raise RuntimeError("Stage 1 input PLY was modified")
    save(args.output / "summary.json", {
        **identity, "steps": args.steps, "code_commit": setup["code_commit"], "output_sha256": sha256(checkpoint),
        "frozen_bitwise": frozen, "gaussians": model.count, "unique_training_views": len(set(sequence)),
        "strata_counts": dict(Counter(groups.values())), "train": train_summary,
        "heldout50": test_summary, "heldout8": test_subset, "training_gate": decision,
        "material_adoption_gate": material_decision, "seconds_training": sum(s["seconds"] for s in steps),
        "peak_training_torch_allocated_bytes": max(s["peak_cuda_allocated_bytes"] for s in steps),
        "elapsed_seconds_including_io_and_scores": time.perf_counter()-started,
    })
    print(f"TRAIN_GATE {decision}; HELDOUT_MATERIAL_GATE {material_decision}", flush=True)


if __name__ == "__main__":
    main()
