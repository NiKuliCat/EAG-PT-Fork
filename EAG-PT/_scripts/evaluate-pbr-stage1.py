#!/usr/bin/env python3
"""Compare two Stage 1 checkpoints on the same held-out material AOVs."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


EDGE_THRESHOLD = 0.05
FLAT_THRESHOLD = 0.01
NEIGHBOR_PAIRS = (
    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
)


def parse_frame_ids(value):
    try:
        frame_ids = [int(field) for field in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated frame IDs.") from exc
    if any(frame_id < 0 for frame_id in frame_ids) or len(set(frame_ids)) != len(frame_ids):
        raise argparse.ArgumentTypeError("Frame IDs must be nonnegative and unique.")
    return frame_ids


def roughness_masks(target, valid):
    boundary = np.zeros_like(valid)
    for first, second in NEIGHBOR_PAIRS:
        jump = np.abs(target[second] - target[first])
        edge = valid[first] & valid[second] & (jump >= EDGE_THRESHOLD)
        boundary[first] |= edge
        boundary[second] |= edge

    interior = valid & ~boundary
    flat_pairs = []
    for first, second in NEIGHBOR_PAIRS:
        target_delta = target[second] - target[first]
        flat = interior[first] & interior[second] & (np.abs(target_delta) <= FLAT_THRESHOLD)
        flat_pairs.append(flat)
    return boundary, interior, flat_pairs


def error_total(error, mask):
    selected = error[mask]
    return selected.sum(dtype=np.float64).item(), selected.size


def measure_materials(base, roughness, target_base, target_roughness, valid, masks):
    if base.shape != target_base.shape or roughness.shape != target_roughness.shape:
        raise ValueError("Rendered channels and target AOVs have different shapes.")
    if not np.isfinite(base[:, valid]).all() or not np.isfinite(roughness[valid]).all():
        raise ValueError("Nonfinite material render in the valid AOV region.")

    boundary, interior, flat_pairs = masks
    base_error = np.abs(base - target_base)
    roughness_residual = roughness - target_roughness
    roughness_error = np.abs(roughness_residual)
    flat_sum, flat_count = 0.0, 0
    for (first, second), flat in zip(NEIGHBOR_PAIRS, flat_pairs):
        neighbor_error = np.abs(roughness_residual[second] - roughness_residual[first])
        total, count = error_total(neighbor_error, flat)
        flat_sum += total
        flat_count += count

    return {
        "basecolor_linear_mae": error_total(base_error, np.broadcast_to(valid, base.shape)),
        "roughness_mae": error_total(roughness_error, valid),
        "roughness_boundary_mae": error_total(roughness_error, boundary),
        "roughness_interior_mae": error_total(roughness_error, interior),
        "roughness_flat_gradient_mae": (flat_sum, flat_count),
    }


def summarize(totals):
    return {
        name: {"mae": error / count if count else None, "samples": count}
        for name, (error, count) in totals.items()
    }


def compare_training(args):
    summaries = {}
    sequences = []
    for label, checkpoint, weight in (
        ("aov_only", args.baseline, 0.0),
        ("roughness_smooth", args.smoothed, args.smooth_weight),
    ):
        path = checkpoint.parent / "pbr-training.json"
        training = json.loads(path.read_text(encoding="utf-8"))
        if training["stage"] != 1 or training["iterations"] != args.iterations:
            raise ValueError(f"Stage or iteration count disagrees with the comparison in {path}.")
        cameras = training["camera_sequence"]
        if len(cameras) != args.iterations:
            raise ValueError(f"Incomplete training camera sequence in {path}.")
        if training["roughness_smooth_weight"] != weight:
            raise ValueError(f"Unexpected roughness smooth weight in {path}.")
        edges = training["roughness_neighbor_edges"]
        if (weight == 0 and edges != 0) or (weight > 0 and edges <= 0):
            raise ValueError(f"Unexpected roughness graph edge count {edges} in {path}.")

        sequences.append(cameras)
        summaries[label] = {
            name: training[name]
            for name in (
                "iterations", "roughness_smooth_weight", "roughness_neighbor_edges",
                "roughness_graph_seconds", "training_loop_seconds", "torch_cuda_peak_allocated_bytes",
            )
        }
    if sequences[0] != sequences[1]:
        raise ValueError("The two Stage 1 runs used different training camera sequences.")
    return summaries


def evaluate(args, checkpoints=None, render_spp=0, cache_gains=None, *, visible_audit=False, on_material=None):
    import torch
    import eag_pt_tracer_optix as optix
    from libraries.classes import (
        Differentiable_EAG_OptiX_materialpass,
        EAGNvsDataset,
        EmissionAwareGaussians,
        singlebounce_rgb_errors,
    )
    from libraries.utilities import setup_torch_and_random
    if visible_audit:
        from _scripts.audit_stage1_materials import MaterialAudit, visible_material_mask

    setup_torch_and_random()
    config = SimpleNamespace(
        PBR_ENABLED=True,
        DATASET_IS_SYNTHETIC=True,
        NVS_DATASET_PATH=args.dataset,
        DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.0,
    )
    dataset = EAGNvsDataset.LoadBlenderTransformsSingle(config, args.dataset / "transforms.json")
    selected = {}
    for camera in dataset.test_set_cameras:
        prefix = camera.name.replace("\\", "/").rsplit("/", 1)[-1].split("-", 1)[0]
        if prefix.isdecimal() and int(prefix) in args.frames:
            frame_id = int(prefix)
            if frame_id in selected:
                raise ValueError(f"Held-out frame ID {frame_id} is ambiguous.")
            selected[frame_id] = camera
    if missing := set(args.frames) - selected.keys():
        raise ValueError(f"Frame IDs are missing from the held-out split: {sorted(missing)}")

    targets = []
    for frame_id in args.frames:
        camera = selected[frame_id]
        target_base = camera.gt_image_basecolor[:3].numpy()
        target_roughness = camera.gt_image_roughness[0].numpy()
        depth = camera.gt_image_depth[0].numpy()
        valid = (depth > 0) & np.isfinite(depth)
        valid &= np.isfinite(target_roughness) & np.isfinite(target_base).all(axis=0)
        if visible_audit:
            valid &= visible_material_mask(depth, camera.gt_image_emission_rgb[:3].numpy())
        if not valid.any():
            raise ValueError(f"No valid material AOV pixels in {camera.name}.")
        masks = roughness_masks(target_roughness, valid)
        targets.append((camera, target_base, target_roughness, valid, masks))

    results = {}
    gaussian_count = None
    if checkpoints is None:
        checkpoints = (("aov_only", args.baseline), ("roughness_smooth", args.smoothed))
    for label, checkpoint in checkpoints:
        with torch.no_grad():
            gaussians = EmissionAwareGaussians.LoadPly(checkpoint)
            if gaussian_count is not None and gaussians.count != gaussian_count:
                raise ValueError("The two Stage 1 checkpoints have different Gaussian counts.")
            gaussian_count = gaussians.count
            renderer = optix.SampleRenderer()
            vertices, indices = gaussians.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
            vertices, indices = vertices.contiguous(), indices.contiguous()
            renderer.buildAccel(vertices.shape[0], vertices.data_ptr(), indices.shape[0], indices.data_ptr())
            aggregate = {}
            views = {}
            audit = MaterialAudit() if visible_audit else None
            for camera, target_base, target_roughness, valid, masks in targets:
                base, roughness, metallic = Differentiable_EAG_OptiX_materialpass(camera, renderer, gaussians)
                base = base.cpu().numpy()
                roughness = roughness[0].cpu().numpy()
                if on_material is not None:
                    on_material(label, camera, base, roughness, metallic[0].cpu().numpy(), valid)
                totals = measure_materials(
                    base, roughness, target_base, target_roughness, valid, masks,
                )
                if audit is not None:
                    audit.observe(camera.name, base, roughness, target_base, target_roughness, valid, masks[0])
                if render_spp:
                    gain = (cache_gains or {}).get(label)
                    pq, linear = singlebounce_rgb_errors(camera, renderer, gaussians, render_spp, gain)
                    for name, errors in (("pq_l1", pq), ("linear_rgb_mae", linear)):
                        totals[name] = (errors.sum(dtype=torch.float64).item(), errors.numel())
                views[camera.name] = summarize(totals)
                for name, (error, count) in totals.items():
                    previous_error, previous_count = aggregate.get(name, (0.0, 0))
                    aggregate[name] = previous_error + error, previous_count + count
            del renderer
        results[label] = {
            "checkpoint": str(checkpoint),
            "aggregate": summarize(aggregate),
            "per_view": views,
        }
        if audit is not None:
            results[label]["visible_audit"] = audit.finish()

    return {
        "dataset": str(args.dataset),
        "held_out_frames": [selected[frame_id].name for frame_id in args.frames],
        "gaussian_count": gaussian_count,
        "roughness_edge_threshold": EDGE_THRESHOLD,
        "roughness_flat_threshold": FLAT_THRESHOLD,
        "metrics": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("smoothed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=parse_frame_ids, default="40,120,240,320")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--smooth-weight", type=float, default=0.05)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    training = compare_training(args)
    results = evaluate(args)
    results["same_training_camera_sequence"] = True
    results["training"] = training
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")
    for label, metrics in results["metrics"].items():
        print(f"\n{label} ({', '.join(results['held_out_frames'])})")
        run = training[label]
        print(
            f"  {run['iterations']} iterations in {run['training_loop_seconds']:.2f}s; "
            f"roughness graph {run['roughness_neighbor_edges']} edges in {run['roughness_graph_seconds']:.2f}s; "
            f"PyTorch CUDA peak {run['torch_cuda_peak_allocated_bytes'] / 2**20:.1f} MiB"
        )
        for name, score in metrics["aggregate"].items():
            value = "n/a" if score["mae"] is None else f"{score['mae']:.6f}"
            print(f"  {name} = {value} ({score['samples']} samples)")
    print(f"\nComparison saved to {args.output}")


if __name__ == "__main__":
    main()
