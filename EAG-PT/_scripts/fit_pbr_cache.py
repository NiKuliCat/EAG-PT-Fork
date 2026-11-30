"""Fit one fixed RGB incident-cache gain from original-light Kitchen training frames."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np

from libraries.pbr_cache_calibration import METHOD, fit_gain, primary_emission


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_train_frames(manifest, count, seed):
    # The Kitchen loader splits on list position, not numeric file stem.
    names = [f["file_name"] for i, f in enumerate(manifest["frames"]) if i % 8]
    if len(set(f["file_name"] for f in manifest["frames"])) != len(manifest["frames"]):
        raise ValueError("Duplicate camera names in Kitchen manifest.")
    if not 1 <= count <= len(names):
        raise ValueError(f"Requested {count} calibration views from {len(names)} training cameras.")
    return sorted(random.Random(seed).sample(names, count))


def fit(args):
    start = time.perf_counter()
    import torch
    import eag_pt_tracer_optix as optix
    from libraries.classes import EAGNvsDataset, EmissionAwareGaussians, Differentiable_EAG_OptiX_singlebounce
    from libraries.utilities import setup_torch_and_random

    setup_torch_and_random()
    manifest_path = args.dataset / "transforms.json"
    split_path = getattr(args, "camera_split", None)
    if split_path:
        from libraries.camera_splits import load_camera_split
        train, _ = load_camera_split(split_path, manifest_path, "dev")
        if not 1 <= args.views <= len(train):
            raise ValueError("Requested calibration subset exceeds the explicit training pool")
        names = sorted(random.Random(args.seed).sample(train,args.views))
    else:
        names = select_train_frames(json.loads(manifest_path.read_text()), args.views, args.seed)
    config = SimpleNamespace(PBR_ENABLED=True, DATASET_IS_SYNTHETIC=True,
                             NVS_DATASET_PATH=args.dataset, DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.0)
    torch.cuda.reset_peak_memory_stats()
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(config, manifest_path, frame_names=set(names))
    if sorted(c.name for c in cameras) != names:
        raise ValueError("Loaded cameras differ from the selected training subset.")
    gaussians = EmissionAwareGaussians.LoadPly(args.initial)
    renderer = optix.SampleRenderer()
    vertices, indices = gaussians.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vertices, indices = vertices.contiguous(), indices.contiguous()
    renderer.buildAccel(len(vertices), vertices.data_ptr(), len(indices), indices.data_ptr())

    observations = []
    view_stats = {}
    input_hashes = {}
    torch.cuda.synchronize()
    fit_start = time.perf_counter()
    render_seconds = 0.0
    with torch.no_grad():
        for camera in cameras:
            frame = camera.name
            for channel in ("Image", "Depth", "Emit"):
                path = Path(channel) / f"{frame}.exr"
                input_hashes[path.as_posix()] = file_hash(args.dataset / path)
            target = camera.gt_image_radiance_rgb_linear_premultiplied[:3].cuda().flatten(1).T
            depth = camera.gt_image_depth[0].cuda().flatten()
            emit = camera.gt_image_emission_rgb[:3].cuda().abs().amax(0).flatten()
            valid = torch.isfinite(depth) & (depth > 0) & (emit <= 1e-6) & target.isfinite().all(1)
            if not valid.any():
                raise ValueError(f"No valid training pixels in {frame}")
            torch.cuda.synchronize()
            view_start = time.perf_counter()
            pixels, _ = Differentiable_EAG_OptiX_singlebounce(camera, args.spp, renderer, gaussians,
                                                              fixed_proposal=True)
            emission = primary_emission(camera, renderer, gaussians)
            reflected = (pixels[valid] - emission[valid]).cpu().numpy()
            target_minus_emission = (target[valid] - emission[valid]).cpu().numpy()
            duration = time.perf_counter() - view_start
            render_seconds += duration
            observations.append((reflected, target_minus_emission))
            view_stats[frame] = {"valid_pixels": len(reflected), "render_seconds": duration}

    solver_start = time.perf_counter()
    reflected, target_minus_emission = (np.concatenate(items) for items in zip(*observations))
    gain = fit_gain(reflected, target_minus_emission)
    solve_seconds = time.perf_counter() - solver_start
    for cam, (x, y) in zip(cameras, observations):
        view_stats[cam.name].update(
            raw_linear_mae=float(np.mean(np.abs(x - y), dtype=np.float64)),
            calibrated_linear_mae=float(np.mean(np.abs(x * gain - y))),
        )
    fit_seconds = time.perf_counter() - fit_start
    return {
        "method": METHOD,
        "gain": gain,
        "seed": args.seed,
        "spp": args.spp,
        "train_frames": names,
        "train_split_rule": "explicit train identities" if split_path else "manifest index % 8 != 0",
        "camera_split_sha256": file_hash(Path(split_path)) if split_path else None,
        "initial_sha256": file_hash(args.initial),
        "transforms_sha256": file_hash(manifest_path),
        "input_sha256": input_hashes,
        "training_views": view_stats,
        "raw_fit_linear_mae": float(np.mean(np.abs(reflected - target_minus_emission), dtype=np.float64)),
        "calibrated_fit_linear_mae": float(np.mean(np.abs(reflected * gain - target_minus_emission))),
        "render_seconds": render_seconds,
        "solve_seconds": solve_seconds,
        "fit_seconds": fit_seconds,
        "run_seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera-split", type=Path)
    args = parser.parse_args()
    if args.spp <= 0 or args.output.exists():
        parser.error("Use positive --spp and a new output JSON path.")
    record = fit(args)
    payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(f"Fitted gain {record['gain']} from {args.views} training frames in {record['run_seconds']:.2f}s.")


if __name__ == "__main__":
    main()
