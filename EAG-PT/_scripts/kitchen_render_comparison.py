"""Validate and score the paired Kitchen render-loss experiment."""
import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np

FRAMES = [40, 120, 240, 320]
LABELS = ("aov", "render")
PLY = "optimized-2d-gaussians_pbr_ar.ply"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    # Serialize first, so a non-finite result never leaves a partial JSON file.
    body = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as out:
        out.write(body)


def camera_schedule(dataset, selection, iterations):
    source = json.loads((dataset / "transforms.json").read_text())
    names = [f["file_name"] for f in source["frames"]]
    train = [name for i, name in enumerate(names) if i % 8 != 0]
    heldout = [name for i, name in enumerate(names) if i % 8 == 0]
    if not train or set(train) & set(heldout):
        raise ValueError("Empty or overlapping Kitchen camera splits.")
    rng = random.Random(0)
    if selection == "all":
        sequence = []
        while len(sequence) < iterations:
            epoch = train.copy()
            rng.shuffle(epoch)
            sequence.extend(epoch)
        return train, sequence[:iterations]
    ids = [int(x) for x in selection.split(",")]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate training frame IDs.")
    pool = []
    for frame in ids:
        name, = [n for n in train if int(n.split("-")[0]) == frame]
        pool.append(name)
    return pool, [rng.choice(pool) for _ in range(iterations)]


def prepare(args):
    pool, sequence = camera_schedule(args.dataset, args.train_frames, args.iterations)
    if not 1 <= args.batch_views <= len(pool):
        raise ValueError("batch-views must be between 1 and the training pool size.")
    calibration = None
    if args.cache_calibration is not None:
        from libraries.pbr_cache_calibration import load_cache_gain

        gain = list(load_cache_gain(args.cache_calibration))
        fit = json.loads(args.cache_calibration.read_text())
        all_train, _ = camera_schedule(args.dataset, "all", 0)
        if not fit["train_frames"] or not set(fit["train_frames"]).issubset(all_train):
            raise ValueError("Cache calibration used a camera outside the training split.")
        if fit["initial_sha256"] != sha256(args.initial) or fit["transforms_sha256"] != sha256(args.dataset / "transforms.json"):
            raise ValueError("Cache calibration does not match the initial PLY or camera manifest.")
        calibration = dict(path=str(args.cache_calibration), sha256=sha256(args.cache_calibration),
                           gain=gain, train_frames=fit["train_frames"])
    relit = match_targets(args.dataset, args.relit)
    paths = [args.initial, args.dataset / "transforms.json", args.relit / "transforms.json",
             Path("_output/Blender-assets-lightball_0-radiant/iter30000-plys/optimized-2d-gaussians.ply")]
    if calibration is not None:
        paths.append(args.cache_calibration)
    training_inputs = set(pool if args.batch_views > 1 else sequence)
    if calibration:
        training_inputs.update(calibration["train_frames"])
    for frame in sorted(training_inputs | set(relit)):
        for directory in ("Image", "Depth", "Normal", "Emit", "BaseColor", "Roughness", "Metallic"):
            paths.append(args.dataset / directory / (frame + ".exr"))
    paths.extend(relit.values())
    with (args.output / "input-sha256.txt").open("x", encoding="utf-8") as out:
        for path in paths:
            out.write(f"{sha256(path)}  {path}\n")
    save(args.output / "experiment.json", {
        "initial": str(args.initial), "dataset": str(args.dataset), "relit": str(args.relit),
        "iterations": args.iterations, "train_frames": args.train_frames,
        "weight": args.weight, "lr": args.lr, "spp": args.spp,
        "bound": args.bound, "space": args.space, "parameterization": args.parameterization,
        "batch_views": args.batch_views, "cache_calibration": calibration,
    })


def check_checkpoints(args):
    from plyfile import PlyData

    source = PlyData.read(args.initial)["vertex"].data
    pool, expected = camera_schedule(args.dataset, args.train_frames, args.iterations)
    manifest = args.output / "experiment.json"
    calibration = json.loads(manifest.read_text()).get("cache_calibration") if manifest.exists() else None
    frozen = [k for k in source.dtype.names if not (k.startswith("albedos_") or k == "roughnesses")]
    results = {}
    for label in LABELS:
        folder = args.output / label
        path = folder / PLY
        training = json.loads((folder / "pbr-training.json").read_text())
        if len(training["loss_samples"]) != args.iterations or len(training["camera_sequence"]) != args.iterations:
            raise ValueError(f"Incomplete or unpaired training sequence in {folder}")
        if args.batch_views == 1:
            if training["camera_sequence"] != expected:
                raise ValueError(f"Unexpected training camera sequence in {folder}")
        else:
            validate_batch(training, pool, args.batch_views, args.iterations)
            if label == "render":
                control = results["aov"]["training"]
                for key in ("camera_sequence", "batch_sources", "batch_digests"):
                    if training[key] != control[key]:
                        raise ValueError(f"Ray batches are not paired: {key}")
        weight = 0.0 if label == "aov" else args.weight
        required = {"render_weight": weight, "roughness_smooth_weight": 0.0,
                    "render_spp": args.spp if weight else 0, "iterations": args.iterations}
        if "train_pool" in training:
            required.update(train_pool=pool, train_frame_ids=args.train_frames,
                            render_space=args.space, material_parameterization=args.parameterization,
                            material_step_bound=args.bound if weight else 0.0)
        if "ray_batch_views" in training or args.batch_views > 1:
            required["ray_batch_views"] = args.batch_views
        if "cache_gain" in training or calibration:
            required["cache_gain"] = calibration["gain"] if calibration and label == "render" else None
        for key, value in required.items():
            if training[key] != value:
                raise ValueError(f"Unexpected {key} in {folder}")
        actual = PlyData.read(path)["vertex"].data
        if actual.shape != source.shape or actual.dtype.names != source.dtype.names:
            raise ValueError(f"Changed Gaussian count or PLY schema in {folder}")
        max_delta = {}
        for key in frozen:
            # Sigmoid/logit and quaternion normalization round trips in the PLY loader.
            np.testing.assert_allclose(actual[key], source[key], atol=2e-6, rtol=2e-6, equal_nan=False)
            max_delta[key] = float(np.max(np.abs(actual[key] - source[key])))
        for k in actual.dtype.names:
            if not np.isfinite(actual[k]).all():
                raise ValueError(f"Nonfinite {k} in {path}")
        results[label] = dict(training=training, sha256=sha256(path), frozen_max_abs_delta=max_delta)
    return results


def validate_batch(training, pool, views, steps):
    sources = training["batch_sources"]
    digests = training["batch_digests"]
    if len(sources) != steps or len(digests) != steps:
        raise ValueError("Incomplete ray batch metadata.")
    pool_set = set(pool)
    visited = set()
    for names, digest in zip(sources, digests):
        unique = set(names)
        if len(names) != views or len(unique) != views or not unique.issubset(pool_set):
            raise ValueError("Ray batch contains duplicate or non-training cameras.")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid ray batch SHA-256 digest.")
        visited.update(unique)
    if len(visited) != min(steps * views, len(pool)):
        raise ValueError("Scheduled ray batches did not cover the expected training cameras.")


def match_targets(dataset, target_root, image_dir=None):
    if image_dir is None:
        available = [d for d in ("Radiance-exr", "Image") if (target_root / d).is_dir()]
        if len(available) != 1:
            raise ValueError(f"Expected one radiance layout in {target_root}, found {available}")
        image_dir, = available
    source = json.loads((dataset / "transforms.json").read_text())
    target = json.loads((target_root / "transforms.json").read_text())
    for key in ("fx", "fy", "cx", "cy"):
        np.testing.assert_allclose(source[key], target[key], rtol=0, atol=1e-9)
    matches = {}
    for frame_id in FRAMES:
        entry, = [f for f in source["frames"][::8] if int(f["file_name"].split("-")[0]) == frame_id]
        matrix = np.asarray(entry["transform_matrix"])
        match, = [f for f in target["frames"] if np.allclose(f["transform_matrix"], matrix, rtol=0, atol=1e-7)]
        matches[entry["file_name"]] = target_root / image_dir / (match["file_name"] + ".exr")
    return matches


def score_a8(args, *, references=None):
    import torch
    from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IMAGE, UTILITIES_IO, UTILITY_FLIP, setup_torch_and_random

    setup_torch_and_random()
    if references is None:
        relit = match_targets(args.dataset, args.relit)
        references = {0: {f: args.dataset / "Image" / (f + ".exr") for f in relit}, 100: relit}
    results = {}
    for label in LABELS:
        results[label] = {}
        for scenario in (0, 100):
            folder = args.output / label / f"s{scenario}" / "2-pathtracing-spp64"
            records = {}
            for line in (folder / "_records.py").read_text().splitlines():
                if "=" in line:
                    name, value = line.split("=", 1)
                    records[name.strip()] = ast.literal_eval(value.strip())
            if list(references[scenario]) != records["frame_ids"] or not all(
                np.isfinite(v) and v < 1e-4 for v in records["decomposition_errors"]
            ):
                raise ValueError(f"Incomplete A8 run or invalid decomposition in {folder}")
            views = {}
            for i, (frame, path) in enumerate(references[scenario].items()):
                noisy, = folder.glob(f"{frame}_spp64_radiance_noisy*.exr")
                denoised, = folder.glob(f"{frame}_spp64_radiance_duration*_denoised*.exr")
                gt, raw, clean = [UTILITIES_IO.ReadExrImage(p)[:3].cuda() for p in (path, noisy, denoised)]
                if not (gt.shape == raw.shape == clean.shape and all(t.isfinite().all() for t in (gt, raw, clean))):
                    raise ValueError(f"Image mismatch or nonfinite input for {folder}/{frame}")
                gt_srgb, raw_srgb, clean_srgb = [UTILITIES_COLOUR.LinearToSrgb(t).clamp(0, 1) for t in (gt, raw, clean)]
                with torch.no_grad():
                    views[frame] = {
                        "noisy_psnr": UTILITIES_IMAGE.Psnr(raw_srgb, gt_srgb).item(),
                        "denoised_psnr": UTILITIES_IMAGE.Psnr(clean_srgb, gt_srgb).item(),
                        "denoised_lpips": UTILITIES_IMAGE.Lpips(clean_srgb, gt_srgb).item(),
                        "denoised_flip": float(UTILITY_FLIP.CalculateFlipValues(image_test=clean, image_reference=gt)[1]),
                        "seconds": records["durations"][i],
                        "decomposition_error": records["decomposition_errors"][i],
                    }
            results[label][str(scenario)] = {
                "per_view": views,
                "mean": {k: mean(v[k] for v in views.values()) for k in next(iter(views.values()))},
            }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "check", "evaluate", "score"])
    p.add_argument("output", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("iterations", type=int)
    p.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    p.add_argument("--relit", type=Path, default=Path("_data/kitchen-same-source/relit"))
    p.add_argument("--train-frames", default="1,105,201,305")
    p.add_argument("--weight", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--space", choices=["linear", "pq"], default="pq")
    p.add_argument("--spp", type=int, default=16)
    p.add_argument("--bound", type=float, default=0.0)
    p.add_argument("--parameterization", choices=["logits", "physical"], default="logits")
    p.add_argument("--cache-calibration", type=Path)
    p.add_argument("--batch-views", type=int, default=1)
    args = p.parse_args()
    args.frames = FRAMES
    if args.action == "prepare":
        prepare(args)
    elif args.action == "check":
        save(args.output / "training-check.json", check_checkpoints(args))
    elif args.action == "evaluate":
        evaluator = importlib.import_module("_scripts.evaluate-pbr-stage1")
        checkpoints = [("initial", args.initial)] + [(k, args.output / k / PLY) for k in LABELS]
        manifest = args.output / "experiment.json"
        calibration = json.loads(manifest.read_text()).get("cache_calibration") if manifest.exists() else None
        if calibration:
            checkpoints.extend([("raw_render", args.output / "render" / PLY),
                                ("cache_only", args.output / "aov" / PLY)])
            gains = {k: calibration["gain"] for k in ("render", "cache_only")}
            heldout = evaluator.evaluate(args, checkpoints, render_spp=64, cache_gains=gains)
        else:
            heldout = evaluator.evaluate(args, checkpoints, render_spp=64)
        heldout["cache_calibration"] = calibration
        save(args.output / "heldout.json", heldout)
        changes, passed = material_and_render_gates(heldout["metrics"])
        save(args.output / "screen.json", dict(**attribution(heldout["metrics"]),
                                               relative_change_percent=changes, passed=passed,
                                               promote_to_a8=all(passed.values())))
    else:
        a8 = score_a8(args)
        heldout = json.loads((args.output / "heldout.json").read_text())["metrics"]
        changes, passed = material_and_render_gates(heldout)
        delta_db = a8["render"]["100"]["mean"]["denoised_psnr"] - a8["aov"]["100"]["mean"]["denoised_psnr"]
        passed["relit_denoised_psnr"] = delta_db >= -0.2
        save(args.output / "scores.json", dict(**attribution(heldout), a8=a8, relative_change_percent=changes,
             relit_denoised_psnr_delta_db=delta_db, passed=passed, promote=all(passed.values())))


def attribution(metrics):
    if "raw_render" not in metrics:
        return {"scope": "material_only"}
    if "cache_only" not in metrics:
        raise ValueError("Missing cache-only ablation.")
    ablations = {}
    for label in ("raw_render", "cache_only"):
        changes, passed = material_and_render_gates(metrics, treatment_label=label)
        ablations[label] = {"relative_change_percent": changes, "passed": passed}
    return {"scope": "extended_cache_calibration", "ablations": ablations}


def material_and_render_gates(metrics, treatment_label="render"):
    changes, passed = {}, {}
    for metric, limit in (("linear_rgb_mae", -1), ("basecolor_linear_mae", 2),
                          ("roughness_mae", 2), ("roughness_boundary_mae", 5)):
        control, treatment = [metrics[k]["aggregate"][metric]["mae"] for k in ("aov", treatment_label)]
        changes[metric] = (treatment / control - 1) * 100
        passed[metric] = changes[metric] <= limit
    return changes, passed


if __name__ == "__main__":
    main()
