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
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def check_checkpoints(args):
    from plyfile import PlyData

    source = PlyData.read(args.initial)["vertex"].data
    rng = random.Random(0)
    expected = [rng.choice([1, 105, 201, 305]) for _ in range(args.iterations)]
    frozen = [k for k in source.dtype.names if not (k.startswith("albedos_") or k == "roughnesses")]
    results = {}
    for label in LABELS:
        folder = args.output / label
        path = folder / PLY
        training = json.loads((folder / "pbr-training.json").read_text())
        ids = [int(Path(name).name.split("-")[0]) for name in training["camera_sequence"]]
        if ids != expected or len(training["loss_samples"]) != len(expected):
            raise ValueError(f"Incomplete or unpaired training sequence in {folder}")
        weight = 0.0 if label == "aov" else 0.01
        if (training["render_weight"], training["roughness_smooth_weight"]) != (weight, 0.0):
            raise ValueError(f"Unexpected loss weights in {folder}")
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


def match_targets(dataset, target_root):
    source = json.loads((dataset / "transforms.json").read_text())
    target = json.loads((target_root / "transforms.json").read_text())
    for key in ("fx", "fy", "cx", "cy"):
        np.testing.assert_allclose(source[key], target[key], rtol=0, atol=1e-9)
    matches = {}
    for frame_id in FRAMES:
        entry, = [f for f in source["frames"][::8] if int(f["file_name"].split("-")[0]) == frame_id]
        matrix = np.asarray(entry["transform_matrix"])
        match, = [f for f in target["frames"] if np.allclose(f["transform_matrix"], matrix, rtol=0, atol=1e-7)]
        matches[entry["file_name"]] = target_root / "Radiance-exr" / (match["file_name"] + ".exr")
    return matches


def score_a8(args):
    import torch
    from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IMAGE, UTILITIES_IO, UTILITY_FLIP, setup_torch_and_random

    setup_torch_and_random()
    relit = match_targets(args.dataset, args.relit)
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
            if list(relit) != records["frame_ids"] or not all(
                np.isfinite(v) and v < 1e-4 for v in records["decomposition_errors"]
            ):
                raise ValueError(f"Incomplete A8 run or invalid decomposition in {folder}")
            views = {}
            for i, (frame, relit_path) in enumerate(relit.items()):
                path = relit_path if scenario else args.dataset / "Image" / (frame + ".exr")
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
    p.add_argument("action", choices=["check", "evaluate", "score"])
    p.add_argument("output", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("iterations", type=int)
    p.add_argument("--dataset", type=Path, default=Path("data/dataset-kitchen"))
    p.add_argument("--relit", type=Path, default=Path("_data/Blender/kitchen-relighted"))
    args = p.parse_args()
    args.frames = FRAMES
    if args.action == "check":
        save(args.output / "training-check.json", check_checkpoints(args))
    elif args.action == "evaluate":
        evaluator = importlib.import_module("_scripts.evaluate-pbr-stage1")
        checkpoints = [("initial", args.initial)] + [(k, args.output / k / PLY) for k in LABELS]
        save(args.output / "heldout.json", evaluator.evaluate(args, checkpoints, render_spp=64))
    else:
        a8 = score_a8(args)
        heldout = json.loads((args.output / "heldout.json").read_text())["metrics"]
        changes, passed = {}, {}
        for metric, limit in (("linear_rgb_mae", -1), ("basecolor_linear_mae", 2),
                              ("roughness_mae", 2), ("roughness_boundary_mae", 5)):
            control, treatment = [heldout[k]["aggregate"][metric]["mae"] for k in LABELS]
            changes[metric] = (treatment / control - 1) * 100
            passed[metric] = changes[metric] <= limit
        delta_db = a8["render"]["100"]["mean"]["denoised_psnr"] - a8["aov"]["100"]["mean"]["denoised_psnr"]
        passed["relit_denoised_psnr"] = delta_db >= -0.2
        save(args.output / "scores.json", dict(a8=a8, relative_change_percent=changes,
             relit_denoised_psnr_delta_db=delta_db, passed=passed, promote=all(passed.values())))


if __name__ == "__main__":
    main()
