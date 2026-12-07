"""Official B0 rendering and seed-paired scoring for the Modern Kitchen A/B development set."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB
from _scripts.kitchen_render_comparison import sha256
from _scripts.metal_studio_fit import read
from _scripts.modern_kitchen_score import (
    DEV, LIGHTS, METRICS, SETTINGS, TRAINING, VARIANTS, highlight_response,
    image_scores, references, render_one, write_json,
)
from _scripts.official_diffuse_reference import COMMIT


SEEDS = (101, 202, 303)
OFFICIAL_NATIVE = "f345e82f309241e6ed56f8ce3c74f9206482163ea21721b7992e0dbfe150d20f"
RESPONSE_METRICS = ("response_mae", "metal_response_mae")


def official_trace(model, native):
    import torch
    from libraries.utilities import UTILITIES_IMAGE

    renderer = native.SampleRenderer()
    verts, indices = model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    verts, indices = verts.contiguous(), indices.contiguous()
    renderer.buildAccel(len(verts), verts.data_ptr(), len(indices), indices.data_ptr())
    attrs = [x.contiguous() for x in (model.positions, model.scales, model.quaternions,
                                      model.opacities, model.radiances, model.emissives, model.albedos)]

    @torch.no_grad()
    def trace(cam, spp):
        h, w = cam.image_height, cam.image_width
        rays = cam.generateRays()
        origins, directions = rays.origins.contiguous(), rays.directions.contiguous()
        rgb = torch.zeros((h*w, 3), device=origins.device, dtype=torch.float32)
        renderer.pathtracing(h, w, SETTINGS["bounces"], spp, *(t.data_ptr() for t in attrs),
                             origins.data_ptr(), directions.data_ptr(), rgb.data_ptr())
        raw = rgb.T.reshape(3, h, w)
        clean = UTILITIES_IMAGE.Denoise(image=raw)
        if not torch.isfinite(raw).all() or not torch.isfinite(clean).all():
            raise ValueError(f"Non-finite B0 rendering in {cam.name}")
        return raw, clean

    return trace


def run_b0(args):
    bundle = args.bundle.resolve()
    if (bundle/"source-commit.txt").read_text().strip() != COMMIT:
        raise ValueError("Expected the archived official EAG-PT bundle")
    # Use the baseline Gaussian loader, renderer and denoiser in this fresh process.
    sys.path[:0] = [str(bundle/"lib"), str(bundle/"EAG-PT")]
    import torch
    import eag_pt_tracer_optix as native
    import libraries.classes as classes
    import libraries.utilities as utilities
    from _scripts.modern_kitchen_fit import condition_model, rgb_cameras

    for module in (native, classes, utilities):
        if not Path(module.__file__).resolve().is_relative_to(bundle):
            raise ValueError(f"Module outside the official bundle: {module.__file__}")
    fit = read(args.baseline/"receipt.json")
    model_path = args.baseline/"model.ply"
    light_hashes = {l: sha256(args.lights/(l+".ply")) for l in LIGHTS}
    native_hash = sha256(Path(native.__file__))
    if (native_hash != OFFICIAL_NATIVE or hasattr(native.SampleRenderer, "materialpass") or fit["source_commit"] != COMMIT or
            native_hash != fit["native_sha256"] or sha256(model_path) != fit["output_sha256"] or
            light_hashes["A"] != fit["source_sha256"] or
            sha256(args.lights/"receipt.json") != fit["panel_receipt_sha256"]):
        raise ValueError("Official native module or model does not match the baseline training receipt")
    utilities.setup_torch_and_random()
    ground, hashes = references(args.dataset)
    gt_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cameras = rgb_cameras(args.dataset, "A", "dev")
    if tuple(cameras) != DEV:
        raise ValueError("B0 development camera order changed")
    trained = classes.EmissionAwareGaussians.LoadPly(model_path)
    write_json(args.output/"reference-sha256.json", hashes)
    provenance = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      source_commit=COMMIT, native_sha256=native_hash, score_source=sha256(Path(__file__)),
                      common_score_source=sha256(Path(sys.modules[image_scores.__module__].__file__)),
                      device=torch.cuda.get_device_name(), dev_gt_sha256=gt_hash,
                      fit_sha256=sha256(args.baseline/"receipt.json"), model_sha256=fit["output_sha256"],
                      spp=SETTINGS["spp"], bounces=SETTINGS["bounces"], reference_spp=SETTINGS["reference_spp"],
                      shader="archived official diffuse integrator; original sampling and denoiser")
    rows, timings = {}, {}
    images = Inputs()
    for light in LIGHTS:
        lamp_model = classes.EmissionAwareGaussians.LoadPly(args.lights/(light+".ply"))
        for field in ("positions", "scales", "quaternions", "opacities", "emissives"):
            if not torch.equal(getattr(trained, field), getattr(lamp_model, field)):
                raise ValueError(f"Prepared light differs from baseline in {field}")
        if light == "A" and not torch.equal(trained.radiances, lamp_model.radiances):
            raise ValueError("Official B0 does not preserve A radiance")
        trace = official_trace(condition_model(trained, lamp_model.radiances), native)
        rows[light], timings[light] = {}, {}
        for n in DEV:
            folder = args.output/"predictions"/light/n
            sig = dict(**provenance, light=light, light_sha256=light_hashes[light], name=n)
            paths = render_one(cameras[n], trace, folder, sig)
            pred = images.exr(paths["denoised"], RGB)
            row = image_scores(pred, ground[n], light)
            row["noisy"] = image_scores(images.exr(paths["noisy"], RGB), ground[n], light)
            if light == "B":
                a = images.exr(args.output/"predictions"/"A"/n/"denoised.exr", RGB)
                row["highlight_response"] = highlight_response(a, pred, ground[n])
                diff = (pred-a) - (ground[n]["rgb"]["B"]-ground[n]["rgb"]["A"])
                for metric, mask in zip(RESPONSE_METRICS, ("surface", "metal")):
                    row[metric] = float(np.abs(diff[ground[n][mask]]).mean(dtype="f8"))
            rows[light][n] = row
            timings[light][n] = read(folder/"receipt.json")["seconds"]
        print("OFFICIAL B0 DEV", light, len(rows[light]), flush=True)
    write_json(args.output/"per-view.json", rows)
    metrics = {light: {k: float(np.mean([rows[light][n][k] for n in DEV]))
                       for k in metrics_for(light)} for light in LIGHTS}
    write_json(args.output/"results.json", dict(provenance=provenance, frames=DEV, lights=light_hashes,
               metrics=metrics, seconds=timings, per_view_sha256=sha256(args.output/"per-view.json")))


def metrics_for(light):
    return METRICS + (RESPONSE_METRICS if light == "B" else ())


def paired_summary(deltas):
    """Pool paired seeds within each camera, then resample the eight camera clusters."""
    values = np.asarray(deltas, dtype=np.float64)
    if values.shape != (len(SEEDS), len(DEV)) or not np.isfinite(values).all():
        raise ValueError("Incomplete or nonfinite matrix for paired seed/camera metrics")
    per_camera = values.mean(axis=0)
    per_seed = values.mean(axis=1)
    draws = np.random.default_rng(101).integers(0, len(DEV), size=(5000, len(DEV)))
    # The data release uses four trajectories of 12 consecutive source camera IDs.
    tracks = np.array([int(n.split("-")[0]) // 12 for n in DEV])
    if np.bincount(tracks, minlength=4).tolist() != [2, 2, 2, 2]:
        raise ValueError("Expected two development cameras in each of the four registered trajectories")
    omissions = {i: float(per_camera[tracks != i].mean()) for i in range(4)}
    return dict(mean=float(values.mean()), per_seed=dict(zip(SEEDS, per_seed.tolist())),
                per_camera=dict(zip(DEV, per_camera.tolist())), lower_seeds=int(sum(per_seed < 0)),
                lower_cameras=int(sum(per_camera < 0)),
                higher_seeds=int(sum(per_seed > 0)), higher_cameras=int(sum(per_camera > 0)),
                ci95=np.quantile(per_camera[draws].mean(axis=1), [.025, .975]).tolist(),
                by_trajectory={i: float(per_camera[tracks == i].mean()) for i in range(4)},
                leave_one_trajectory_out=omissions,
                leave_one_trajectory_range=[min(omissions.values()), max(omissions.values())])


def read_scored(folder):
    result = read(folder/"results.json")
    if tuple(result["frames"]) != DEV or result["per_view_sha256"] != sha256(folder/"per-view.json"):
        raise ValueError(f"Invalid frame evidence in {folder}")
    raw_refs = read(folder/"reference-sha256.json")
    if hashlib.sha256(json.dumps(raw_refs, sort_keys=True).encode()).hexdigest() != result["provenance"]["dev_gt_sha256"]:
        raise ValueError(f"Reference evidence differs in {folder}")
    # The original reference signature includes absolute paths. Relocated identical bytes stay comparable.
    refs = {p.replace("\\", "/").split("/loaders/")[-1]: h for p, h in raw_refs.items()}
    if len(refs) != 66 or any(not (k.startswith("A_dev/") or k.startswith("B_dev/")) for k in refs):
        raise ValueError(f"Unexpected reference manifest in {folder}")
    return result, read(folder/"per-view.json"), refs


def aggregate(args):
    b0dir = args.repeats/"b0-dev"
    baseline, baseline_rows, reference = read_scored(b0dir)
    fit = read(args.repeats/"b0"/"receipt.json")
    proof = baseline["provenance"]
    if (proof["fit_sha256"] != sha256(args.repeats/"b0"/"receipt.json") or
            proof["source_commit"] != COMMIT or proof["model_sha256"] != fit["output_sha256"]):
        raise ValueError("B0 scoring provenance differs from training")
    runs, rows, material, costs = {}, {}, {}, {}
    result_hashes = {"b0": sha256(b0dir/"results.json")}
    for seed in SEEDS:
        run = args.round1 if seed == 101 else args.repeats/f"seed{seed}"
        folder = run/f"dev-score-seed{seed}"
        result, by_arm, refs = read_scored(folder)
        prov = result["provenance"]
        if (reference != refs or prov["seed"] != seed or prov["settings"] != SETTINGS or
                result["lights"] != baseline["lights"] or prov["score_source"] != proof["common_score_source"] or
                prov["device"] != proof["device"] or
                (seed != 101 and prov["native_sha256"] != runs[101]["provenance"]["native_sha256"])):
            raise ValueError(f"Scoring input or settings changed at seed {seed}")
        for tr in TRAINING:
            for v in VARIANTS[:2]:
                arm = tr+"/"+v
                subdir = run/"arms"/tr/v
                rec = read(subdir/"receipt.json")
                if (rec["seed"] != seed or rec["variant"] != v or rec["training_lights"] != list(tr) or
                        sha256(subdir/"receipt.json") != result["fit_receipts"][arm] or
                        rec["output_sha256"] != result["models"][arm] or
                        rec["source_sha256"] != fit["source_sha256"] or
                        rec["panel_receipt_sha256"] != fit["panel_receipt_sha256"] or
                        rec["transforms_sha256"] != fit["transforms_sha256"] or
                        rec["steps_per_phase"] != 400 or rec["spp"] != 16 or rec["lr"] != .01 or
                        not rec["fixed_proposal"] or rec["native_singlebounce_seed"] != 0):
                    raise ValueError(f"Unpaired fit at {seed}/{arm}")
                costs.setdefault(arm, {})[seed] = read(subdir/"panel-freeze.json")["material_fit_wall_s"]
        for key, view_rows in by_arm.items():
            light = key.split("/")[-1]
            if tuple(view_rows) != DEV:
                raise ValueError(f"Unexpected camera order in {seed}/{key}")
            for name in DEV:
                for count in ("metal_pixels", "highlight_pixels"):
                    if view_rows[name][count] != baseline_rows[light][name][count]:
                        raise ValueError(f"Different ROI for {seed}/{key}/{name}")
        runs[seed], rows[seed] = result, by_arm
        material[seed] = result["material_means"]
        result_hashes[seed] = sha256(folder/"results.json")

    def values(key, metric):
        if key.startswith("b0/"):
            view_rows = baseline_rows[key.split("/")[-1]]
            return np.tile([view_rows[n][metric] for n in DEV], (len(SEEDS), 1))
        return np.array([[rows[s][key][n][metric] for n in DEV] for s in SEEDS])

    contrasts, averages = {}, {}
    for light in LIGHTS:
        keys = [f"{tr}/{v}/{light}" for tr in TRAINING for v in VARIANTS] + ["b0/"+light]
        for key in keys:
            averages[key] = {k: float(values(key, k).mean()) for k in metrics_for(light)}
        pairs = [(f"{tr}/rgb_arm/{light}", f"{tr}/{v}/{light}") for tr in TRAINING
                 for v in ("rgb_lambert", "rgb_arm_as_lambert")]
        pairs += [(f"AB/{v}/{light}", f"A/{v}/{light}") for v in VARIANTS[:2]]
        pairs += [(f"A/{v}/{light}", "b0/"+light) for v in VARIANTS[:2]]
        for left, right in pairs:
            contrasts[left+" minus "+right] = {k: paired_summary(values(left,k)-values(right,k))
                                                for k in metrics_for(light)}
        contrasts["interaction/"+light] = {k: paired_summary(
            (values(f"AB/rgb_arm/{light}",k) - values(f"A/rgb_arm/{light}",k)) -
            (values(f"AB/rgb_lambert/{light}",k) - values(f"A/rgb_lambert/{light}",k)))
            for k in metrics_for(light)}
    summary = dict(seeds=SEEDS, frames=DEV, metrics=averages, paired=contrasts,
                   per_seed_metrics={s:r["metrics"] for s,r in runs.items()}, material_means=material,
                   highlight_response={s:r["highlight_response"] for s,r in runs.items()},
                   fit_wall_seconds=costs, b0_fit=fit, b0_dev=baseline,
                   score_receipts_sha256=result_hashes,
                   commits={s:r["provenance"]["commit"] for s,r in runs.items()},
                   models={s:r["models"] for s,r in runs.items()},
                   interpretation="A/B development only. Pair fits within seed, average over seeds, then "
                   "bootstrap 8 cameras 5000 times; no seed-independent confidence claim. "
                   "Official B0 is a single fixed reference, reused for all three comparisons. "
                   "A-only vs B0 matches training inputs, with distinct official and proposed training and integrators.")
    write_json(args.repeats/"development-summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    b0 = modes.add_parser("b0")
    for field in ("dataset", "baseline", "lights", "output", "bundle"):
        b0.add_argument("--"+field, type=Path, required=True)
    agg = modes.add_parser("aggregate")
    for field in ("round1", "repeats"):
        agg.add_argument("--"+field, type=Path, required=True)
    args = p.parse_args()
    if args.mode == "b0":
        run_b0(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
