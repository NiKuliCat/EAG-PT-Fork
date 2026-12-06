"""Native EAG-PT rendering and paired HDR scoring on the eight A/B development cameras."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, LUMA, RGB
from _scripts.kitchen_render_comparison import sha256
from _scripts.metal_studio_fit import make_renderer, read
from _scripts.score_window_edit import psnr, srgb


DEV = tuple(f"{i:04d}-0184" for i in (2, 8, 12, 18, 28, 34, 38, 44))
LIGHTS = ("A", "B")
TRAINING = ("A", "AB")
VARIANTS = ("rgb_lambert", "rgb_arm", "rgb_arm_as_lambert")
METRICS = ("whole_mae", "srgb_psnr", "metal_mae", "highlight_mae", "highlight_luma_bias")
SETTINGS = dict(spp=64, bounces=7, sampler="Disney", nee=True, mis=True, roulette=False,
                shadow_tmin=.01, light_samples=1, emissive_threshold=.1,
                exclude_shadow_source=True, exclude_shadow_target=True,
                primary="denoised", reference_spp=512)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def make_trace(model, lambert):
    """Use the native seven-bounce comparison integrator and the repository HDR denoiser."""
    import torch
    from libraries.utilities import UTILITIES_IMAGE

    renderer = make_renderer(model)
    renderer.setPbrLambertShading(lambert)
    attributes = tuple(t.contiguous() for t in (
        model.positions, model.scales, model.quaternions, model.opacities, model.radiances,
        model.emissives, model.albedos, model.roughnesses, model.metallics))
    emitters = tuple(t.contiguous() for t in model.buildEmitterSamplingDistribution(
        emissive_threshold=SETTINGS["emissive_threshold"]))

    @torch.no_grad()
    def trace(cam, spp):
        h, w = cam.image_height, cam.image_width
        rays = cam.generateRays()
        origins, directions = rays.origins.contiguous(), rays.directions.contiguous()
        total = torch.zeros((h*w, 3), dtype=torch.float32, device=origins.device)
        direct, indirect, emission = (torch.zeros_like(total) for _ in range(3))
        shadow = torch.zeros((h*w, 1), dtype=torch.float32, device=origins.device)
        renderer.pathtracing(
            h, w, SETTINGS["bounces"], spp, True, SETTINGS["nee"], SETTINGS["mis"],
            SETTINGS["exclude_shadow_source"], SETTINGS["exclude_shadow_target"],
            SETTINGS["roulette"], 3, SETTINGS["light_samples"], SETTINGS["shadow_tmin"],
            *(t.data_ptr() for t in attributes), emitters[0].numel(),
            *(t.data_ptr() for t in emitters), origins.data_ptr(), directions.data_ptr(),
            total.data_ptr(), direct.data_ptr(), indirect.data_ptr(), emission.data_ptr(), shadow.data_ptr())
        raw = total.T.reshape(3, h, w)
        if not torch.isfinite(raw).all():
            raise ValueError(f"Non-finite native radiance for {cam.name}")
        denoised = UTILITIES_IMAGE.Denoise(image=raw)
        if not torch.isfinite(denoised).all():
            raise ValueError(f"Non-finite denoised radiance for {cam.name}")
        return raw, denoised

    return trace


def references(dataset):
    roots = {light: dataset/"loaders"/f"{light}_dev" for light in LIGHTS}
    inputs = Inputs()
    manifests = [read(inputs.track(root/"transforms.json")) for root in roots.values()]
    if manifests[0] != manifests[1] or tuple(f["file_name"] for f in manifests[0]["frames"]) != DEV:
        raise ValueError("Expected the same eight preregistered development poses under A and B")
    ground = {}
    for name in DEV:
        filename = name + ".exr"
        rgb = {light: inputs.exr(root/"Image"/filename, RGB) for light, root in roots.items()}
        emit = [inputs.exr(root/"Emit"/filename, "emitter") for root in roots.values()]
        depth = inputs.exr(roots["A"]/"Depth"/filename, "scalar")
        metallic = inputs.exr(roots["A"]/"Metallic"/filename, "scalar")
        roughness = inputs.exr(roots["A"]/"Roughness"/filename, "scalar")
        surface = (depth > 0) & (depth < 150) & (np.maximum(*emit) <= 1e-6)
        valid = surface & (inputs.exr(roots["A"]/"Valid"/filename, "scalar") > .999)
        metal = valid & (metallic > .999)
        if not metal.any():
            raise ValueError("No valid brushed-metal pixels in " + name)
        highlights = {}
        for light in LIGHTS:
            luminance = rgb[light] @ LUMA
            highlights[light] = metal & (luminance >= np.quantile(luminance[metal], .9))
        ground[name] = dict(rgb=rgb, surface=surface, valid=valid, metal=metal,
                            metallic=metallic, roughness=roughness, highlights=highlights)
    return ground, inputs.hashes


def image_scores(pred, frame, light):
    gt, metal, highlight = frame["rgb"][light], frame["metal"], frame["highlights"][light]
    residual = pred - gt
    mae = np.abs(residual).mean(axis=-1)
    return dict(whole_mae=float(mae.mean(dtype="f8")),
                srgb_psnr=psnr((srgb(pred)-srgb(gt))**2, np.ones_like(metal)),
                metal_mae=float(mae[metal].mean(dtype="f8")),
                highlight_mae=float(mae[highlight].mean(dtype="f8")),
                highlight_luma_bias=float((residual[highlight] @ LUMA).mean(dtype="f8")),
                metal_pixels=int(metal.sum()), highlight_pixels=int(highlight.sum()))


def highlight_response(pred_a, pred_b, frame):
    """Compare the registered A-to-B response only on B's reference metal highlights."""
    mask = frame["highlights"]["B"]
    truth = frame["rgb"]["B"][mask] - frame["rgb"]["A"][mask]
    pred = pred_b[mask] - pred_a[mask]
    true_luma = float((truth @ LUMA).mean(dtype="f8"))
    pred_luma = float((pred @ LUMA).mean(dtype="f8"))
    return dict(gt_delta_luma=true_luma, predicted_delta_luma=pred_luma,
                signed_response_bias=pred_luma-true_luma,
                rgb_response_mae=float(np.abs(pred-truth).mean(dtype="f8")),
                sign_matches=bool(np.sign(true_luma)==np.sign(pred_luma)))


def material_scores(cam, model, renderer, frame):
    from libraries.classes import Differentiable_EAG_OptiX_materialpass
    _, r, m = Differentiable_EAG_OptiX_materialpass(cam, renderer, model)
    rough, metallic = [t[0].detach().cpu().numpy() for t in (r, m)]
    if not np.isfinite(rough).all() or not np.isfinite(metallic).all():
        raise ValueError("Non-finite material pass for " + cam.name)
    metal, valid = frame["metal"], frame["valid"]
    prediction = (metallic > .5) & valid
    tp = int(np.count_nonzero(metal & prediction))
    union = int(np.count_nonzero(metal | prediction))
    return dict(valid_pixels=int(valid.sum()), metal_pixels=int(metal.sum()), predicted_metal=int(prediction.sum()),
                intersection=tp, union=union, metal_iou=tp/union, metal_recall=tp/int(metal.sum()),
                roughness_metal_mae=float(np.abs(rough[metal]-frame["roughness"][metal]).mean(dtype="f8")))


def fit_files(run, light_hashes, seed):
    files = {}
    sequence = None
    for training in TRAINING:
        for variant in VARIANTS[:2]:
            folder = run/"arms"/training/variant
            receipt = read(folder/"receipt.json")
            model = folder/"model.ply"
            source = receipt["source_sha256"]
            schedule = receipt["sequence"]
            if (receipt["variant"] != variant or receipt["seed"] != seed or source != light_hashes["A"]
                    or receipt["light_B_sha256"] != light_hashes["B"] or receipt["training_lights"] != list(training)
                    or sha256(model) != receipt["output_sha256"] or len(schedule) != 800):
                raise ValueError(f"Inconsistent fit evidence for {training}/{variant}")
            freeze = read(folder/"panel-freeze.json")
            if not freeze["all_panel_properties_bitwise"] or freeze["output_sha256"] != receipt["output_sha256"]:
                raise ValueError(f"Missing frozen panel verification for {training}/{variant}")
            expected = Counter(A=400) if training == "A" else Counter(A=200, B=200)
            for phase in (schedule[:400], schedule[400:]):
                if Counter(row[1] for row in phase) != expected:
                    raise ValueError(f"Unbalanced phase under {training}/{variant}")
            cameras = [row[0] for row in schedule]
            if len(set(cameras)) != 32 or set(cameras).intersection(DEV):
                raise ValueError("Unexpected training identities")
            if sequence is not None and cameras != sequence:
                raise ValueError("Unpaired training camera order")
            sequence = cameras
            files[training, variant] = (model, sha256(folder/"receipt.json"), receipt["output_sha256"])
    return files


def render_one(cam, trace, folder, signature):
    """Publish the two predictions before the resume receipt; reject stale inputs."""
    from libraries.utilities import UTILITIES_IO
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    outputs = {key: folder/(key+".exr") for key in ("noisy", "denoised")}
    path = folder/"receipt.json"
    if path.exists():
        receipt = read(path)
        if receipt["signature"] != signature or receipt["sha256"] != {k: sha256(p) for k, p in outputs.items()}:
            raise ValueError(f"Inputs or native prediction changed under {folder}")
        return outputs
    torch.cuda.synchronize()
    start = time.perf_counter()
    pair = trace(cam, SETTINGS["spp"])
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    for tensor, path_exr in zip(pair, outputs.values()):
        temp = path_exr.with_suffix(".partial.exr")
        UTILITIES_IO.SaveExrImage(tensor, temp)
        # Decode before publishing. A successful OpenCV call is insufficient proof of a valid EXR.
        img = Inputs().exr(temp, RGB)
        if img.shape != (cam.image_height, cam.image_width, 3):
            raise ValueError(f"Unexpected prediction shape {img.shape}")
        temp.replace(path_exr)
    write_json(path, dict(signature=signature, seconds=elapsed, sha256={k: sha256(p) for k, p in outputs.items()}))
    return outputs


def matched_delta(first, second, metric):
    deltas = np.array([first[n][metric]-second[n][metric] for n in DEV])
    draws = np.random.default_rng(101).integers(0, len(deltas), size=(5000, len(deltas)))
    return dict(mean=float(deltas.mean()), ci95=np.quantile(deltas[draws].mean(axis=1), [.025,.975]).tolist(),
                lower=int((deltas < 0).sum()), higher=int((deltas > 0).sum()),
                per_camera=dict(zip(DEV, deltas.tolist())))


def aggregate(rows, materials):
    averages, comparisons = {}, {}
    for key, by_camera in rows.items():
        keys = list(METRICS)
        if key.endswith("/B"):
            keys.extend(("response_mae", "metal_response_mae"))
        averages[key] = {metric:float(np.mean([by_camera[n][metric] for n in DEV])) for metric in keys}
    for light in LIGHTS:
        pairs = [(f"{training}/rgb_arm", f"{training}/{control}") for training in TRAINING
                 for control in ("rgb_lambert", "rgb_arm_as_lambert")]
        pairs.extend((f"AB/{v}", f"A/{v}") for v in VARIANTS[:2])
        for a,b in pairs:
            left, right = a+"/"+light, b+"/"+light
            comparisons[f"{left} minus {right}"] = {
                metric:matched_delta(rows[left], rows[right], metric) for metric in averages[left]}
        # Illumination-by-material interaction: improvement on adding B for PBR, minus that for Lambert.
        within = {}
        for variant in VARIANTS[:2]:
            ab, a = [rows[f"{tr}/{variant}/{light}"] for tr in ("AB","A")]
            within[variant] = {n:{k:ab[n][k]-a[n][k] for k in averages[f"AB/{variant}/{light}"]} for n in DEV}
        comparisons[f"interaction/{light}"] = {key:matched_delta(within["rgb_arm"], within["rgb_lambert"], key)
                                                for key in averages["AB/rgb_arm/"+light]}
    mat = {arm:{k:float(np.mean([frames[n][k] for n in DEV])) for k in ("metal_iou","metal_recall","roughness_metal_mae")}
           for arm,frames in materials.items()}
    responses = {}
    for key, frames in rows.items():
        if key.endswith("/B"):
            values = [frames[n]["highlight_response"] for n in DEV]
            means = {k:float(np.mean([r[k] for r in values])) for k in (
                "gt_delta_luma","predicted_delta_luma","signed_response_bias","rgb_response_mae")}
            responses[key] = dict(**means, matching_cameras=sum(r["sign_matches"] for r in values),
                                  cameras=len(values))
    return dict(metrics=averages, paired=comparisons, material_means=mat, highlight_response=responses)


def review_image(root, ground):
    """Select a dev camera by GT metal coverage and a crop by GT mask, independent of predictions."""
    from PIL import Image, ImageDraw
    name = sorted(DEV, key=lambda n: (int(ground[n]["metal"].sum()), n))[len(DEV)//2]
    mask = ground[name]["metal"]
    size = 136
    sat = np.pad(mask.astype("i4"), ((1,0),(1,0))).cumsum(0).cumsum(1)
    counts = sat[size:,size:] - sat[:-size,size:] - sat[size:,:-size] + sat[:-size,:-size]
    y,x = map(int, np.unravel_index(counts.argmax(), counts.shape))
    columns = ["GT", "A/rgb_lambert", "A/rgb_arm", "AB/rgb_lambert", "AB/rgb_arm"]
    tile = 246
    panel = Image.new("RGB", (len(columns)*tile, 2*(tile+28)), "white")
    draw = ImageDraw.Draw(panel)
    inp = Inputs()
    for i,light in enumerate(LIGHTS):
        for j,col in enumerate(columns):
            im = ground[name]["rgb"][light] if col == "GT" else inp.exr(
                root/"predictions"/col/light/name/"denoised.exr", RGB)
            crop = np.maximum(im[y:y+size,x:x+size], 0)
            pixels = np.rint(255*srgb(crop/(1+crop))).astype("u1")
            top = i*(tile+28)
            panel.paste(Image.fromarray(pixels).resize((tile,tile),Image.Resampling.BILINEAR), (j*tile,top+28))
            draw.text((j*tile+4,top+6), f"{name}  {light}  {col}", fill="black")
    panel.save(root/"metal-dev.png")
    return dict(name=name, xywh=[x,y,size,size], metal_pixels=int(counts[y,x]),
                camera_selection="upper median GT metal coverage", crop_selection="maximum GT metal support",
                display="same component-wise Reinhard then sRGB", sha256=sha256(root/"metal-dev.png"))


def run_score(dataset, run, lights, seed):
    import torch
    import eag_pt_tracer_optix
    from libraries.classes import EmissionAwareGaussians
    from libraries.utilities import setup_torch_and_random
    from _scripts.modern_kitchen_fit import rgb_cameras, condition_model

    setup_torch_and_random()
    root = run/f"dev-score-seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    ground, gt_hashes = references(dataset)
    ref_hash = hashlib.sha256(json.dumps(gt_hashes,sort_keys=True).encode()).hexdigest()
    cameras = rgb_cameras(dataset, "A", "dev")
    if set(cameras) != set(DEV):
        raise ValueError("Native rendering camera set differs from the A/B scoring set")
    light_hashes = {l:sha256(lights/(l+".ply")) for l in LIGHTS}
    fits = fit_files(run, light_hashes, seed)
    lamps = {l:EmissionAwareGaussians.LoadPly(lights/(l+".ply")) for l in LIGHTS}
    for field in ("positions","scales","quaternions","opacities","emissives"):
        if not torch.equal(getattr(lamps["A"],field), getattr(lamps["B"],field)):
            raise ValueError("A/B lamps differ in "+field)
    provenance = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                      score_source=sha256(Path(__file__)), native_sha256=sha256(Path(eag_pt_tracer_optix.__file__)),
                      device=torch.cuda.get_device_name(), seed=seed, settings=SETTINGS,
                      dev_gt_sha256=ref_hash)
    write_json(root/"reference-sha256.json", gt_hashes)
    rows, materials = {}, {}
    for training in TRAINING:
        for variant in VARIANTS:
            origin = "rgb_arm" if variant == "rgb_arm_as_lambert" else variant
            model_path, receipt_hash, model_hash = fits[training, origin]
            trained = EmissionAwareGaussians.LoadPly(model_path)
            if not torch.equal(trained.positions,lamps["A"].positions) or not torch.equal(trained.radiances,lamps["A"].radiances):
                raise ValueError(f"{model_path} lost the A lighting or geometry")
            arm = f"{training}/{variant}"
            if variant != "rgb_arm_as_lambert":
                renderer = make_renderer(trained)
                with torch.no_grad():
                    materials[arm] = {n:material_scores(cameras[n], trained, renderer, ground[n]) for n in DEV}
                del renderer
            input_images = Inputs()
            for light in LIGHTS:
                key = f"{arm}/{light}"
                rows[key] = {}
                model = condition_model(trained, lamps[light].radiances)
                trace = make_trace(model, variant != "rgb_arm")
                for n in DEV:
                    sig = dict(**provenance, fit_sha256=receipt_hash, model_sha256=model_hash,
                               light_sha256=light_hashes[light], shader=variant, name=n)
                    paths = render_one(cameras[n], trace, root/"predictions"/key/n, sig)
                    pred = input_images.exr(paths["denoised"], RGB)
                    row = image_scores(pred, ground[n], light)
                    row["noisy"] = image_scores(input_images.exr(paths["noisy"], RGB), ground[n], light)
                    if light == "B":
                        a = input_images.exr(root/"predictions"/arm/"A"/n/"denoised.exr", RGB)
                        row["highlight_response"] = highlight_response(a, pred, ground[n])
                        diff = (pred-a) - (ground[n]["rgb"]["B"]-ground[n]["rgb"]["A"])
                        for metric, mask in (("response_mae","surface"), ("metal_response_mae","metal")):
                            row[metric] = float(np.abs(diff[ground[n][mask]]).mean(dtype="f8"))
                    rows[key][n] = row
                print("MODERN KITCHEN DEV", key, len(rows[key]), flush=True)
                del trace
    write_json(root/"per-view.json", rows)
    write_json(root/"materials.json", materials)
    result = aggregate(rows, materials)
    result.update(provenance=provenance, frames=DEV, lights=light_hashes, review=review_image(root, ground),
                  fit_receipts={f"{k[0]}/{k[1]}":r[1] for k,r in fits.items()},
                  models={f"{k[0]}/{k[1]}":r[2] for k,r in fits.items()},
                  per_view_sha256=sha256(root/"per-view.json"), materials_sha256=sha256(root/"materials.json"),
                  uncertainty="Paired development-camera bootstrap (5000 resamples), one trained seed. Equal camera weights.",
                  material_note="Lambert optimizes only base color; its roughness and metallic fields are initialization controls.",
                  highlight="Per-camera and per-light GT luminance >= metallic-pixel 90th percentile. Bias = predicted minus reference.",
                  highlight_response_definition="Use B GT highlight pixels for the A and B images at each fixed camera pose. Denoised predicted and native GT mean Rec.709 luminance changes (B minus A), their signed difference, RGB change MAE, and equality of three-way signs (-1/0/+1).",
                  supervision="A/B development references after fit. Model initialization from A training RGBD.")
    write_json(root/"results.json", result)
    print("MODERN KITCHEN DEVELOPMENT COMPLETE", root/"results.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lights", type=Path)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    run_score(args.dataset, args.run, args.lights or args.run/"lights", args.seed)


if __name__ == "__main__":
    main()
