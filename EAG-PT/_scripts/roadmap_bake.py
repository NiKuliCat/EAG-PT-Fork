"""Generate registered fixed-light teachers, fit radiance, or measure an exported baked model."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from libraries.bake_teachers import digest, teacher_paths
from libraries.camera_splits import load_camera_split
from libraries.classes import Differentiable_EAG_OptiX_nobounce, EAGNvsDataset, EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.radiance_bake import build_renderer, train_radiance
from libraries.utilities import UTILITIES_IO, setup_torch_and_random
from _scripts.score_window_edit import perceptual_scores, psnr, srgb
from _scripts.diagnose_kitchen_relighting import registered_name


def image_metrics(a, b):
    return {"linear_mae": float(np.abs(a-b).mean(dtype=np.float64)),
            "srgb_psnr": psnr((srgb(a)-srgb(b))**2, np.ones(a.shape[:2],dtype=bool)),
            **perceptual_scores(a, b)}


def array(image):
    return image[:3].detach().cpu().permute(1,2,0).numpy()


def measure(model, cameras, teacher_images, out):
    renderer = build_renderer(model)
    attrs = [t.contiguous() for t in (model.positions, model.scales, model.quaternions, model.opacities,
                                        model.radiances, model.emissives, model.albedos)]
    kernel, end_to_end, quality = [], [], {}
    watch = time.perf_counter()
    with torch.no_grad():
        for camera, teacher in zip(cameras, teacher_images, strict=True):
            pred = Differentiable_EAG_OptiX_nobounce(camera, renderer, model)[0].image_radiance
            if not torch.isfinite(pred).all():
                raise ValueError(f"Nonfinite baked render {camera.name}")
            a, b, gt = [array(t) for t in (pred, teacher, camera.gt_image_radiance_rgb_linear_premultiplied)]
            quality[camera.name] = {"baked_to_teacher": image_metrics(a,b), "baked_to_gt": image_metrics(a,gt),
                                    "teacher_to_gt": image_metrics(b,gt)}
            UTILITIES_IO.SaveExrImage(pred, out/"predictions"/(camera.name+".exr"))
        io_scoring_seconds = time.perf_counter()-watch
        active = subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"],
                                capture_output=True,text=True).stdout.strip().splitlines()
        for _ in range(5):
            Differentiable_EAG_OptiX_nobounce(cameras[0], renderer, model)
        torch.cuda.synchronize()
        for repeat in range(10):
            for camera in cameras:
                h, w = camera.image_height, camera.image_width
                rays = camera.generateRays()
                outputs = [torch.empty((h*w, c), device="cuda", dtype=dtype) for c,dtype in
                           ((1,torch.int32),(1,torch.float32),(1,torch.float32),(3,torch.float32),
                            (3,torch.float32),(1,torch.float32),(3,torch.float32))]
                o, d = rays.origins.contiguous(), rays.directions.contiguous()
                ptrs = [t.data_ptr() for t in (*attrs, o, d, *outputs)]
                torch.cuda.synchronize()
                start = time.perf_counter()
                renderer.nobounce(h, w, *ptrs)
                torch.cuda.synchronize()
                kernel.append(1000*(time.perf_counter()-start))
                start = time.perf_counter()
                Differentiable_EAG_OptiX_nobounce(camera, renderer, model)
                torch.cuda.synchronize()
                end_to_end.append(1000*(time.perf_counter()-start))
    def times(series):
        return {"p50_ms":float(np.percentile(series,50)),"p95_ms":float(np.percentile(series,95)),
                "fps":1000/float(np.mean(series)),"samples":len(series)}
    means = {k:{m:float(np.mean([r[k][m] for r in quality.values()])) for m in next(iter(quality.values()))[k]}
             for k in next(iter(quality.values()))}
    timing = times(end_to_end)
    delta = means["baked_to_gt"]["srgb_psnr"]-means["teacher_to_gt"]["srgb_psnr"]
    return {"views":quality, "means":means,"psnr_difference_db":delta, "kernel":times(kernel),"end_to_end":timing,
            "sample_order":[c.name for c in cameras], "raw_kernel_ms":kernel, "raw_end_to_end_ms":end_to_end,
            "other_gpu_process_check":active, "scoring_and_save_seconds":io_scoring_seconds,
            "p95_passed":timing["p95_ms"]<=33.3, "quality_passed":delta>=-1.}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["teacher","fit","measure"])
    for arg in ("dataset","manifest","edited","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--teachers",type=Path)
    p.add_argument("--ground-truth",type=Path,help="Registered RGB reference under the edited illumination")
    p.add_argument("--baked",type=Path)
    p.add_argument("--subset",choices=["train","dev","test","smoke","representatives"],required=True)
    p.add_argument("--dev-names",type=Path,help="JSON array of preselected development cameras")
    p.add_argument("--lr",type=float,default=.01)
    p.add_argument("--scale-hdr-step", action="store_true", help="Scale Adam displacement by initial HDR amplitude")
    p.add_argument("--spp",type=int,default=64)
    p.add_argument("--scenario",type=int,required=True)
    args = p.parse_args()
    if args.mode == "fit" and args.subset not in ("train","smoke"):
        p.error("Baking requires training cameras")
    if args.mode == "measure" and (not args.baked or args.subset not in ("test","representatives")):
        p.error("Measurement requires a baked model and held-out cameras")
    if args.mode != "teacher" and not args.teachers:
        p.error("Supply the registered teacher directory")
    if args.mode == "measure" and not args.ground_truth:
        p.error("Measurement requires independent registered light-specific GT")
    setup_torch_and_random()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    config = TracerConfig(parser=argparse.ArgumentParser())
    config.NVS_DATASET_PATH = args.dataset
    config.PBR_ENABLED, config.PBR_USE_LEGACY_DATASET = True, not (args.dataset/"Image").is_dir()
    config.DATASET_IS_SYNTHETIC = not config.PBR_USE_LEGACY_DATASET
    config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = 1.
    config.OUTPUT_FOLDER_PATH = args.out
    config.RENDER_FOR_LIGHT_BAKING = True
    config.PBR_PT_SHADOW_TMIN = .01
    config.PBR_PT_USE_RUSSIAN_ROULETTE = False
    config.I_SCENE_EDITING_SCENARIO = args.scenario
    config.bake_manifest_split = args.subset
    splits = json.loads(args.manifest.read_text())
    train, test = load_camera_split(args.manifest, args.dataset/"transforms.json", "test")
    representatives = splits.get("representatives")
    if representatives is None and args.subset == "representatives":
        if not (args.manifest.parent/"aov-audit.json").is_file():
            raise ValueError("Representative camera identities are missing")
        spec = Path(__file__).resolve().parents[1]/"_docs/metal-studio-protocol.json"
        indices = json.loads(spec.read_text())["render"]["representative_test_indices"]
        representatives = [test[i] for i in indices]
    dev = splits["splits"]["dev"]
    if args.dev_names:
        selected = json.loads(args.dev_names.read_text())
        if args.subset != "dev" or not selected or len(set(selected)) != len(selected) or not set(selected) <= set(dev):
            raise ValueError("Invalid preselected development cameras")
        dev = selected
    names = {"train":train, "dev":dev, "test":test, "smoke": train[:4], "representatives":representatives}[args.subset]
    if args.subset == "representatives" and not set(names)<=set(test):
        raise ValueError("Representative cameras outside test split")
    cams = EAGNvsDataset.LoadBlenderTransformsJson(config, args.dataset/"transforms.json", frame_names=names)
    by_name = {c.name:c for c in cams}
    cams = [by_name[n] for n in names]
    if any((c.image_width,c.image_height)!=(540,360) for c in cams):
        raise ValueError("Expected 540 x 360 cameras for the fixed-light benchmark")
    model = EmissionAwareGaussians.LoadPly(args.baked if args.mode=="measure" else args.edited)
    gt_hashes = {}
    if args.mode == "measure":
        source = json.loads((args.dataset/"transforms.json").read_text())
        target = json.loads((args.ground_truth/"transforms.json").read_text())
        entries = {e["file_name"]:e for e in source["frames"]}
        for c in cams:
            gt_name = registered_name(source,target,entries[c.name])
            path = args.ground_truth/("Image" if (args.ground_truth/"Image").is_dir() else "Radiance-exr")/(gt_name+".exr")
            rgb = UTILITIES_IO.ReadExrImage(path).cpu()
            if tuple(rgb.shape)!=(3,c.image_height,c.image_width) or not torch.isfinite(rgb).all():
                raise ValueError(f"Invalid light-specific GT for {c.name}")
            c.gt_image_radiance_rgb_linear_premultiplied = rgb
            gt_hashes[c.name] = [gt_name,digest(path)]
    if args.mode == "teacher":
        shutil.copyfile(args.edited, args.out/"edited.ply")
        model.savePathTracingResultsOnCameras(config,cams,spp=args.spp,bounce_limit=7,folder_path=args.out)
    else:
        evaluation_order = cams[::-1] if args.subset == "smoke" else cams
        paths = teacher_paths(args.teachers, evaluation_order, args.edited, require_manifest=True, split=args.subset)
        images = [UTILITIES_IO.ReadExrImage(path).cpu() for path in paths]
        for c, image in zip(evaluation_order,images,strict=True):
            if tuple(image.shape)!=(3,c.image_height,c.image_width) or not torch.isfinite(image).all():
                raise ValueError(f"Bad teacher for {c.name}")
        if args.mode == "fit":
            for c, image in zip(evaluation_order, images, strict=True):
                c.gt_image_radiance_rgb_linear_premultiplied = image
            train_radiance(model, evaluation_order, args.edited, args.out, steps=4 if args.subset=="smoke" else 3000,
                           lr=args.lr, scale_hdr_step=args.scale_hdr_step)
        else:
            torch.cuda.reset_peak_memory_stats()
            summary = measure(model, evaluation_order, images, args.out)
            (args.out/"evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    receipt = {"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
               "mode":args.mode,"subset":args.subset,"scene_edit":args.scenario,"frames":names,
               "dimensions":[540,360],"input_sha256":digest(args.edited),"split_sha256":digest(args.manifest),
               "baked_sha256":digest(args.baked) if args.baked else None,
               "teacher_manifest_sha256":digest((args.teachers or args.out)/"teachers.json"),
               "registered_gt":gt_hashes,
               "device":torch.cuda.get_device_name(),"seconds":time.perf_counter()-start,
               "peak_torch_bytes":torch.cuda.max_memory_allocated()}
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
