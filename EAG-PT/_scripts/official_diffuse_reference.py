"""Run the archived Lambert training and native path tracer with explicit modern camera splits."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time


COMMIT = "84aba2bf1e3356b943a4e051b397d2d9ea949cfd"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest_subset(dataset, output, names, label):
    source = json.loads((dataset / "transforms.json").read_text())
    frames = {e["file_name"]: e for e in source["frames"]}
    if len(frames) != len(source["frames"]) or len(names) != len(set(names)):
        raise ValueError("Duplicate camera identity")
    view = output / (label + "-data")
    view.mkdir()
    for child in dataset.iterdir():
        if child.is_dir():
            (view / child.name).symlink_to(child.resolve(), target_is_directory=True)
    path = view / "transforms.json"
    source["frames"] = [frames[n] for n in names]
    path.write_text(json.dumps(source), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset", "checkpoint", "output", "split"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--mode", choices=("fit", "render"), required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--eval", choices=("dev", "test"), default="test")
    parser.add_argument("--frames", nargs="+", help="explicit stems, subset of requested eval split")
    parser.add_argument("--spp", type=int, default=1024)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if (bundle / "source-commit.txt").read_text().strip() != COMMIT:
        raise ValueError("The pinned native bundle is required")
    historical = bundle / "EAG-PT"
    sys.path[:0] = [str(bundle / "lib"), str(historical)]
    import torch
    import eag_pt_tracer_optix as native
    from libraries.configs import TracerConfig
    from libraries.classes import EmissionAwareGaussians, EAGNvsDataset
    from libraries.utilities import setup_torch_and_random, UTILITIES_IMAGE, UTILITIES_IO
    if not Path(native.__file__).resolve().is_relative_to(bundle) or hasattr(native.SampleRenderer, "materialpass"):
        raise ValueError("The native module is not the archived Lambert tracer")
    if args.mode == "fit" and (args.eval != "dev" or args.frames):
        raise ValueError("Fit requires the train and complete dev splits")
    args.output.mkdir(parents=True, exist_ok=False)
    splits = json.loads(args.split.read_text())["splits"]
    names = args.frames or splits[args.eval]
    if not set(names) <= set(splits[args.eval]) or set(splits["train"]) & set(names):
        raise ValueError("Invalid train/evaluation split")
    start = time.perf_counter()
    setup_torch_and_random()
    config = TracerConfig(parser=argparse.ArgumentParser())
    config.NVS_DATASET_PATH = args.dataset
    config.DATASET_IS_SYNTHETIC = args.synthetic
    config.EAG_PLY_PATH = args.checkpoint
    config.ITERATION_OPTIMIZE_ALBEDO = 400
    config.N_SPP_OPTIMIZE_ALBEDO = 256
    # process() derives the image scale and save/eval epochs. Resolve its output inside this run.
    config.OUTPUT_FOLDER_SUFFIX = os.path.relpath(args.output.resolve(), Path("_output").resolve())
    config.process()
    config.OUTPUT_FOLDER_PATH = args.output
    def cameras(which, label):
        manifest = manifest_subset(args.dataset, args.output, which, label)
        cams = EAGNvsDataset.LoadBlenderTransformsJson(config, manifest)
        if [c.name for c in cams] != list(which):
            raise ValueError(f"Camera identities changed: {label}")
        return cams
    per_frame = {}
    if args.mode == "fit":
        train, dev = cameras(splits["train"], "train"), cameras(names, "dev")
        ds = EAGNvsDataset(train_set_cameras=train, test_set_cameras=dev)
        module_spec = importlib.util.spec_from_file_location("historical_fit", historical / "1-diffuse-material-recovery.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        # Only dataset selection is adapted. The archived main, optimizer, loss and native singlebounce are reused.
        EAGNvsDataset.LoadBlenderTransformsSingle = staticmethod(lambda **kwargs: ds)
        fit = module.LearnableEmissionAwareGaussians.optimizeAlbedosUsingSingleBounceIntoRadianceCache
        lines, first_line = inspect.getsourcelines(fit)
        step_line, = [first_line+i for i,line in enumerate(lines) if line.strip()=="optimizer.step()"]
        trace = []
        def observe(frame,event,arg):
            if event=="line" and frame.f_lineno==step_line:
                values=frame.f_locals
                trace.append({"update":values["iter"]+1,"camera":values["random_train_camera"].name,
                              "loss":float(values["loss"].detach())})
            return observe
        def select(frame,event,arg):
            return observe if frame.f_code is fit.__code__ else None
        old_trace = sys.gettrace()
        try:
            sys.settrace(select)
            module.main(config)
        finally:
            sys.settrace(old_trace)
        if len(trace)!=401 or set(r["camera"] for r in trace)-set(splits["train"]):
            raise ValueError("Historical fit did not complete its expected train-only updates")
        (args.output/"training-trace.json").write_text(json.dumps(trace,allow_nan=False))
    else:
        camera_list = cameras(names, args.eval)
        g = EmissionAwareGaussians.LoadPly(args.checkpoint)
        renderer = native.SampleRenderer()
        verts, indices = g.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        verts, indices = verts.contiguous(), indices.contiguous()
        renderer.buildAccel(len(verts), verts.data_ptr(), len(indices), indices.data_ptr())
        attrs = [x.contiguous() for x in (g.positions,g.scales,g.quaternions,g.opacities,g.radiances,g.emissives,g.albedos)]
        with torch.no_grad():
            for cam in camera_list:
                rays = cam.generateRays()
                origins, directions = rays.origins.contiguous(), rays.directions.contiguous()
                image = torch.zeros(cam.image_height * cam.image_width, 3, device="cuda")
                torch.cuda.synchronize()
                tick = time.perf_counter()
                renderer.pathtracing(cam.image_height, cam.image_width, 7, args.spp, *[t.data_ptr() for t in attrs],
                                     origins.data_ptr(), directions.data_ptr(), image.data_ptr())
                torch.cuda.synchronize()
                duration = time.perf_counter() - tick
                image = image.T.reshape(3, cam.image_height, cam.image_width)
                denoised = UTILITIES_IMAGE.Denoise(image=image)
                if not torch.isfinite(image).all() or not torch.isfinite(denoised).all():
                    raise ValueError(f"Nonfinite B0 image for {cam.name}")
                UTILITIES_IO.SaveExrImage(image, args.output / f"{cam.name}_spp{args.spp}_radiance_noisy.exr")
                UTILITIES_IO.SaveExrImage(denoised, args.output / f"{cam.name}_spp{args.spp}_radiance_denoised.exr")
                per_frame[cam.name] = duration
    receipt = {"source_commit": COMMIT, "native_sha256": digest(Path(native.__file__)),
               "checkpoint_sha256": digest(args.checkpoint), "split_sha256": digest(args.split), "frames": names,
               "mode": args.mode, "official_iteration_setting": 400 if args.mode == "fit" else None,
               "training_steps": 401 if args.mode == "fit" else None,
               "spp": 256 if args.mode == "fit" else args.spp, "device": torch.cuda.get_device_name(),
               "elapsed_seconds": time.perf_counter() - start, "seconds_per_frame": per_frame,
               "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
