"""Fit the archived EAG-PT diffuse baseline on Modern Kitchen's shared A checkpoint."""
import argparse
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.modern_kitchen_fit import allowed_frames, check_frozen_panels, read, rgb_cameras
from _scripts.modern_kitchen_stage0 import A_TRAIN, METADATA, checked
from _scripts.official_diffuse_reference import COMMIT


A_MODEL = "caa39b5896cc8711bda417209e82d3a2d3132b34e44975230235e90abbde33e0"
OFFICIAL_NATIVE = "f345e82f309241e6ed56f8ce3c74f9206482163ea21721b7992e0dbfe150d20f"
RAW_MODEL = Path("iter400-plys/optimized-2d-gaussians_iter400.ply")


def verify_bundle(bundle):
    if (bundle / "source-commit.txt").read_text().strip() != COMMIT:
        raise ValueError("Wrong official source commit")
    historical = bundle / "EAG-PT"
    for rel in ("1-diffuse-material-recovery.py", "libraries/classes.py",
                "libraries/configs.py", "libraries/utilities.py"):
        blob = subprocess.check_output(["git", "rev-parse", f"{COMMIT}:EAG-PT/{rel}"], text=True).strip()
        actual = subprocess.check_output(["git", "hash-object", "--no-filters", historical / rel], text=True).strip()
        if blob != actual:
            raise ValueError(f"Official source file differs: {rel}")
    sys.path[:0] = [str(bundle / "lib"), str(historical)]
    import torch
    import eag_pt_tracer_optix as native
    import libraries.classes as classes
    if (Path(native.__file__).resolve().parent != bundle / "lib"
            or Path(classes.__file__).resolve() != historical / "libraries/classes.py"
            or hasattr(native.SampleRenderer, "materialpass")):
        raise ValueError("Expected isolated historical Python and native implementations")
    native_hash = sha256(Path(native.__file__))
    if native_hash != OFFICIAL_NATIVE:
        raise ValueError("Official native binary differs from the released Kitchen B0 baseline")
    return native_hash


def inputs(dataset, panels, native_hash):
    lamp = read(panels)
    checkpoint = panels.with_name("A.ply")
    if (sha256(checkpoint) != A_MODEL or lamp["models"]["A"] != A_MODEL
            or lamp["retained_count"] != 199135 or lamp["total_count"] != 207133):
        raise ValueError("Expected the exact seed-101 A-light source geometry and lamps")
    folder, poses = allowed_frames(dataset, "A", "train")
    names = [frame["file_name"] for frame in poses["frames"]]
    for key in ("ab-inputs.json", "splits.json", A_TRAIN + "/transforms.json"):
        checked(dataset, key, METADATA[key])
    manifest = read(dataset / "ab-inputs.json")["files"]
    files = {}
    for name in names:
        for field in ("Image", "Depth", "Emit"):
            key = f"{A_TRAIN}/{field}/{name}.exr"
            files[key] = checked(dataset, key, manifest[key])
    return dict(source_sha256=A_MODEL, panel_receipt_sha256=sha256(panels), source_commit=COMMIT,
                native_sha256=native_hash, views=names, files=files, transforms_sha256=sha256(folder/"transforms.json"),
                split_sha256=sha256(dataset/"splits.json"), training_lights=["A"], seed=0,
                iterations=400, training_steps=401, spp=256, fit_point_count=lamp["retained_count"],
                gaussians=lamp["total_count"], material_parameters=3*lamp["retained_count"])


def export_albedos(source, raw_model, dest, retained):
    """Insert only learned nonemitter albedos into the original, full-schema checkpoint."""
    from plyfile import PlyData, PlyElement

    base = PlyData.read(source)["vertex"].data.copy()
    fit = PlyData.read(raw_model)["vertex"].data
    if (len(base) != len(fit) or not 0 < retained < len(base)
            or np.any(base["emissives"][:retained] != 0) or np.any(base["emissives"][retained:] != 1)):
        raise ValueError("Unexpected official output rows or emitter partition")
    for key in ("x", "y", "z"):
        if fit[key].tobytes() != base[key].tobytes():
            raise ValueError("Historical fit changed positions or Gaussian row order")
    for channel in range(3):
        key = f"albedos_{channel}"
        values = fit[key]
        if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)
                or values[retained:].tobytes() != base[key][retained:].tobytes()):
            raise ValueError("Invalid recovered albedo or change to fixed panel material")
        base[key][:retained] = values[:retained]
    PlyData([PlyElement.describe(base, "vertex")], text=False, byte_order="<").write(dest)
    check_frozen_panels(source, dest, retained)


def train(dataset, checkpoint, out, bundle, meta):
    import torch
    from libraries.classes import EAGNvsDataset, EmissionAwareGaussians, LearnableEmissionAwareGaussians
    from libraries.configs import TracerConfig
    from libraries.utilities import setup_torch_and_random

    retained = meta["fit_point_count"]
    setup_torch_and_random()
    start = time.perf_counter()
    cameras = list(rgb_cameras(dataset, "A", "train").values())
    if [cam.name for cam in cameras] != meta["views"]:
        raise ValueError("A training camera order changed")
    ds = EAGNvsDataset(train_set_cameras=cameras, test_set_cameras=[])
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.DATASET_IS_SYNTHETIC = True
    cfg.NVS_DATASET_PATH = dataset / A_TRAIN
    cfg.EAG_PLY_PATH = checkpoint
    cfg.ITERATION_OPTIMIZE_ALBEDO, cfg.N_SPP_OPTIMIZE_ALBEDO = meta["iterations"], meta["spp"]
    cfg.OUTPUT_FOLDER_SUFFIX = os.path.relpath(out, Path("_output").resolve())
    cfg.SAVE_ITER0_RENDERS = False
    cfg.process()
    cfg.ITERATIONS_TO_EVALUATE_OPTIMIZE_ALBEDO = []
    cfg.OUTPUT_FOLDER_PATH = out
    historical = bundle / "EAG-PT/1-diffuse-material-recovery.py"
    spec = importlib.util.spec_from_file_location("official_modern_kitchen_stage1", historical)
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    # Keep the archive's initialization, loss, optimizer and native transport for the scene.
    # Fixed lights have zero diffuse albedo in both comparison arms and both illuminations.
    fixed = EmissionAwareGaussians.LoadPly(checkpoint).albedos[retained:].clone().detach()
    class FixedPanelGaussians(LearnableEmissionAwareGaussians):
        @property
        def albedos(self):
            return torch.cat((super().albedos[:retained], fixed))

    stage.LearnableEmissionAwareGaussians = FixedPanelGaussians
    fit = LearnableEmissionAwareGaussians.optimizeAlbedosUsingSingleBounceIntoRadianceCache
    lines, first = inspect.getsourcelines(fit)
    step_line, = [first + i for i, line in enumerate(lines) if line.strip() == "optimizer.step()"]
    trace = []
    def observe(frame, event, arg):
        if event == "line" and frame.f_lineno == step_line:
            values = frame.f_locals
            trace.append(dict(update=values["iter"]+1, camera=values["random_train_camera"].name,
                              loss=float(values["loss"].detach())))
        return observe

    def select(frame, event, arg):
        return observe if frame.f_code is fit.__code__ else None

    from unittest.mock import patch
    previous_trace = sys.gettrace()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    try:
        with patch.object(EAGNvsDataset, "LoadBlenderTransformsSingle", return_value=ds):
            sys.settrace(select)
            stage.main(cfg)
    except SystemExit as error:
        raise RuntimeError("Archived B0 optimizer exited before completing") from error
    finally:
        sys.settrace(previous_trace)
    torch.cuda.synchronize()
    training_elapsed = time.perf_counter() - tick
    if ([r["update"] for r in trace] != list(range(1, 402))
            or not set(r["camera"] for r in trace) <= set(meta["views"])):
        raise ValueError("Unexpected official optimizer update trace")
    save(out / "training-trace.json", trace)
    raw = out / RAW_MODEL
    export_albedos(checkpoint, raw, out / "model.ply", retained)
    return dict(**meta, code_commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                raw_official_sha256=sha256(raw), output_sha256=sha256(out/"model.ply"),
                training_trace_sha256=sha256(out/"training-trace.json"), optimizer="Adam",
                lr=cfg.LEARNING_RATE_ALBEDO*cfg.LEARNING_RATE_MULTIPLE, lambda_dssim=cfg.LOSS_LAMBDA_DSSIM,
                loss="official full-image PQ L1 and DSSIM", trainable="RGB albedo on non-emitter rows",
                adaptation="same A source radiance/geometry, original albedo initialization on scene rows; "
                           "hold known panels fixed, skip diagnostic renders, export learned albedos onto shared PLY",
                all_panel_properties_bitwise=True, material_fit_wall_s=time.perf_counter()-start,
                seconds_training=training_elapsed, peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                command=sys.argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--panels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, default=Path("_output/roadmap-v1/official-b0"))
    args = parser.parse_args()
    dataset, panels, output, bundle = (x.resolve() for x in (args.dataset, args.panels, args.output, args.bundle))
    native_hash = verify_bundle(bundle)
    meta = inputs(dataset, panels, native_hash)
    if output.exists():
        receipt = read(output/"receipt.json")
        if (any(receipt.get(k) != v for k, v in meta.items())
                or sha256(output/"model.ply") != receipt["output_sha256"]
                or sha256(output/RAW_MODEL) != receipt["raw_official_sha256"]
                or sha256(output/"training-trace.json") != receipt["training_trace_sha256"]):
            raise ValueError("Existing official B0 fit differs")
        return
    stage = output.with_name(output.name + ".attempt-" + uuid4().hex[:12])
    stage.mkdir(parents=True)
    receipt = train(dataset, panels.with_name("A.ply"), stage, bundle, meta)
    save(stage/"receipt.json", receipt)
    stage.rename(output)
    print(f"Verified 401 official updates, model {receipt['output_sha256']}", flush=True)


if __name__ == "__main__":
    main()
