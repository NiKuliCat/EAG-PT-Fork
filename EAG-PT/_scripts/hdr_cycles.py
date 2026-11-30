"""Render registered fixed-sample Cycles passes at native and A8-matched bounce limits."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.measure_kitchen_cycles_transport import load_passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu", action="store_true", help="Use CPU for GPUs lacking matching Cycles kernels")
    parser.add_argument("--bounce-select", type=int, choices=(7,17), help="Render one independent reference group")
    parser.add_argument("--seed-override", type=int, help="Independent Cycles reference noise audit")
    parser.add_argument("--representatives-only", action="store_true")
    parser.add_argument("--state-select", type=int, choices=(0,100))
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    manifest = json.loads(args.cameras.read_text(encoding="utf-8"))
    if sha256(args.cameras) != protocol["manifest_sha256"]:
        raise ValueError("Registered camera manifest changed")
    scene = bpy.context.scene
    scene.frame_set(45)
    if scene.render.engine != "CYCLES" or scene.cycles.max_bounces != protocol["original_cycles_bounces"]:
        raise ValueError(f"Unexpected source settings: {scene.render.engine}, {scene.cycles.max_bounces}")
    window, ball, dark = [scene.objects[n] for n in ("window-light","inserted-sphere","window-light.not-emissive")]
    if (window.hide_render,ball.hide_render,dark.hide_render) != (False,True,True):
        raise ValueError("Invalid initial light state")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    devices = []
    for mode in (() if args.cpu else ("OPTIX", "CUDA", "HIP")):
        try:
            prefs.compute_device_type = mode
            prefs.refresh_devices()
            devices = [d for d in prefs.devices if d.type == mode]
            if devices:
                for d in prefs.devices:
                    d.use = d.type == mode
                break
        except (TypeError,RuntimeError):
            continue
    scene.cycles.device = "GPU" if devices else "CPU"
    scene.render.threads_mode, scene.render.threads = "FIXED", args.threads
    cam_data = bpy.data.cameras.new("HDR attribution camera")
    cam_data.angle = 2 * math.atan(manifest["cx"]/manifest["fx"])
    cam_data.clip_start = 1e-6
    camera = bpy.data.objects.new(cam_data.name,cam_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 540,360,100
    scene.cycles.samples = protocol["cycles_samples"]
    scene.cycles.seed = protocol["cycles_seed"] if args.seed_override is None else args.seed_override
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.render.use_compositing = scene.render.use_sequencer = scene.render.film_transparent = False
    scene.render.dither_intensity = 0
    settings = scene.render.image_settings
    settings.file_format, settings.color_depth, settings.exr_codec = "OPEN_EXR_MULTILAYER","32","ZIP"
    layer = bpy.context.view_layer
    for closure in ("diffuse","glossy","transmission"):
        for component in ("color","direct","indirect"):
            setattr(layer, "use_pass_"+closure+"_"+component, True)
    layer.use_pass_emit = layer.use_pass_environment = layer.use_pass_material_index = True
    source_sha = sha256(Path(bpy.data.filepath))
    for bounces, frames in [(7,protocol["frames"].values()),(17,protocol["high_spp_frames"])]:
        if args.bounce_select is not None and args.bounce_select != bounces:
            continue
        scene.cycles.max_bounces = bounces
        for frame in (protocol["high_spp_frames"] if args.representatives_only else frames):
            camera.matrix_world = Matrix(manifest["frames"][frame]["transform_matrix"])
            for state in (0,100):
                if args.state_select is not None and state != args.state_select:
                    continue
                window.hide_render, ball.hide_render = state == 100, state == 0
                stem = args.output / f"f{frame}-s{state}-b{bounces}"
                metadata, exr, compact = [stem.with_suffix(s) for s in (".json",".exr",".npz")]
                if metadata.exists():
                    if json.loads(metadata.read_text())["compact_sha256"] != sha256(compact):
                        raise ValueError(f"Reference changed at {compact}")
                    continue
                scene.render.filepath = str(exr.resolve())
                t0 = time.monotonic()
                bpy.ops.render.render(write_still=True)
                parts, _ = load_passes(exr)
                direct = sum(parts[c+"Dir"] for c in ("Diff","Gloss","Trans"))
                indirect = sum(parts[c+"Ind"] for c in ("Diff","Gloss","Trans"))
                emission = parts["Emit"] + parts["Env"]
                delta = parts["Combined"] - direct - indirect - emission
                arrays = dict(combined=parts["Combined"], direct=direct, indirect=indirect, emission=emission,
                              glossy_direct=parts["GlossDir"], glossy_indirect=parts["GlossInd"])
                np.savez_compressed(compact, **{k:v.astype("float32") for k,v in arrays.items()})
                save(metadata, dict(frame=frame, state=state, bounces=bounces, samples=scene.cycles.samples,
                    seed=scene.cycles.seed, rgb_space="scene-linear", blender=bpy.app.version_string,
                    backend=scene.cycles.device, devices=[d.name for d in devices], source_sha256=source_sha,
                    camera_sha256=sha256(args.cameras), protocol_sha256=sha256(args.protocol),
                    seconds=time.monotonic()-t0, compact_sha256=sha256(compact), exr_sha256=sha256(exr),
                    closure_mae=float(np.abs(delta).mean()), closure_max=float(np.abs(delta).max())))
                print("HDR_REFERENCE", stem, flush=True)


if __name__ == "__main__":
    main()
