"""Decompose a registered Kitchen frame into Cycles light passes using two CPU threads.

blender -b kitchen_fix.blend --disable-autoexec --python-exit-code 1 --python
_scripts/measure_kitchen_cycles_transport.py -- --cameras transforms.json
--state relit --passes relit.exr --summary relit.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.kitchen_render_comparison import save, sha256


def load_passes(path):
    inp = oiio.ImageInput.open(str(path))
    if not inp:
        raise RuntimeError(oiio.geterror())
    try:
        names = list(inp.spec().channelnames)
        data = inp.read_image(format=oiio.FLOAT)
    finally:
        inp.close()

    def channels(layer, names_wanted=("R", "G", "B")):
        indices = []
        for component in names_wanted:
            matches = [i for i, name in enumerate(names) if name.endswith(f".{layer}.{component}")]
            if len(matches) != 1:
                raise ValueError(f"Expected {layer}.{component}, found channels {names}")
            indices.append(matches[0])
        values = np.asarray(data[..., indices], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {layer} pass")
        return values

    parts = {}
    for closure in ("Diff", "Gloss", "Trans"):
        col = channels(closure + "Col")
        parts[closure + "Dir"] = col * channels(closure + "Dir")
        parts[closure + "Ind"] = col * channels(closure + "Ind")
    for layer in ("Combined", "Emit", "Env"):
        parts[layer] = channels(layer)
    material = channels("IndexMA", ("X",))[..., 0]
    return parts, material


def summarize(parts, mask):
    luma = np.array([.2126, .7152, .0722])
    direct = parts["DiffDir"] + parts["GlossDir"] + parts["TransDir"]
    indirect = parts["DiffInd"] + parts["GlossInd"] + parts["TransInd"]
    reconstructed = direct + indirect + parts["Emit"] + parts["Env"]
    residual = reconstructed[mask] - parts["Combined"][mask]
    averages = {}
    for name, p in {**parts, "direct": direct, "indirect": indirect, "recomposed": reconstructed}.items():
        mean = p[mask].mean(axis=0)
        averages[name] = {"rgb": mean.tolist(), "luma": float(mean @ luma)}
    denom = averages["Combined"]["luma"]
    return dict(pixels=int(mask.sum()), means=averages,
                luminance_share={k: averages[k]["luma"] / denom for k in ("direct", "indirect", "Emit", "Env")}
                if denom else None,
                recomposition=dict(rgb_mae=float(np.abs(residual).mean()),
                                   max_abs_channel=float(np.abs(residual).max()),
                                   signed_mean_rgb=residual.mean(axis=0).tolist(),
                                   p99_max_abs_channel=float(np.quantile(np.max(np.abs(residual), axis=1), .99))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--frame", type=int, default=120)
    ap.add_argument("--state", choices=("original", "relit"), required=True)
    ap.add_argument("--passes", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.passes.exists() or args.summary.exists():
        raise FileExistsError("Choose new EXR and summary paths")
    ts = json.loads(args.cameras.read_text(encoding="utf-8"))
    source = Path(bpy.data.filepath)
    scene = bpy.context.scene
    if scene.render.engine != "CYCLES" or not (ts["cx"] == 270 and ts["cy"] == 180
                                                and abs(ts["fx"] - ts["fy"]) < 1e-4):
        raise ValueError("Expected centered 540 x 360 Kitchen Cycles cameras")
    window, ball, dark = [scene.objects[n] for n in ("window-light", "inserted-sphere", "window-light.not-emissive")]
    if (window.hide_render, ball.hide_render, dark.hide_render) != (False, True, True):
        raise ValueError("Unexpected source emitter configuration")
    window.hide_render = args.state == "relit"
    ball.hide_render = args.state == "original"
    camera_data = bpy.data.cameras.new("Transport audit camera")
    camera_data.angle = 2 * math.atan(ts["cx"] / ts["fx"])
    camera_data.clip_start = 1e-6
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    camera.matrix_world = Matrix(ts["frames"][args.frame]["transform_matrix"])
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 540, 360, 100
    scene.cycles.device = "CPU"
    scene.render.threads_mode, scene.render.threads = "FIXED", 2
    scene.cycles.use_denoising = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"
    layer = bpy.context.view_layer
    for closure in ("diffuse", "glossy", "transmission"):
        for component in ("color", "direct", "indirect"):
            setattr(layer, "use_pass_" + closure + "_" + component, True)
    layer.use_pass_emit = layer.use_pass_environment = layer.use_pass_material_index = True
    regions = {"WallsBSDF": 1, "CeilingBSDF": 2}
    for m in bpy.data.materials:
        m.pass_index = regions.get(m.name, 0)
    args.passes.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.passes.resolve())
    start = time.monotonic()
    bpy.ops.render.render(write_still=True)
    duration = time.monotonic() - start
    parts, ids = load_passes(args.passes)
    masks = {"full": np.ones_like(ids, dtype=bool), **{k: ids == i for k, i in regions.items()}}
    results = {k: summarize(parts, v) for k, v in masks.items() if v.any()}
    full = results["full"]["recomposition"]
    if full["rgb_mae"] > 1e-5:
        raise ValueError(f"Failed raw Combined reconstruction: {full}")
    save(args.summary, dict(source=source.name, source_sha256=sha256(source),
                            cameras_sha256=sha256(args.cameras), frame=args.frame, state=args.state,
                            multilayer_exr=args.passes.name, exr_sha256=sha256(args.passes),
                            renderer=bpy.app.version_string, device=scene.cycles.device,
                            threads=scene.render.threads, seconds=duration, samples=scene.cycles.samples,
                            adaptive_sampling=scene.cycles.use_adaptive_sampling,
                            adaptive_threshold=scene.cycles.adaptive_threshold, seed=scene.cycles.seed,
                            max_bounces=scene.cycles.max_bounces, denoising=False, resolution=[540, 360],
                            region_ids=regions, results=results,
                            definition="Scene-linear float32 Cycles passes. Diff/Gloss/Trans Dir and Ind "
                            "values each include the corresponding Color factor. Recomposition adds "
                            "the six weighted passes, Emit and Env; residual uses undenoised Combined. "
                            "Means and shares use Rec.709 luminance."))
    print("TRANSPORT", args.state, results["full"]["luminance_share"], full, flush=True)


if __name__ == "__main__":
    main()
