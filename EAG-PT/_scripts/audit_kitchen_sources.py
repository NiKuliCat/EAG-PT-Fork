"""Compare Kitchen shader graphs and locate original-light differences using CPU ray casts.

Run Blender in background mode with --factory-startup --disable-autoexec
--python-exit-code 1 --python _scripts/audit_kitchen_sources.py -- --help.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, RGB, registered_name
from _scripts.kitchen_render_comparison import save, sha256


def value(x):
    if isinstance(x, (bool, int, float, str)):
        return x
    return list(x)


def surface(node):
    params = {}
    for port in node.inputs:
        if not port.enabled:
            continue
        if port.is_linked:
            link = port.links[0]
            params[port.identifier] = [link.from_socket.identifier, surface(link.from_node)]
        elif hasattr(port, "default_value"):
            params[port.identifier] = value(port.default_value)
    settings = {attr: getattr(node, attr) for attr in ("operation", "blend_type", "distribution")
                if hasattr(node, attr)}
    if getattr(node, "image", None):
        settings["image"] = node.image.name
    return {"type": node.type, "inputs": params, "settings": settings}


def snapshot(path):
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    graphs = {}
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        output = material.node_tree.get_output_node("CYCLES")
        if output and output.inputs["Surface"].is_linked:
            graphs[material.name] = surface(output.inputs["Surface"].links[0].from_node)
    emitters = {}
    for obj in bpy.data.collections["Emissions"].objects:
        material = obj.active_material
        emit = next((n for n in material.node_tree.nodes if n.type == "EMISSION"), None)
        emitters[obj.name] = dict(hidden=obj.hide_render, dimensions=list(obj.dimensions),
                                  position=list(obj.matrix_world.translation),
                                  strength=emit.inputs["Strength"].default_value if emit else None,
                                  color=list(emit.inputs["Color"].default_value) if emit else None)
    settings = dict(name=path.name, sha256=sha256(path), saved_version=list(bpy.data.version),
                    frame=scene.frame_current, engine=scene.render.engine, samples=scene.cycles.samples,
                    max_bounces=scene.cycles.max_bounces, denoising=scene.cycles.use_denoising,
                    exposure=scene.view_settings.exposure, view_transform=scene.view_settings.view_transform,
                    emitters=emitters)
    return settings, graphs


def material_summary(graph):
    keys = ("Color", "Base Color", "Metallic", "Roughness", "IOR", "Transmission Weight")
    summary = {"type": graph["type"]}
    for k in keys:
        if k not in graph["inputs"]:
            continue
        v = graph["inputs"][k]
        if isinstance(v, list) and len(v) == 2 and isinstance(v[1], dict):
            v = {**v[1]["settings"], "node": v[1]["type"], "socket": v[0]}
        summary[k] = v
    return summary


def exr(inputs, root, kind, stem, channels):
    paths = sorted((root / kind).glob(stem.split("-")[0] + "-*.exr"))
    if len(paths) != 1:
        raise ValueError(f"Expected one EXR for {kind}/{stem}, found {paths}")
    return inputs.exr(paths[0], channels)


def rank_primary_surfaces(custom, archive, args):
    inputs = Inputs()
    def cameras(root):
        return json.loads(inputs.track(root / "transforms.json").read_text(encoding="utf-8"))
    cams, other = cameras(args.custom), cameras(args.archive)
    cam = cams["frames"][args.frame]
    source_name = cam["file_name"]
    archive_name = registered_name(cams, other, cam)
    rgb = exr(inputs, args.custom, "Image", source_name, RGB)
    ref = exr(inputs, args.archive, "Radiance-exr", archive_name, RGB)
    depth = exr(inputs, args.archive, "Depth-exr", archive_name, "scalar")
    emit = exr(inputs, args.archive, "Emissive-exr", archive_name, "emitter")
    valid = (depth > 0) & (depth < 1e8) & (emit < 0.5)
    error = np.abs(rgb - ref).mean(axis=-1)
    threshold = float(np.quantile(error[valid], 0.99))
    tail = valid & (error >= threshold)
    grid = np.zeros_like(valid)
    grid[args.stride // 2::args.stride, args.stride // 2::args.stride] = True
    grid &= valid

    # Blender's viewport depsgraph otherwise includes meshes hidden only from the renderer.
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_viewport = obj.hide_render or not obj.visible_camera
            obj.hide_set(False)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    pose = np.asarray(cam["transform_matrix"])
    origin = Vector(pose[:3, 3])
    totals = {k: defaultdict(list) for k in ("grid", "top_1_percent")}
    rejected = Counter()
    worst = []
    for y, x in zip(*np.nonzero(grid | tail)):
        d = [(x + .5 - cams["cx"]) / cams["fx"], -(y + .5 - cams["cy"]) / cams["fy"], -1.]
        direction = Vector(pose[:3, :3] @ d)
        hit, location, _, face, obj, _ = scene.ray_cast(deps, origin, direction.normalized())
        name = None
        if hit and face >= 0:
            z = float(np.dot(location - origin, -pose[:3, 2]))
            if abs(z - depth[y, x]) <= 0.02:
                obj = obj.evaluated_get(deps)
                polygon = obj.data.polygons[face]
                name = obj.material_slots[polygon.material_index].name
        for key, mask in (("grid", grid), ("top_1_percent", tail)):
            if mask[y, x]:
                if name:
                    totals[key][name].append(float(error[y, x]))
                else:
                    rejected[key] += 1
        if tail[y, x] and name:
            worst.append((float(error[y, x]), int(x), int(y), name))

    result = {}
    for key, groups in totals.items():
        n = sum(len(values) for values in groups.values())
        err_sum = sum(sum(values) for values in groups.values())
        rows = {name: dict(pixels=len(values), fraction_pixels=len(values) / n,
                           mean_linear_rgb_mae=sum(values) / len(values),
                           sum_pixel_mae=sum(values), fraction_error=sum(values) / err_sum)
                for name, values in groups.items()}
        top = sorted(rows, key=lambda name: -rows[name]["sum_pixel_mae"])[:3]
        result[key] = dict(depth_matched_pixels=n, rejected=rejected[key],
                           top_three_by_pixel_count=sorted(rows, key=lambda name: -rows[name]["pixels"])[:3],
                           top_three_by_error_sum={name: rows[name] for name in top})
        for name in top:
            result[key]["top_three_by_error_sum"][name].update(
                archive=material_summary(archive[name]), custom=material_summary(custom[name]))
    return dict(frame=args.frame, valid=int(valid.sum()), grid_stride=args.stride,
                top_percentile_threshold=threshold, groups=result,
                largest_depth_matched_errors=[dict(mae=e, x=x, y=y, material=m)
                                              for e, x, y, m in sorted(worst, reverse=True)[:5]],
                attribution="Mean absolute linear RGB difference per pixel between original-light source "
                            "images. Camera-center primary hits, matched to archive camera-Z within 0.02. "
                            "This localizes the visible surface; indirect illumination also contributes.",
                mask="Positive finite scene depth below 1e8, archive emitter value <0.5. "
                     "Grid starts at floor(stride/2), upper 1% uses every eligible pixel.",
                inputs={Path(k).parent.name + "/" + Path(k).name: v for k, v in inputs.hashes.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive-blend", "custom-blend", "archive", "custom", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--frame", type=int, default=120)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.stride < 1:
        parser.error("stride must be positive")
    archive_source, archive = snapshot(args.archive_blend)
    custom_source, custom = snapshot(args.custom_blend)
    if archive.keys() != custom.keys():
        raise ValueError("Kitchen sources have different material sets")
    changed = sorted(k for k in archive if archive[k] != custom[k])
    counts = Counter(archive[k]["type"] + " -> " + custom[k]["type"] for k in changed)
    save(args.output, dict(blender=bpy.app.version_string, archive_source=archive_source,
                           custom_source=custom_source, surface_materials=len(custom),
                           changed_surface_graphs=len(changed), changes_by_surface_type=counts,
                           changed_material_names=changed,
                           frame_audit=rank_primary_surfaces(custom, archive, args)))


if __name__ == "__main__":
    main()
