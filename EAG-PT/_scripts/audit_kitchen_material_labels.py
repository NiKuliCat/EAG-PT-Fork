"""Check Kitchen training AOV coverage and identify surfaces with joint-zero labels.

Run in Blender: blender -b kitchen_fix.blend --disable-autoexec --python-exit-code 1
--python _scripts/audit_kitchen_material_labels.py -- --dataset ORIGINAL400 --output FILE.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.package_kitchen_test_reference import read_exr, read_json, sha256


def material_at(scene, deps, manifest, pose, origin, x, y, depth):
    local_ray = [(x + .5 - manifest["cx"]) / manifest["fx"],
                 -(y + .5 - manifest["cy"]) / manifest["fy"], -1.]
    direction = Vector(pose[:3, :3] @ local_ray).normalized()
    hit, position, _, face, obj, _ = scene.ray_cast(deps, origin, direction)
    if not hit or face < 0 or abs(np.dot(position - origin, -pose[:3, 2]) - depth) > .02:
        return None
    evaluated = obj.evaluated_get(deps)
    return evaluated.material_slots[evaluated.data.polygons[face].material_index].name


def audit(dataset):
    cams = read_json(dataset / "transforms.json")
    registered = {v["name"] for v in read_json(dataset / "material_manifest.json").values()}
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_viewport = obj.hide_render or not obj.visible_camera
            obj.hide_set(False)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    rng = np.random.default_rng(21)
    counts, materials = Counter(), Counter()
    for i, frame in enumerate(cams["frames"]):
        if i % 8 == 0:
            continue
        name = frame["file_name"] + ".exr"
        pose = np.asarray(frame["transform_matrix"])
        origin = Vector(pose[:3, 3])
        depth = read_exr(dataset / "Depth" / name, "Depth")[..., 0]
        emit = read_exr(dataset / "Emit" / name, "Emit")
        rough = read_exr(dataset / "Roughness" / name, "Depth")[..., 0]
        base = read_exr(dataset / "BaseColor" / name, "Image")
        hit = (depth > 0) & (depth < 1e8)
        emitting = np.abs(emit).max(axis=-1) > 1e-6
        reflective = hit & ~emitting
        zero = reflective & (np.abs(base).max(axis=-1) < 1e-6) & (np.abs(rough) < 1e-6)
        counts.update(frames=1, all_pixels=depth.size, emissive_hits=int((hit & emitting).sum()),
                      positive_background_depth=int(((depth > 0) & ~hit).sum()),
                      nonemissive_hits=int(reflective.sum()), joint_zero=int(zero.sum()))
        ys, xs = np.nonzero(zero)
        for k in np.flatnonzero(rng.uniform(size=len(ys)) < .04):
            x, y = xs[k], ys[k]
            material = material_at(scene, deps, cams, pose, origin, x, y, depth[y, x])
            counts["sampled"] += 1
            if material is not None:
                counts["depth_matched"] += 1
                materials[material] += 1
    return {
        "source_blend_sha256": sha256(Path(bpy.data.filepath)),
        "dataset_release_sha256": sha256(dataset / "dataset-release.json"),
        "material_manifest_sha256": sha256(dataset / "material_manifest.json"),
        "blender_version": bpy.app.version_string,
        "source_split": "training cameras at manifest indices not divisible by eight",
        "joint_zero_definition": "Valid non-emissive hit with abs(BaseColor RGB) and abs(Roughness) all < 1e-6",
        "ray_check": {"seed": 21, "sample_probability": .04, "depth_tolerance": .02},
        "counts": counts, "registered_materials": len(registered),
        "registered_surface_hits_in_sample": sum(n for mat, n in materials.items() if mat in registered),
        "sampled_depth_matched_materials": dict(materials.most_common()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    result = audit(args.dataset)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["counts"]))
