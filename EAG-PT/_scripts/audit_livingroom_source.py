"""Audit livingroom2.blend against its archived cameras and a Cycles replay.

Run from EAG-PT with Blender -b livingroom2.blend --disable-autoexec
--python-exit-code 1 --python _scripts/audit_livingroom_source.py --
--archive PATH_TO_Blender --replay PATH_TO_REPLAY --output report.json.
Create the replay with render_kitchen_source_pair.py --scene-layout livingroom
--frames 48 88 376 --states original relit and livingroom/transforms.json.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np
import OpenImageIO as oiio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.audit_kitchen_material_labels import material_at
from _scripts.diagnose_kitchen_relighting import ARCHIVE, CUSTOM, LUMA, RGB, Inputs, gt, hit, manifest
from _scripts.package_kitchen_test_reference import read_json, sha256


def direct_surfaces():
    types, principled = {}, {}
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        output = material.node_tree.get_output_node("CYCLES")
        if not output or not output.inputs["Surface"].is_linked:
            continue
        node = output.inputs["Surface"].links[0].from_node
        types[material.name] = node.type
        if node.type == "BSDF_PRINCIPLED":
            values = {}
            for name in ("Base Color", "Roughness", "Metallic"):
                sock = node.inputs[name]
                if sock.is_linked:
                    values[name] = {"source_node": sock.links[0].from_node.name}
                else:
                    values[name] = list(sock.default_value)[:3] if name == "Base Color" else sock.default_value
            principled[material.name] = values
    return types, principled


def sample_surfaces(inputs, dataset, cameras, scene, types, label_dir, principled):
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.hide_viewport = obj.hide_render or not obj.visible_camera
            obj.hide_set(False)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    per_camera, total, evidence = {}, Counter(), Counter()
    for index in (0, 40, 48, 88, 120, 240, 320, 376):
        frame = cameras["frames"][index]
        name = frame["file_name"] + ".exr"
        pose = np.asarray(frame["transform_matrix"])
        origin = Vector(pose[:3, 3])
        depth = inputs.exr(dataset / ARCHIVE["depth"] / name, "scalar")
        emit = inputs.exr(dataset / ARCHIVE["emit"] / name, "emitter")
        valid = hit(depth) & (emit <= .5)
        counts = Counter()
        if label_dir is not None:
            support = inputs.exr(label_dir / "Valid" / name, "scalar") > .5
            values = {key: inputs.exr(label_dir / folder / name, RGB if key == "Base Color" else "scalar")
                      for key, folder in (("Base Color", "BaseColor"), ("Roughness", "Roughness"), ("Metallic", "Metallic"))}
        for grid_y, grid_x in zip(*np.nonzero(valid[4::8, 4::8])):
            y, x = int(grid_y) * 8 + 4, int(grid_x) * 8 + 4
            material = material_at(scene, deps, cameras, pose, origin, x, y, depth[y, x])
            counts[types.get(material, "depth_unmatched" if material is None else "other")] += 1
            if label_dir is not None and material is not None:
                expected = material in principled
                evidence["checked_depth_matched_rays"] += 1
                evidence["mask_agrees"] += int(expected == support[y, x])
                if expected and support[y, x]:
                    for key, actual in values.items():
                        target = principled[material][key]
                        if not isinstance(target, dict):
                            evidence[key + "_constant_checks"] += 1
                            evidence[key + "_agrees_1e-5"] += int(np.allclose(actual[y, x], target, rtol=0, atol=1e-5))
        total.update(counts)
        per_camera[str(index)] = counts
    return total, per_camera, evidence


def archive_tag(path):
    image = oiio.ImageInput.open(str(path))
    if not image:
        raise ValueError(f"Cannot read {path}")
    try:
        spec = image.spec()
        return f"{Path(spec.get_string_attribute('File')).name}, frame {spec.get_string_attribute('Frame')}"
    finally:
        image.close()


def compare(archive, replay, threshold):
    a, b = archive["rgb"], replay["rgb"]
    da, db = archive["depth"], replay["depth"]
    ma, mb = hit(da), hit(db)
    joint = ma & mb
    ea, eb = archive["emit"] > .5, replay["emit"] > threshold
    union = (ea | eb).sum()
    diff = np.abs(a - b)
    return {
        "linear_rgb_mae": float(diff.mean(dtype=np.float64)),
        "p95_pixel_abs_rgb_mean": float(np.quantile(diff.mean(axis=-1), .95)),
        "archive_luma": float((a @ LUMA).mean(dtype=np.float64)),
        "replay_luma": float((b @ LUMA).mean(dtype=np.float64)),
        "depth_mask_disagreements": int((ma != mb).sum()),
        "camera_z_mae_joint_hit": float(np.abs(da[joint] - db[joint]).mean()) if joint.any() else None,
        "archive_emitter_pixels": int(ea.sum()), "replay_emitter_pixels": int(eb.sum()),
        "emitter_mask_iou": float((ea & eb).sum() / union) if union else None,
    }


def registered(a, b):
    if len(a["frames"]) != len(b["frames"]):
        raise ValueError("Camera counts differ")
    poses = max(float(np.max(np.abs(np.asarray(x["transform_matrix"]) - y["transform_matrix"])))
                for x, y in zip(a["frames"], b["frames"]))
    intrinsics = max(abs(a[k] - b[k]) for k in ("fx", "fy", "cx", "cy"))
    if poses > 1e-7 or intrinsics > 1e-7:
        raise ValueError(f"Camera mismatch: {poses=}, {intrinsics=}")
    return poses, intrinsics


def run(archive, replay, label_dir):
    scene, inputs = bpy.context.scene, Inputs()
    original, relit = archive / "livingroom", archive / "livingroom-relighted"
    cameras = manifest(inputs, original)
    poses, intrinsics = registered(cameras, manifest(inputs, relit))
    types, principled = direct_surfaces()
    total, per_camera, evidence = sample_surfaces(inputs, original, cameras, scene, types, label_dir, principled)
    source = Path(bpy.data.filepath)
    symbolic = {
        "source_sha256": sha256(source),
        "original_cameras_sha256": sha256(original / "transforms.json"),
        "relit_cameras_sha256": sha256(relit / "transforms.json"),
        "num_poses": len(cameras["frames"]), "pose_max_delta": poses, "intrinsics_max_delta": intrinsics,
        "source_active_surface_materials": Counter(types.values()), "direct_principled_inputs": principled,
        "readable_packed_and_external_textures": sum(
            im.source == "FILE" and bool(im.packed_file or Path(bpy.path.abspath(im.filepath)).is_file())
            for im in bpy.data.images
        ),
        "source_frame": scene.frame_current, "source_cycle_samples": scene.cycles.samples,
        "source_cycles_max_bounces": scene.cycles.max_bounces,
        "sphere_world_position": list(scene.objects["inserted-sphere"].matrix_world.translation),
        "scan": "Eight test cameras, stride 8 starting at pixel (4,4), valid nonemissive primary rays, camera-z tolerance 0.02.",
        "sampled_types": total, "per_frame_sampled_types": per_camera,
    }
    result = {"symbolic_materials": symbolic, "first_party_archive_tags": {},
              "checked_caps": ["Cycles/DiffCol and relighting radiance", "declared BSDF and depth-matched primary visibility"],
              "native_dataset_pbr_AOVs": all((original / k).is_dir() for k in ("BaseColor", "Roughness", "Metallic")),
              "emitter_thresholds": {"archive": .5, "replay_original": 1., "replay_relit": 6.}, "replay": {}}
    if label_dir is not None:
        result["exported_aov_verification"] = evidence
    for state, dataset, threshold in (("original", original, 1.), ("relit", relit, 6.)):
        dst = replay / state
        replay_cameras = manifest(inputs, dst)
        registered(cameras, replay_cameras)
        provenance = read_json(inputs.track(dst / "provenance.json"))
        if provenance["source_sha256"] != symbolic["source_sha256"]:
            raise ValueError(f"Replay source mismatch for {state}")
        records = {}
        tags = set()
        for index in (48, 88, 376):
            name, stem = cameras["frames"][index]["file_name"], replay_cameras["frames"][index]["file_name"]
            receipt = read_json(inputs.track(dst / (stem + ".json")))
            if receipt["index"] != index or set(receipt["outputs"]) != {f"{k}/{stem}.exr" for k in CUSTOM.values()}:
                raise ValueError(f"Missing output in {state}/{stem}")
            for path, digest in receipt["outputs"].items():
                if inputs.hashes[str(inputs.track(dst / path))] != digest:
                    raise ValueError(f"Corrupt replay output: {dst / path}")
            tags.add(archive_tag(dataset / ARCHIVE["rgb"] / (name + ".exr")))
            stats = compare(gt(inputs, dataset, name, ARCHIVE), gt(inputs, dst, stem, CUSTOM), threshold)
            records[str(index)] = {**stats, "seconds": receipt["seconds"]}
        if len(tags) != 1:
            raise ValueError(f"Inconsistent archive file/frame metadata: {tags}")
        result["first_party_archive_tags"][state] = tags.pop()
        result["replay"][state] = records
    result["inputs"] = inputs.hashes
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archive", "replay", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional native AOV directory from render_livingroom_principled.py")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    result = run(args.archive, args.replay, args.labels)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result["symbolic_materials"]["sampled_types"]))
