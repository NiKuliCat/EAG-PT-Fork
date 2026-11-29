"""Bake the directly connected Cycles Principled BSDF inputs in livingroom2.blend.

blender -b livingroom2.blend --disable-autoexec --python-exit-code 1
--python _scripts/render_livingroom_principled.py -- --archive livingroom
--output OUTPUT --selection quick  (then --selection train to complete 350 training views).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import bpy
from mathutils import Matrix
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _scripts.diagnose_kitchen_relighting import Inputs, RGB, hit
from _scripts.render_kitchen_source_pair import sha256, write_config, write_json


TEST = (0, 40, 48, 88, 120, 240, 320, 376)
FIELDS = {"BaseColor": "Base Color", "Roughness": "Roughness", "Metallic": "Metallic", "Valid": None}


def setup_materials(layer):
    for field in FIELDS:
        aov = layer.aovs.add()
        aov.name = field
        aov.type = "COLOR" if field == "BaseColor" else "VALUE"
    supported = []
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        tree = material.node_tree
        out = tree.get_output_node("CYCLES")
        if not out or not out.inputs["Surface"].is_linked:
            continue
        shader = out.inputs["Surface"].links[0].from_node
        if shader.type != "BSDF_PRINCIPLED":
            continue
        supported.append(material.name)
        for field, name in FIELDS.items():
            node = tree.nodes.new("ShaderNodeOutputAOV")
            node.aov_name = field
            value = node.inputs["Color" if field == "BaseColor" else "Value"]
            if name is None:
                value.default_value = 1.
            elif shader.inputs[name].is_linked:
                tree.links.new(shader.inputs[name].links[0].from_socket, value)
            else:
                value.default_value = shader.inputs[name].default_value
    if len(supported) != 10:
        raise ValueError(f"Unexpected Livingroom surface materials: {supported}")
    return sorted(supported)


def setup_scene(scene, cameras):
    if scene.render.engine != "CYCLES" or tuple(cameras[k] for k in ("cx", "cy")) != (270, 180):
        raise ValueError("Expected the 540x360 livingroom2.blend Cycles scene")
    if abs(cameras["fx"] - cameras["fy"]) > 1e-4:
        raise ValueError("Expected square pixels")
    scene.render.resolution_x, scene.render.resolution_y = 540, 360
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.cycles.samples = 1
    scene.cycles.seed = 0
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.pixel_filter_type = "GAUSSIAN"
    scene.cycles.filter_width = .01
    camera = bpy.data.objects.new("Registered Livingroom camera", bpy.data.cameras.new("Registered camera"))
    scene.collection.objects.link(camera)
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.angle = 2 * math.atan(270 / cameras["fx"])
    camera.data.clip_start = 1e-6
    scene.camera = camera
    layer = bpy.context.view_layer
    supported = setup_materials(layer)
    layer.use_pass_z = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    passes = tree.nodes.new("CompositorNodeRLayers")
    nodes = {}
    for field in (*FIELDS, "Depth"):
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.format.file_format = "OPEN_EXR"
        node.format.exr_codec = "ZIP"
        node.format.color_depth = "32"
        node.format.color_mode = "RGB"
        node.file_slots[0].save_as_render = False
        node.file_slots[0].use_node_format = True
        tree.links.new(passes.outputs[field], node.inputs["Image"])
        nodes[field] = node
    return camera, supported, nodes


def verify_frame(directory, archive, name):
    inputs = Inputs()
    valid = inputs.exr(directory / "Valid" / name, "scalar")
    if not np.all((valid < 1e-6) | (np.abs(valid - 1.) < 1e-6)):
        raise ValueError(f"Non-binary mask in {name}")
    lookup = valid > .5
    archive_z = inputs.exr(archive / "Depth-exr" / name, "scalar")
    depth = inputs.exr(directory / "Depth" / name, "scalar")
    hit_a, hit_b = hit(archive_z), hit(depth)
    albedo = inputs.exr(directory / "BaseColor" / name, RGB)
    rough = inputs.exr(directory / "Roughness" / name, "scalar")
    metal = inputs.exr(directory / "Metallic" / name, "scalar")
    if np.any(metal[lookup] != 0) or not np.all((rough[lookup] >= 0.) & (rough[lookup] <= 1.)):
        raise ValueError(f"Unexpected native Principled values in {name}")
    both = hit_a & hit_b
    matched = both & (np.abs(archive_z - depth) <= .02)
    if lookup.any() and matched[lookup].mean() < .985:
        raise ValueError(f"Archive/replay alignment failure in {name}")
    return {"valid_pixels": int(lookup.sum()), "archive_depth_matched_valid": int((lookup & matched).sum()),
            "total_pixels": int(valid.size), "depth_mask_disagreements": int((hit_a != hit_b).sum()),
            "roughness_levels": np.unique(np.round(rough[lookup], 5)).tolist(),
            "basecolor_range": [float(albedo[lookup].min()), float(albedo[lookup].max())] if lookup.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", choices=("quick", "train", "smoke"), required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    archive, root = args.archive.resolve(), args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    dataset = archive / "transforms.json"
    cameras = json.loads(dataset.read_text(encoding="utf-8"))
    if len(cameras["frames"]) != 400:
        raise ValueError("Expected all 400 Livingroom cameras")
    scene = bpy.context.scene
    camera, supported, nodes = setup_scene(scene, cameras)
    write_config(root / "manifest.json", {
        "source_sha256": sha256(Path(bpy.data.filepath)), "cameras_sha256": sha256(dataset),
        "supported_materials": supported, "test_indices": list(TEST), "quick_train_indices": list(range(1, 400, 10)),
        "train_indices": [i for i in range(400) if i % 8], "validity": "Directly connected Cycles Principled BSDF",
        "samples": 1, "seed": scene.cycles.seed, "filter": scene.cycles.pixel_filter_type,
        "filter_width": scene.cycles.filter_width, "blender_version": bpy.app.version_string,
    })
    if args.selection == "smoke":
        indices = [48]
    elif args.selection == "quick":
        indices = [*TEST, *range(1, 400, 10)]
    else:
        indices = [i for i in range(400) if i % 8]
    for idx in indices:
        frame = cameras["frames"][idx]
        stem = frame["file_name"]
        receipt = root / (stem + ".json")
        if receipt.exists():
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if set(saved["outputs"]) != {f"{k}/{stem}.exr" for k in nodes} or not all(
                    sha256(root / k) == v for k, v in saved["outputs"].items()):
                raise ValueError(f"Receipt verification failed at {receipt}")
            continue
        camera.matrix_world = Matrix(frame["transform_matrix"])
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=root) as temp:
            dest = Path(temp)
            for field, node in nodes.items():
                node.base_path = str(dest / field)
                node.file_slots[0].path = stem.rsplit("-", 1)[0] + "-"
            bpy.ops.render.render(write_still=False)
            stats = verify_frame(dest, archive, stem + ".exr")
            digests = {}
            for field in nodes:
                rel = f"{field}/{stem}.exr"
                digests[rel] = sha256(dest / rel)
                (root / field).mkdir(exist_ok=True)
                (dest / rel).replace(root / rel)
        write_json(receipt, {"index": idx, "split": "train" if idx % 8 else "test", **stats,
                             "seconds": time.perf_counter() - started, "outputs": digests})
        print(f"PRINCIPLED_FRAME {idx} {stats['valid_pixels']} pixels", flush=True)


if __name__ == "__main__":
    main()
