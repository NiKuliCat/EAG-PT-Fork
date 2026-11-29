"""Replay calibrated Kitchen or Livingroom cameras with the scene's built-in emitters.

Run in Blender background mode with --python-exit-code 1 --python SCRIPT --
--cameras transforms.json --output DIRECTORY --frames 120 --states original.
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import bpy
from mathutils import Matrix


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(json.dumps(value, indent=2) + "\n")
    Path(tmp.name).replace(path)


def write_config(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError(f"Existing configuration differs in {path}")
    else:
        write_json(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-layout", choices=("kitchen", "livingroom"), default="kitchen")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--frames", type=int, nargs="+")
    selection.add_argument("--test-split", action="store_true", help="Every eighth source camera")
    parser.add_argument("--states", choices=["original", "relit"], nargs="+", required=True)
    parser.add_argument("--sphere-center", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Optional world-space center of the inserted sphere in the relit state")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    source = Path(bpy.data.filepath).resolve()
    transforms = json.loads(args.cameras.read_text(encoding="utf-8"))
    scene = bpy.context.scene
    sphere = scene.objects["inserted-sphere"]
    names = ("window-light",) if args.scene_layout == "kitchen" else ("_unnamed_82", "_unnamed_86", "_unnamed_90")
    sources = tuple(scene.objects[n] for n in names)
    inactive = (scene.objects["window-light.not-emissive"],) if args.scene_layout == "kitchen" else ()
    if any(o.hide_render for o in sources) or not all(o.hide_render for o in (sphere, *inactive)):
        raise ValueError(f"Source emitter visibility differs from the original {args.scene_layout} scene")
    if scene.render.engine != "CYCLES":
        raise ValueError(f"Expected Cycles, got {scene.render.engine}")
    missing = [
        img.filepath for img in bpy.data.images
        if img.source == "FILE" and not img.packed_file
        and not Path(bpy.path.abspath(img.filepath)).is_file()
    ]
    if missing:
        raise ValueError(f"Missing source textures: {missing}")
    unpacked = {}
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file:
            filepath = Path(bpy.path.abspath(img.filepath)).resolve()
            unpacked[img.filepath] = sha256(filepath)

    scene.render.resolution_x = 540
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.dither_intensity = 0
    scene.render.film_transparent = False
    if not (abs(transforms["fx"] - transforms["fy"]) < 1e-4
            and transforms["cx"] == 270 and transforms["cy"] == 180):
        raise ValueError("Expected centered square pixels at 540 x 360")
    camera_data = bpy.data.cameras.new("Kitchen reference camera")
    camera = bpy.data.objects.new(camera_data.name, camera_data)
    scene.collection.objects.link(camera)
    camera_data.angle = 2 * math.atan(270 / transforms["fx"])
    camera_data.clip_start = 0.000001
    scene.camera = camera
    layer = bpy.context.view_layer
    layer.use_pass_z = True
    layer.use_pass_normal = True
    layer.use_pass_emit = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    passes = tree.nodes.new("CompositorNodeRLayers")
    outputs = {}
    for name in ("Image", "Depth", "Normal", "Emit"):
        node = tree.nodes.new("CompositorNodeOutputFile")
        node.format.file_format = "OPEN_EXR"
        node.format.exr_codec = "ZIP"
        node.format.color_depth = "32"
        node.file_slots[0].use_node_format = True
        node.file_slots[0].save_as_render = name == "Image"
        tree.links.new(passes.outputs[name], node.inputs["Image"])
        outputs[name] = node

    base = {
        "source": str(source), "source_sha256": sha256(source),
        "cameras_sha256": sha256(args.cameras), "blender": bpy.app.version_string,
        "frame_current": scene.frame_current, "samples": scene.cycles.samples,
        "seed": scene.cycles.seed, "adaptive_sampling": scene.cycles.use_adaptive_sampling,
        "adaptive_threshold": scene.cycles.adaptive_threshold, "denoising": scene.cycles.use_denoising,
        "max_bounces": scene.cycles.max_bounces,
    }
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_config(root / "source_assets.json", {
        "blend_sha256": base["source_sha256"], "external_image_sha256": unpacked,
        "emitters": {
            obj.name: {
                "location": list(obj.matrix_world.translation), "dimensions": list(obj.dimensions),
                "materials": [slot.name for slot in obj.material_slots],
                "emission_nodes": [
                    {"color": list(node.inputs["Color"].default_value),
                     "strength": float(node.inputs["Strength"].default_value)}
                    for slot in obj.material_slots if slot.material and slot.material.use_nodes
                    for node in slot.material.node_tree.nodes if node.type == "EMISSION"
                ],
            } for obj in (*sources, sphere)
        },
    })
    indices = range(0, len(transforms["frames"]), 8) if args.test_split else args.frames
    sphere_source_transform = sphere.matrix_world.copy()
    for state in args.states:
        for obj in sources:
            obj.hide_render = state == "relit"
        sphere.hide_render = state == "original"
        sphere.matrix_world = sphere_source_transform
        if state == "relit" and args.sphere_center is not None:
            if not all(math.isfinite(v) for v in args.sphere_center):
                raise ValueError("Invalid world-space sphere center")
            moved = sphere_source_transform.copy()
            moved.translation = args.sphere_center
            sphere.matrix_world = moved
        bpy.context.view_layer.update()
        destination = root / state
        destination.mkdir(parents=True, exist_ok=True)
        metadata = {**base, "hidden_from_render": {o.name: o.hide_render for o in (*sources, sphere, *inactive)}}
        if state == "relit" and args.sphere_center is not None:
            metadata["sphere_center_world"] = list(sphere.matrix_world.translation)
        manifest = destination / "provenance.json"
        write_config(manifest, metadata)
        for index, frame in enumerate(transforms["frames"]):
            frame["file_name"] = f"{index:04d}-{scene.frame_current:04d}"
        write_config(destination / "transforms.json", transforms)
        for index in indices:
            if not 0 <= index < len(transforms["frames"]):
                raise ValueError(f"Invalid frame index {index}")
            frame = transforms["frames"][index]
            stem = frame["file_name"]
            receipt = destination / f"{stem}.json"
            if receipt.is_file():
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                expected = {f"{name}/{stem}.exr" for name in outputs}
                stored = saved["outputs"]
                if (saved["index"] == index and set(stored) == expected
                        and all(sha256(destination / rel) == digest for rel, digest in stored.items())):
                    continue
                raise ValueError(f"Output hashes differ for {receipt}")
            camera.matrix_world = Matrix(frame["transform_matrix"])
            print(f"KITCHEN_START {state} {index}", flush=True)
            started = time.perf_counter()
            with tempfile.TemporaryDirectory(dir=destination) as temp:
                for name, node in outputs.items():
                    node.base_path = str(Path(temp) / name)
                    node.file_slots[0].path = f"{index:04d}-"
                bpy.ops.render.render(write_still=False)
                hashes = {}
                for name in outputs:
                    rel = Path(name) / f"{stem}.exr"
                    hashes[rel.as_posix()] = sha256(Path(temp) / rel)
                    (destination / name).mkdir(exist_ok=True)
                    shutil.move(str(Path(temp) / rel), destination / rel)
            elapsed = time.perf_counter() - started
            write_json(receipt, {"index": index, "seconds": elapsed, "outputs": hashes})
            print(f"KITCHEN_DONE {state} {index} {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
