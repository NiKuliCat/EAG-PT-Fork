"""Generate the procedural Metal Studio dataset in Blender 4.2 LTS.

blender -b --factory-startup --python-exit-code 1 --python _scripts/create_metal_studio.py
-- --output DEST --action prepare|smoke|full --device HIP|OPTIX|CPU
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import bpy
from mathutils import Matrix, Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_kitchen_source_pair import write_json

W, H, F = 540, 360, 330.
SPP = 256
CENTERS = ((-1.10, .55, 1.75), (1.15, .72, 1.82))
LIGHTS = {"L0": (12., 6.), "L1": (6., 18.), "L2": (21., 3.)}
FIELDS = {"BaseColor": "Base Color", "Metallic": "Metallic", "Roughness": "Roughness", "Valid": None}
SURFACES = {
    "warm smooth metal": ((.64, .34, .17), 1., .12),
    "cool brushed metal": ((.47, .55, .64), 1., .42),
    "warm dielectric": ((.64, .34, .17), 0., .30),
    "polished enamel": ((.025, .10, .15), 0., .06),
    "charcoal plinth": ((.11, .12, .12), 0., .59),
    "matte studio": ((.48, .49, .50), 0., .78),
}


def material(name, base, metal, rough):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    for field, value in (("Base Color", (*base, 1.)), ("Metallic", metal), ("Roughness", rough)):
        shader.inputs[field].default_value = value
    for name_aov, socket in FIELDS.items():
        node = mat.node_tree.nodes.new("ShaderNodeOutputAOV")
        node.aov_name = name_aov
        node.inputs["Color" if name_aov == "BaseColor" else "Value"].default_value = (
            shader.inputs[socket].default_value if socket else 1.)
    return mat


def box(name, center, dimensions, mat, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        modifier = obj.modifiers.new("Machined edges", "BEVEL")
        modifier.width = bevel
        modifier.segments = 5
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.data.materials.append(mat)
    return obj


def sphere(name, center, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=radius, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    return obj


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = SPP
    scene.cycles.seed = 43
    scene.cycles.max_bounces = 7
    scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 7
    scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "GAUSSIAN"
    scene.cycles.filter_width = .01
    scene.cycles.sample_clamp_direct = scene.cycles.sample_clamp_indirect = 0.
    scene.render.resolution_x, scene.render.resolution_y = W, H
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("Unlit world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
    layer = bpy.context.view_layer
    for field in FIELDS:
        aov = layer.aovs.add()
        aov.name = field
        aov.type = "COLOR" if field == "BaseColor" else "VALUE"
    layer.use_pass_z = layer.use_pass_normal = layer.use_pass_emit = layer.use_pass_diffuse_color = True
    mats = {n: material(n, *props) for n, props in SURFACES.items()}
    studio = mats["matte studio"]
    box("Floor", (0, 0, -.10), (8, 8, .2), studio)
    box("Ceiling", (0, 0, 3.7), (8, 8, .2), studio)
    for axis in range(2):
        for sign in (-1, 1):
            center = [0, 0, 1.8]
            center[axis] = sign * 3.9
            dims = [8, 8, 3.8]
            dims[axis] = .2
            box(f"Wall {axis} {sign}", center, dims, studio)
    box("Display platform", (0, 0, .14), (2.5, 1.65, .28), mats["charcoal plinth"], .10)
    sphere("Copper sphere", (-.60, -.27, .73), .45, mats["warm smooth metal"])
    block = box("Alloy block", (.52, .23, .69), (.83, .73, .82), mats["cool brushed metal"], .105)
    block.rotation_euler[2] = .25
    sphere("Color-matched dielectric sphere", (-.32, .48, .60), .32, mats["warm dielectric"])
    sphere("Enamel sphere", (.52, -.53, .54), .26, mats["polished enamel"])
    for group, center, energy in zip(("A", "B"), CENTERS, LIGHTS["L0"]):
        layer.lightgroups.add(name=group)
        mat = bpy.data.materials.new("Emitter " + group)
        mat.use_nodes = True
        tree = mat.node_tree
        out = tree.nodes.get("Material Output")
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = energy
        tree.links.new(emission.outputs["Emission"], out.inputs["Surface"])
        lamp = sphere("Source " + group, center, .2, mat)
        lamp.lightgroup = group
    camera = bpy.data.objects.new("Registered camera", bpy.data.cameras.new("Registered camera"))
    scene.collection.objects.link(camera)
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.angle = 2 * math.atan(W / (2 * F))
    camera.data.clip_start = .001
    scene.camera = camera
    return scene


def pose(i):
    az = 2 * math.pi * ((i * .618033988749895) % 1)
    r = 2.25 + .55 * ((i * .75487766624669) % 1)
    z = 1.13 + .95 * ((i * .414213562373095) % 1)
    origin = Vector((r * math.cos(az), r * math.sin(az), z))
    target = Vector((.08 * math.sin(i), .075 * math.cos(i), .89 + .10 * math.sin(i * .81)))
    return Matrix.Translation(origin) @ (target - origin).to_track_quat("-Z", "Y").to_matrix().to_4x4()


def frame(i):
    return f"{i:04d}-0001"


def ray(scene, dg, mat, x, y):
    dc = Vector(((x + .5 - W/2)/F, (H/2 - y - .5)/F, -1.))
    return scene.ray_cast(dg, mat.translation, (mat.to_3x3() @ dc).normalized())


def source_probes(scene, root, config, poses):
    """Independent center rays and actual shader inputs for the ten development cameras."""
    dg = bpy.context.evaluated_depsgraph_get()
    arrays = {}
    for name in config["smoke_dev"]:
        mat = Matrix(poses[int(name[:4])]["transform_matrix"])
        rows = []
        for y in range(5, H-1, 9):
            for x in range(5, W-1, 9):
                ok, point, normal, _, obj, _ = ray(scene, dg, mat, x, y)
                if not ok:
                    raise ValueError("Missing first hit in a closed room")
                out = obj.active_material.node_tree.get_output_node("CYCLES")
                shader = out.inputs["Surface"].links[0].from_node
                valid = shader.type == "BSDF_PRINCIPLED"
                base = tuple(shader.inputs["Base Color"].default_value[:3]) if valid else (0.,0.,0.)
                rough = shader.inputs["Roughness"].default_value if valid else 0.
                metal = shader.inputs["Metallic"].default_value if valid else 0.
                energy = 0. if valid else shader.inputs["Strength"].default_value
                edge = any(ray(scene, dg, mat, x+dx, y+dy)[4] != obj for dx, dy in ((1,0), (0,1), (-1,0), (0,-1)))
                z = -(mat.inverted() @ point).z
                rows.append((x, y, z, *normal, valid, *base, rough, metal, energy, edge))
        arrays[name] = np.asarray(rows, dtype=np.float32)
    np.savez_compressed(root/"development-source-rays.npz", **arrays)


def plan(scene, root):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    frames, coverage = [], {}
    for i in range(400):
        mat = pose(i)
        name = frame(i)
        frames.append({"file_name": name, "transform_matrix": [list(row) for row in mat]})
        counts = dict(metal=0, smooth_dielectric=0, dielectric=0, emitter=0)
        for y in range(7, H, 15):
            for x in range(7, W, 15):
                hit, _, _, _, obj, _ = ray(scene, dg, mat, x, y)
                if not hit:
                    raise ValueError(f"Ray escaped studio {name} {x} {y}")
                props = SURFACES.get(obj.active_material.name)
                category = ("emitter" if props is None else "metal" if props[1]
                            else "smooth_dielectric" if props[2] < .1 else "dielectric")
                counts[category] += 1
        coverage[name] = counts
    # Four metal visibility quantiles × two smooth dielectric quantiles.
    ordered = sorted(coverage, key=lambda n: (coverage[n]["metal"], n))
    rng = random.Random(3407)
    split = {"train": [], "dev": [], "test": []}
    for block in range(4):
        ids = sorted(ordered[block*100:(block+1)*100], key=lambda n: (coverage[n]["smooth_dielectric"], n))
        for half in range(2):
            group = ids[half*50:(half+1)*50]
            rng.shuffle(group)
            # Six test cameras per stratum, plus one in each of two strata.
            nt = 7 if (2*block+half) in (2, 6) else 6
            split["train"].extend(group[:40])
            split["test"].extend(group[40:40+nt])
            split["dev"].extend(group[40+nt:])
    split = {k: sorted(v) for k, v in split.items()}
    dev = sorted(split["dev"], key=lambda n: (coverage[n]["metal"], coverage[n]["smooth_dielectric"], n))
    lights = {k: {"emitters": [{"name": n, "center": list(p), "radius": .2,
                                "color": [1, 1, 1], "strength": e}
                               for n, p, e in zip(("A", "B"), CENTERS, levels)]}
              for k, levels in LIGHTS.items()}
    manifest = dict(splits=split, smoke_dev=dev[1::3], lights=lights,
                    source="Procedurally authored from Blender primitives, no external source assets or textures",
                    materials=SURFACES, units="metres", coordinates="OpenGL camera-to-world; image origin top left",
                    camera_model=dict(width=W, height=H, fx=F, fy=F, cx=W/2, cy=H/2),
                    renderer=dict(engine="Cycles", blender=bpy.app.version_string, spp=SPP, bounces=7,
                                  filter_width=.01, seed=43, adaptive=False, denoised=False, background=0,
                                  color="scene-linear Rec.709", exposure=0, method="linear light group recombination"),
                    geometry_coverage_36x24=coverage)
    write_json(root/"cameras-and-lights.json", manifest)
    for state in LIGHTS:
        path = root/state
        path.mkdir(exist_ok=True)
        write_json(path/"transforms.json", dict(fx=F, fy=F, cx=W/2, cy=H/2, frames=frames))
    return manifest


def output(tree, root, passes, field, socket):
    node = tree.nodes.new("CompositorNodeOutputFile")
    node.base_path = str(root/field)
    node.format.file_format, node.format.color_depth = "OPEN_EXR", "32"
    node.format.exr_codec, node.format.color_mode = "ZIP", "RGB"
    node.file_slots[0].save_as_render = False
    tree.links.new(socket if socket else passes.outputs[field], node.inputs[0])
    return node


def mix(tree, operation, left, right):
    node = tree.nodes.new("CompositorNodeMixRGB")
    node.blend_type = operation
    node.use_clamp = False
    node.inputs[0].default_value = 1
    tree.links.new(left, node.inputs[1])
    if isinstance(right, float):
        node.inputs[2].default_value = (right, right, right, 1)
    else:
        tree.links.new(right, node.inputs[2])
    return node.outputs[0]


def compositor(scene, root, native_state=None):
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    passes = tree.nodes.new("CompositorNodeRLayers")
    if native_state:
        return [output(tree, root/"native"/native_state, passes, "Image", None)]
    nodes = [output(tree, root/"L0", passes, f, None) for f in (*FIELDS, "Image", "Depth", "Normal", "Emit", "DiffCol")]
    for state in ("L1", "L2"):
        coefficients = [r / s for r, s in zip(LIGHTS[state], LIGHTS["L0"])]
        parts = [mix(tree, "MULTIPLY", passes.outputs["Combined_" + g], c)
                 for g, c in zip(("A", "B"), coefficients)]
        nodes.append(output(tree, root/state, passes, "Image", mix(tree, "ADD", *parts)))
    return nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", choices=("prepare", "probes", "smoke", "full", "native"), required=True)
    parser.add_argument("--device", choices=("CPU", "HIP", "OPTIX", "CUDA"), default="CPU")
    parser.add_argument("--frame-range", type=int, nargs=2, default=(0,400))
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        if (root/"source.blend").exists():
            raise ValueError("Source already frozen in this output directory")
        scene = setup()
        plan(scene, root)
        scene.camera.matrix_world = pose(0)
        bpy.ops.wm.save_as_mainfile(filepath=str(root/"source.blend"), compress=True)
        return
    bpy.ops.wm.open_mainfile(filepath=str(root/"source.blend"))
    scene = bpy.context.scene
    if args.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.device
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type == args.device
        if not any(d.use for d in prefs.devices):
            raise RuntimeError("Requested Cycles GPU backend unavailable")
        scene.cycles.device = "GPU"
    config = json.loads((root/"cameras-and-lights.json").read_text())
    poses = json.loads((root/"L0"/"transforms.json").read_text())["frames"]
    if args.action == "probes":
        source_probes(scene, root, config, poses)
        return
    names = (config["smoke_dev"] if args.action != "full" else
             [frame(i) for i in range(*args.frame_range)])
    if args.action == "native":
        names = [names[0], names[-1]]
    if args.action == "full":
        if json.loads((root/"smoke-audit.json").read_text())["status"] != "passed":
            raise ValueError("Development audit failed")
    states = ("L1", "L2") if args.action == "native" else (None,)
    for state in states:
        nodes = compositor(scene, root, state)
        if state:
            for g, strength in zip(("A", "B"), LIGHTS[state]):
                bpy.data.materials["Emitter "+g].node_tree.nodes.get("Emission").inputs["Strength"].default_value = strength
        for name in names:
            receipt = root/"receipts"/(state or "grouped")/(name+".json")
            receipt.parent.mkdir(parents=True, exist_ok=True)
            if receipt.exists():
                continue
            t = time.monotonic()
            scene.camera.matrix_world = Matrix(poses[int(name[:4])]["transform_matrix"])
            for node in nodes:
                node.file_slots[0].path = name[:4]+"-"
            bpy.ops.render.render()
            for node in nodes:
                if not (Path(node.base_path)/(name+".exr")).is_file():
                    raise RuntimeError(f"Missing output {node.base_path}/{name}")
            write_json(receipt, dict(frame=name, device=args.device, seconds=time.monotonic()-t))
            print("STUDIO_DONE", name, state, round(time.monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    main()
