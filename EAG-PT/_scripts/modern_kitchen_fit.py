"""Fit Modern Kitchen materials on the prepared known-light scene using A/B RGB only."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
import random
import time
from uuid import uuid4

import numpy as np

from _scripts.kitchen_render_comparison import save, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def allowed_frames(dataset, light, split):
    if light not in ("A", "B") or split not in ("train", "dev"):
        raise ValueError("Only the A/B training and development partitions are accepted")
    declared = read(dataset / "splits.json")
    if len(declared["train"]) != 32 or len(declared["dev"]) != 8:
        raise ValueError("Unexpected split sizes")
    if len(set(declared["train"] + declared["dev"])) != 40:
        raise ValueError("Invalid or overlapping split identities")
    folder = dataset / "loaders" / f"{light}_{split}"
    poses = read(folder / "transforms.json")
    expected = declared[split]
    if [f["file_name"] for f in poses["frames"]] != expected:
        raise ValueError(f"Incorrect camera selection in {folder}")
    if any(Path(n).name != n for n in expected):
        raise ValueError("Camera filename outside split directory")
    return folder, poses


def rgb_cameras(dataset, light, split, names=None):
    """Load the released pinholes and only Image, Emit, Depth; no material AOV reads."""
    import torch
    from libraries.classes import EAGCamera
    from libraries.utilities import UTILITIES_IO

    folder, poses = allowed_frames(dataset, light, split)
    all_names = [f["file_name"] for f in poses["frames"]]
    names = all_names if names is None else list(names)
    if len(set(names)) != len(names) or not set(names) <= set(all_names):
        raise ValueError("Invalid camera selection within split")
    cameras = {}
    for f in poses["frames"]:
        n = f["file_name"]
        if n not in names:
            continue
        filename = n + ".exr"
        rgb = UTILITIES_IO.ReadExrImage(folder / "Image" / filename)[:3].cpu()
        depth = UTILITIES_IO.ReadExrDepthFromBlender(folder / "Depth" / filename)[:1].cpu()
        emit = UTILITIES_IO.ReadExrImage(folder / "Emit" / filename)[:3].cpu()
        if rgb.shape != (3, 360, 540) or emit.shape != rgb.shape or depth.shape != rgb[:1].shape:
            raise ValueError(f"Invalid EXR shape in {folder}/{n}")
        if not all(t.isfinite().all() for t in (rgb, emit, depth)):
            raise ValueError(f"Nonfinite training input in {folder}/{n}")
        # Same Blender/OpenGL camera-to-world to COLMAP view conversion as EAGNvsDataset.
        pose = torch.tensor(f["transform_matrix"], dtype=torch.float32)
        rt = pose.clone()
        rt[:3, 1:3] *= -1
        cam = EAGCamera(540, 360, poses["fx"], poses["cx"], poses["fy"], poses["cy"],
                        pose[:3, :3], pose[:3, 3], torch.linalg.inv(rt), n)
        cam.gt_image_radiance_rgb_linear_premultiplied = rgb
        cam.gt_image_emission_rgb = emit
        cam.gt_image_emissive = (emit.abs().amax(0, keepdim=True) > 1e-6).float()
        cam.gt_image_depth = torch.where((depth > 0) & (depth < 150), depth, 0.)
        cam.gt_image_alpha = torch.ones_like(depth)
        cameras[n] = cam
    return cameras


def schedule(names, seed, training_lights, steps_per_phase):
    """Shuffle epochs once and pair each model on identical camera identities."""
    if training_lights not in ("A", "AB") or steps_per_phase % 2 or len(names) != 32:
        raise ValueError("Invalid matched budget")
    rng = random.Random(seed)
    names = list(names)
    phase = []
    while len(phase) < steps_per_phase:
        shuffled = names.copy()
        rng.shuffle(shuffled)
        phase.extend(shuffled)
    phase = phase[:steps_per_phase]
    sequence = [(name, "B" if training_lights == "AB" and step % 2 else "A")
                for step, name in enumerate(phase)] * 2
    for light in training_lights:
        if {n for n, l in sequence if l == light} != set(names):
            raise ValueError(f"Missing camera in {light} training schedule")
    return sequence


def condition_model(model, radiances):
    """A and B have identical sampler geometry and materials and different panel radiances."""
    if radiances.shape != model.radiances.shape:
        raise ValueError("Lighting and optimized model layouts differ")
    state = copy(model)
    state.radiances = radiances
    return state


def check_lighting_pair(path_a, path_b, retained):
    from plyfile import PlyData

    a, b = (PlyData.read(p)["vertex"].data for p in (path_a, path_b))
    if a.dtype.names != b.dtype.names or len(a) != len(b) or not 0 < retained < len(a):
        raise ValueError("A/B model layout mismatch")
    for field in a.dtype.names:
        end = retained if field.startswith("radiances_") else len(a)
        if a[field][:end].tobytes() != b[field][:end].tobytes():
            raise ValueError(f"Unmatched frozen field {field}")
    if np.any(a["emissives"][retained:] <= .1):
        raise ValueError("Appended panel range must be entirely emissive")
    if not any(np.any(a[f"radiances_{k}"][retained:] != b[f"radiances_{k}"][retained:]) for k in range(3)):
        raise ValueError("No source changes between A and B")


def check_frozen_panels(source, output, retained):
    from plyfile import PlyData

    a, b = (PlyData.read(p)["vertex"].data for p in (source, output))
    if len(a) != len(b):
        raise ValueError("Changed point count")
    for field in a.dtype.names:
        if a[field][retained:].tobytes() != b[field][retained:].tobytes():
            raise ValueError(f"Trainable update leaked into the frozen panel field {field}")


def fit(args):
    import torch
    from libraries.classes import EmissionAwareGaussians, singlebounce_rgb_errors
    from libraries.utilities import setup_torch_and_random
    from _scripts.metal_studio_fit import PROTOCOL
    from _scripts.metal_studio_rgbfit import fit_rgb_inputs

    setup_torch_and_random()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    spec = read(PROTOCOL)["rgb_only"]
    if (spec["steps_per_phase"], spec["spp"], spec["lr"]) != (400, 16, .01):
        raise ValueError("Historical reference budget differs from the registered protocol")
    lamp = read(args.panels)
    retained = int(lamp["retained_count"])
    path_a = args.panels.parent / "A.ply"
    path_b = args.panels.parent / "B.ply"
    source_hash = sha256(args.checkpoint)
    a_hash, b_hash = sha256(path_a), sha256(path_b)
    if a_hash != lamp["models"]["A"] or b_hash != lamp["models"]["B"]:
        raise ValueError("Prepared lamp checkpoints do not match their receipt")
    if source_hash != a_hash:
        raise ValueError("Fit must start from the prepared A source geometry")
    check_lighting_pair(path_a, path_b, retained)
    states = list(args.training_lights)
    folder_a, poses = allowed_frames(args.dataset, "A", "train")
    if "B" in states and poses != allowed_frames(args.dataset, "B", "train")[1]:
        raise ValueError("A/B poses or intrinsics differ")
    names = [f["file_name"] for f in poses["frames"]]
    seq = schedule(names, args.seed, args.training_lights, spec["steps_per_phase"])
    metadata = dict(seed=args.seed, scene="modern-kitchen", training_lights=states,
                    split_sha256=sha256(args.dataset / "splits.json"),
                    transforms_sha256=sha256(folder_a / "transforms.json"),
                    panel_receipt_sha256=sha256(args.panels), light_B_sha256=b_hash,
                    spp=spec["spp"], steps_per_phase=spec["steps_per_phase"], lr=spec["lr"],
                    fixed_proposal=True, native_singlebounce_seed=0,
                    phase_light_counts=dict(Counter(light for _, light in seq[:400])),
                    supervision="RGB PQ L1, finite 0<z<150 and nonemitter; shared A RGBD geometry",
                    lighting="three fixed panels; A radiance cache on all nonemitting points",
                    fit_point_count=retained)
    out = args.output
    if out.exists():
        receipt = read(out / "receipt.json")
        if (any(receipt.get(k) != v for k, v in metadata.items()) or
                receipt["source_sha256"] != source_hash or receipt["variant"] != args.variant or
                receipt["output_sha256"] != sha256(out / "model.ply") or
                receipt["phase1_sha256"] != sha256(out / "phase1.ply") or
                read(out / "panel-freeze.json")["output_sha256"] != receipt["output_sha256"]):
            raise ValueError(f"Existing result disagrees with requested fit: {out}")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.with_name(out.name + ".attempt-" + uuid4().hex[:12])
    wall_start = time.monotonic()
    views = {s: rgb_cameras(args.dataset, s, "train") for s in states}
    alternate = EmissionAwareGaussians.LoadPly(path_b).radiances if "B" in states else None
    panel_metal = None
    def freeze_suffix(grad):
        masked = grad.clone()
        masked[retained:] = 0
        return masked

    def loss(i, observation, model, renderer, spp):
        nonlocal panel_metal
        n, state = observation
        if i == 0:
            panel_metal = model.metallics[retained:].detach().clone()
            model.albedos.register_hook(freeze_suffix)
            if args.variant == "rgb_arm":
                model.roughnesses.register_hook(freeze_suffix)
        if i == spec["steps_per_phase"] and args.variant == "rgb_arm":
            # The shared fitter initializes all metallics for phase two. Keep lamp rows fixed.
            with torch.no_grad():
                model.metallics[retained:].copy_(panel_metal)
            model.metallics.register_hook(freeze_suffix)
        lighting = condition_model(model, alternate) if state == "B" else model
        if i == 0 or (i + 1) % 50 == 0:
            print(f"{args.variant} {args.training_lights} step {i+1}/800 {state} {n}", flush=True)
        return singlebounce_rgb_errors(views[state][n], renderer, lighting, spp)

    fit_rgb_inputs(args.checkpoint, staging, args.variant, seq, spec, loss, metadata)
    for file in ("phase1.ply", "model.ply"):
        check_frozen_panels(args.checkpoint, staging / file, retained)
    receipt = read(staging / "receipt.json")
    save(staging / "panel-freeze.json",
         dict(output_sha256=receipt["output_sha256"], retained_count=retained,
              frozen_panel_count=receipt["gaussians"] - retained, all_panel_properties_bitwise=True,
              material_fit_wall_s=time.monotonic() - wall_start))
    staging.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "checkpoint", "panels", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--training-lights", required=True, choices=("A", "AB"))
    p.add_argument("--variant", required=True, choices=("rgb_lambert", "rgb_arm"))
    p.add_argument("--seed", type=int, default=101)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
