"""Fit the archived Livingroom diffuse pass and optional native Principled labels, then score A8."""
import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from _scripts.diagnose_kitchen_relighting import Inputs, RGB, manifest, registered_name, render
from _scripts.kitchen_render_comparison import save, sha256
from _scripts.score_window_edit import frame_ids, perceptual_scores, psnr, srgb

TEST = [0, 40, 48, 88, 120, 240, 320, 376]


def split_names(data):
    names = [frame["file_name"] for frame in data["frames"]]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate source camera names")
    return [n for i, n in enumerate(names) if i % 8], names[::8]


def indexed_test(names, ids):
    table = {int(n.split("-")[0]): n for n in names}
    if len(table) != len(names) or not set(ids) <= table.keys():
        raise ValueError("Requested camera IDs are ambiguous or outside the test split")
    return [table[i] for i in ids]


def get_native_labels(root, names, data):
    import torch

    info = json.loads((root / "manifest.json").read_text())
    if info["cameras_sha256"] != sha256(data / "transforms.json"):
        raise ValueError("Native material cameras differ from the archived cameras")
    inputs = Inputs()
    out = {}
    for name in names:
        receipt = json.loads((root / (name + ".json")).read_text())
        arrays = {}
        for field, kind in (("Valid", "scalar"), ("Depth", "scalar"), ("BaseColor", RGB),
                            ("Roughness", "scalar"), ("Metallic", "scalar")):
            rel = f"{field}/{name}.exr"
            value = inputs.exr(root / rel, kind)
            if inputs.hashes[str(root / rel)] != receipt["outputs"][rel]:
                raise ValueError(f"Native material checksum mismatch at {rel}")
            value = value.transpose(2, 0, 1) if value.ndim == 3 else value[None]
            arrays[field] = torch.from_numpy(np.ascontiguousarray(value))
        out[name] = arrays
    return out


def targets(cam, native):
    import torch

    depth = cam.gt_image_depth[:1].cuda()
    emit = cam.gt_image_emissive.cuda().amax(dim=0, keepdim=True)
    visible = (depth > 0) & (depth < 1e8) & (emit <= 1e-6) & torch.isfinite(depth)
    diffuse = cam.gt_image_albedo[:3].cuda()
    if not torch.isfinite(diffuse[:, visible[0]]).all() or not visible.any():
        raise ValueError(f"Invalid visible DiffCol supervision in {cam.name}")
    if native is None:
        return visible, diffuse, None, {}
    ns = {k: t.cuda() for k, t in native.items()}
    if ns["Depth"].shape != depth.shape or ns["BaseColor"].shape != diffuse.shape:
        raise ValueError(f"Native label shape mismatch in {cam.name}")
    mask = visible & (ns["Valid"] > .5) & ((ns["Depth"] - depth).abs() <= .02)
    return visible, diffuse, mask, ns


def fit(args):
    import torch
    import eag_pt_tracer_optix as optix
    from plyfile import PlyData
    from libraries.classes import Differentiable_EAG_OptiX_materialpass, EAGNvsDataset, EmissionAwareGaussians
    from libraries.utilities import setup_torch_and_random

    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    setup_torch_and_random()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    data = json.loads((args.data / "transforms.json").read_text())
    train, test = split_names(data)
    test = indexed_test(test, args.frames)
    native = {}
    if args.native:
        info = json.loads((args.native / "manifest.json").read_text())
        ids = info["quick_train_indices" if args.native_set == "quick" else "train_indices"]
        active = [data["frames"][i]["file_name"] for i in ids]
        if not active or not set(active) <= set(train) or len(active) != len(set(active)):
            raise ValueError("Native supervision must select distinct training views")
        train = active
        native = get_native_labels(args.native, train + test, args.data)
    config = SimpleNamespace(PBR_ENABLED=False, DATASET_IS_SYNTHETIC=True, NVS_DATASET_PATH=args.data,
                             DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA=1.)
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(config, args.data / "transforms.json", frame_names=train + test)
    cams = {c.name: c for c in cameras}
    g = EmissionAwareGaussians.LoadPly(args.ply)
    renderer = optix.SampleRenderer()
    vert, idx = g.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vert, idx = vert.contiguous(), idx.contiguous()
    renderer.buildAccel(len(vert), vert.data_ptr(), len(idx), idx.data_ptr())
    fields = dict(diffcol=g.albedos, roughness=g.roughnesses, metallic=g.metallics)
    result = {"input_sha256": sha256(args.ply), "input": str(args.ply), "gaussians": g.count,
              "input_field_ranges": {k: [float(t.min()), float(t.max())] for k, t in fields.items()},
              "train_names": train, "test_names": test, "native_source": str(args.native) if native else None,
              "native_manifest_sha256": sha256(args.native / "manifest.json") if native else None,
              "iterations": args.steps, "learning_rate": args.lr, "seed": 0, "steps": []}

    @torch.no_grad()
    def evaluate():
        totals, rows = {}, {}
        for name in test:
            cam = cams[name]
            base, rough, metal = Differentiable_EAG_OptiX_materialpass(cam, renderer, g)
            valid, diffuse, mask, labels = targets(cam, native.get(name))
            comparisons = [("diffcol", base, diffuse, valid)]
            if native:
                comparisons += [("principled_basecolor", base, labels["BaseColor"], mask),
                                ("principled_roughness", rough, labels["Roughness"], mask),
                                ("principled_metallic", metal, labels["Metallic"], mask)]
            row = {}
            for key, pred, truth, region in comparisons:
                err = (pred - truth).abs()[region.expand_as(pred)]
                if not err.isfinite().all():
                    raise ValueError(f"{name} has nonfinite {key}")
                value = err.sum(dtype=torch.float64).item()
                n = err.numel()
                row[key] = dict(mae=value/n if n else None, samples=n)
                total, count = totals.get(key, (0., 0))
                totals[key] = total + value, count + n
            rows[name] = row
        return {"per_view": rows, "aggregate": {k: {"mae": v/n if n else None, "samples": n}
                                                for k, (v, n) in totals.items()}}

    result["before"] = evaluate()
    active = [g.albedos.requires_grad_()]
    if native:
        active.append(g.roughnesses.requires_grad_())
    optimizer = torch.optim.Adam(active, lr=args.lr)
    rng = random.Random(0)
    order = train.copy()
    for i in range(args.steps):
        if i % len(order) == 0:
            rng.shuffle(order)
        name = order[i % len(order)]
        cam = cams[name]
        valid, diffuse, mask, labels = targets(cam, native.get(name))
        pred, rough, _ = Differentiable_EAG_OptiX_materialpass(cam, renderer, g)
        target = torch.where(mask, labels["BaseColor"], diffuse) if native else diffuse
        base_loss = (pred - target).abs()[valid.expand_as(pred)].mean()
        loss = base_loss
        rough_loss = None
        if native and mask.any():
            rough_loss = (rough - labels["Roughness"]).abs()[mask].mean()
            loss = loss + rough_loss
        if not torch.isfinite(loss):
            raise ValueError(f"{name} produced invalid loss")
        optimizer.zero_grad()
        loss.backward(inputs=active)
        optimizer.step()
        with torch.no_grad():
            for value in active:
                value.clamp_(0, 1)
        result["steps"].append(dict(i=i + 1, camera=name, base=float(base_loss),
                                    rough=float(rough_loss) if rough_loss is not None else None))
        if (i + 1) % 100 == 0:
            print(f"step {i+1}/{args.steps} {name} loss={float(loss):.6f}", flush=True)
    with torch.no_grad():
        for value in active:
            value.requires_grad_(False)
        checkpoint = args.out / "material.ply"
        g.savePly(checkpoint)
        before = PlyData.read(args.ply)["vertex"].data
        after = PlyData.read(checkpoint)["vertex"].data
        allowed = {"albedos_0", "albedos_1", "albedos_2"}
        if native:
            allowed.add("roughnesses")
        frozen = sorted(set(before.dtype.names) - allowed)
        if len(before) != len(after) or any(not np.array_equal(before[k], after[k]) for k in frozen):
            raise RuntimeError("Material fitting changed a frozen Gaussian property")
        result["frozen_ply_fields_checked"] = frozen
        result["after"] = evaluate()
        result["output_sha256"] = sha256(checkpoint)
        result["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["seconds_including_load_eval"] = time.monotonic() - started
    save(args.out / "materials.json", result)


def score(args):
    inputs = Inputs()
    original, relit = (manifest(inputs, root) for root in (args.data, args.relit))
    _, test = split_names(original)
    test = indexed_test(test, args.frames)
    rows = {}
    for name in test:
        entry, = [e for e in original["frames"] if e["file_name"] == name]
        name110 = registered_name(original, relit, entry)
        gt0 = inputs.exr(args.data / "Radiance-exr" / (name + ".exr"), RGB)
        gt110 = inputs.exr(args.relit / "Radiance-exr" / (name110 + ".exr"), RGB)
        images = [render(inputs, folder, name, args.spp) for folder in (args.s0, args.s110)]
        full = np.ones(gt0.shape[:2], dtype=bool)
        row = {}
        targets = [("s0_original_gt", images[0], gt0),
                   ("s0_relit_gt", images[0], gt110), ("s110_relit_gt", images[1], gt110)]
        for label, pair, ref in targets:
            measures = {}
            for mode in ("noisy", "denoised"):
                pred = pair[mode]
                measures[mode + "_psnr"] = psnr((srgb(pred) - srgb(ref)) ** 2, full)
                measures[mode + "_linear_mae"] = float(np.abs(pred - ref).mean(dtype=np.float64))
            for key, val in perceptual_scores(pair["denoised"], ref).items():
                measures["denoised_" + key] = val
            row[label] = measures
        response = images[1]["denoised"] - images[0]["denoised"]
        gt_response = gt110 - gt0
        row["light_response"] = {"delta_linear_mae": float(np.abs(response - gt_response).mean(dtype=np.float64)),
                                 "no_edit_delta_linear_mae": float(np.abs(gt_response).mean(dtype=np.float64))}
        rows[name] = row
    means = {key: {metric: float(np.mean([r[key][metric] for r in rows.values()]))
                   for metric in next(iter(rows.values()))[key]} for key in next(iter(rows.values()))}
    save(args.out, {"per_view": rows, "view_mean": means, "reference_and_render_sha256": inputs.hashes})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--ply", type=Path, required=True)
    f.add_argument("--native", type=Path)
    f.add_argument("--native-set", choices=["quick", "all"], default="quick")
    f.add_argument("--steps", type=int, required=True)
    f.add_argument("--lr", type=float, required=True)
    s = sub.add_parser("score")
    s.add_argument("--s0", type=Path, required=True)
    s.add_argument("--s110", type=Path, required=True)
    s.add_argument("--relit", type=Path, default=Path("_data/Blender/livingroom-relighted"))
    s.add_argument("--spp", type=int, default=64)
    for cmd in (s, f):
        cmd.add_argument("--data", type=Path, default=Path("_data/Blender/livingroom"))
        cmd.add_argument("--frames", type=frame_ids, default=TEST)
        cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.action == "fit" and (args.steps < 1 or not 0 < args.lr <= 1):
        p.error("Positive steps and a learning rate in (0,1] are required")
    (fit if args.action == "fit" else score)(args)


if __name__ == "__main__":
    main()
