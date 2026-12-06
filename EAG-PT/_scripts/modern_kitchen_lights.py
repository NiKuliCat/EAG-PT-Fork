"""Attach the three published Modern Kitchen area lights and check A/B training responses."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np


# Center, local X/Y lengths and rotation about world X match the released Blender scene.
PANELS = (
    ("Window softbox", "cool", (-3.86, 8.50, 5.52), (2.42, .93), 90),
    ("Front daylight", "cool", (0., -11.75, 6.15), (6.4, 4.1), 90),
    ("Island overhead", "warm", (2.85, -2.6, 9.63), (4.5, 2.2), 180),
)
STRENGTHS = {"A": {"cool": 11., "warm": 10.}, "B": {"cool": 4., "warm": 22.}}
COLORS = {"cool": (.83, .92, 1.), "warm": (1., .84, .68)}
TRAIN_CAMERAS = ("0000-0184", "0016-0184")
GRID_PITCH = .07


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def publish(path, value):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def panel_vertices(dtype, xyz, panel):
    name, group, center, size, angle = panel
    nx, ny = [math.ceil(length / GRID_PITCH) for length in size]
    du, dv = size[0] / nx, size[1] / ny
    u, v = np.meshgrid((np.arange(nx)+.5)*du-size[0]/2, (np.arange(ny)+.5)*dv-size[1]/2)
    a = math.radians(angle)
    coords = np.stack([u.ravel(), v.ravel()*math.cos(a), v.ravel()*math.sin(a)], axis=1)+center
    rows = np.zeros(nx*ny, dtype=dtype)
    for key, column in zip(("x", "y", "z"), coords.T):
        rows[key] = column
    rows["quaternions_0"], rows["quaternions_1"] = math.cos(a/2), math.sin(a/2)
    # The native NEE sampler integrates a 3-sigma truncated 2D Gaussian times opacity.
    # Match that integral to each cell's physical area, so grid density does not alter power.
    opacity = .99
    z = 2*math.pi*(-math.expm1(-4.5))*opacity
    rows["scales_0"], rows["scales_1"] = du/math.sqrt(z), dv/math.sqrt(z)
    rows["emissives"], rows["opacities"] = 1., opacity
    rows["roughnesses"], rows["metallics"] = .5, .05
    delta = xyz-center
    normal_dist = -math.sin(a)*delta[:,1]+math.cos(a)*delta[:,2]
    local_v = math.cos(a)*delta[:,1]+math.sin(a)*delta[:,2]
    overlap = ((np.abs(normal_dist)<.025) & (np.abs(delta[:,0])<size[0]/2+.015) &
               (np.abs(local_v)<size[1]/2+.015))
    effective_area = float((rows["scales_0"]*rows["scales_1"]).sum(dtype="f8")*z)
    if not math.isclose(effective_area, size[0]*size[1], rel_tol=1e-6):
        raise ValueError(f"{name}: Gaussian area mismatch")
    meta = dict(name=name, group=group, center=center, size=size, rotation_x_deg=angle,
                grid=[nx,ny], surfels=len(rows), effective_area=effective_area,
                overlapping_source_surfels=int(overlap.sum()))
    return rows, overlap, meta


def prepare(checkpoint, output):
    from numpy.lib import recfunctions
    from plyfile import PlyData, PlyElement

    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    source_hash = digest(checkpoint)
    receipt = output/"receipt.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old["source_sha256"] != source_hash or old["grid_pitch"] != GRID_PITCH:
            raise ValueError("Published lamp pack belongs to a different source/configuration")
        for key, value in old["models"].items():
            if digest(output/(key+".ply")) != value:
                raise ValueError(f"Changed published lamp model {key}")
        return
    src = PlyData.read(checkpoint)["vertex"].data
    for name, default in (("roughnesses", .5), ("metallics", 0.)):
        if name not in src.dtype.names:
            src = recfunctions.append_fields(src, name, np.full(len(src),default,dtype="f4"), usemask=False)
    xyz = np.column_stack([src[k] for k in ("x","y","z")])
    original_emitting = src["emissives"] > .1
    keep = np.ones(len(src),dtype=bool)
    parts, panels = [], []
    for panel in PANELS:
        rows, overlap, meta = panel_vertices(src.dtype, xyz, panel)
        keep &= ~overlap
        parts.append(rows)
        panels.append(meta)
    scene = src[keep].copy()
    scene["emissives"] = 0   # Known emitter catalog replaces the learned mask, including false positives.
    vertices = np.concatenate([scene,*parts])
    offset = len(scene)
    for panel in panels:
        panel["start"] = offset
        offset += panel["surfels"]
        panel["end"] = offset
    model_hash = {}
    for state, levels in STRENGTHS.items():
        for panel in panels:
            sl = slice(panel["start"],panel["end"])
            group = panel["group"]
            for channel, color in enumerate(COLORS[group]):
                vertices[f"radiances_{channel}"][sl] = color*levels[group]
        path = output/(state+".ply")
        tmp = path.with_suffix(".partial.ply")
        PlyData([PlyElement.describe(vertices,"vertex")],text=False,byte_order="<").write(tmp)
        tmp.replace(path)
        model_hash[state] = digest(path)
    publish(receipt, dict(source_sha256=source_hash, code_commit=commit, grid_pitch=GRID_PITCH,
        input_count=len(src), retained_count=len(scene), total_count=len(vertices), panels=panels,
        removed_geometric_overlap=int((~keep).sum()), learned_emitters=int(original_emitting.sum()),
        retained_emitters_turned_off=int((original_emitting & keep).sum()),
        strengths=STRENGTHS, colors=COLORS, models=model_hash, bytes_per_vertex=vertices.dtype.itemsize))


def train_masks(dataset, name, pose, intrinsics):
    from _scripts.diagnose_kitchen_relighting import Inputs

    reader = Inputs()
    source = dataset/"loaders/A_train"
    labels = dataset/"diagnostics/A_train"
    def scalar(d, field):
        return reader.exr(d/field/(name+".exr"), "scalar")
    depth = scalar(source,"Depth")
    emit = reader.exr(source/"Emit"/(name+".exr"), "emitter")
    metal = (scalar(labels,"Metallic")>.999) & (scalar(labels,"Valid")>.999)
    support = (depth>0) & (depth<150) & (emit<=1e-6)
    h, w = depth.shape
    yy, xx = np.mgrid[:h,:w]
    local = np.stack([(xx+.5-intrinsics["cx"])*depth/intrinsics["fx"],
                      (intrinsics["cy"]-yy-.5)*depth/intrinsics["fy"],-depth],axis=-1)
    world = local @ pose[:3,:3].T + pose[:3,3]
    island = ((world[:,:,0]>-3.38)&(world[:,:,0]<5.91)&(world[:,:,1]>-2.21)&
              (world[:,:,1]<1.58)&(world[:,:,2]>3.05)&(world[:,:,2]<3.20))
    mask = {"metal":metal&support, "island_top":island&support, "visible_surface":support}
    a = reader.exr(source/"Image"/(name+".exr"), ("R","G","B"))
    b = reader.exr(dataset/"loaders/B_train/Image"/(name+".exr"), ("R","G","B"))
    lum = a @ [.2126,.7152,.0722]
    if not mask["metal"].any():
        raise ValueError(f"No annotated training metal in {name}")
    mask["highlight_A"] = mask["metal"] & (lum>=np.quantile(lum[mask["metal"]],.9))
    if min(int(m.sum()) for m in mask.values()) < 64:
        raise ValueError(f"Insufficient training ROI coverage {name}: {[(k,m.sum()) for k,m in mask.items()]}")
    return mask, a, b


def gate(lights, dataset, output, spp):
    import gc
    import torch
    from _scripts.modern_kitchen_fit import rgb_cameras
    from _scripts.modern_kitchen_score import make_trace
    from libraries.classes import EmissionAwareGaussians
    from libraries.utilities import UTILITIES_IO, setup_torch_and_random

    if spp<1:
        raise ValueError("SPP must be positive")
    output.mkdir(parents=True,exist_ok=True)
    receipt = json.loads((lights/"receipt.json").read_text())
    for state in ("A","B"):
        if digest(lights/(state+".ply")) != receipt["models"][state]:
            raise ValueError(f"The published {state} model has changed")
    setup_torch_and_random()
    cameras = rgb_cameras(dataset,"A","train",names=TRAIN_CAMERAS)
    intrinsics = json.loads((dataset/"loaders/A_train/transforms.json").read_text())
    poses = {c["file_name"]:np.array(c["transform_matrix"]) for c in intrinsics["frames"]}
    data = {name: train_masks(dataset,name,poses[name],intrinsics) for name in TRAIN_CAMERAS}
    rows = {name:{} for name in TRAIN_CAMERAS}
    def measure(img, masks):
        return {key:img[m].mean(axis=0,dtype="f8").tolist() for key,m in masks.items()}
    torch.cuda.reset_peak_memory_stats()
    for state in ("off","cool","warm","A","B"):
        model = EmissionAwareGaussians.LoadPly(lights/("B.ply" if state=="B" else "A.ply"))
        if state in ("off","cool","warm"):
            for panel in receipt["panels"]:
                if state != panel["group"]:
                    model.radiances[panel["start"]:panel["end"]].zero_()
        trace = make_trace(model,False)
        with torch.no_grad():
            for name,cam in cameras.items():
                raw, _ = trace(cam,spp)
                arr = raw.detach().cpu().permute(1,2,0).numpy()
                if not np.isfinite(arr).all():
                    raise ValueError(f"Nonfinite native radiance for {state}, {name}")
                rows[name][state] = measure(arr,data[name][0])
                UTILITIES_IO.SaveExrImage(raw,output/f"{name}-{state}.exr")
        del trace,model
        gc.collect()
    checks = []
    for name, modes in rows.items():
        masks, target_a, target_b = data[name]
        modes["GT_A"] = measure(target_a,masks)
        modes["GT_B"] = measure(target_b,masks)
        modes["support"] = {k:int(m.sum()) for k,m in masks.items()}
        for roi in masks:
            off,cool,warm,a,b = [np.array(modes[s][roi]) for s in ("off","cool","warm","A","B")]
            # Raw, non-denoised averages keep the mixture and the all-off check in linear light.
            cool -= off
            warm -= off
            mixed_a = off+cool+warm
            mixed_b = off+cool*(4/11)+warm*(22/10)
            ea = float(np.abs(mixed_a-a).mean()/max(a.mean(),1e-8))
            eb = float(np.abs(mixed_b-b).mean()/max(b.mean(),1e-8))
            good = (abs(off).max()<1e-5 and cool.mean()>1e-5 and warm.mean()>1e-5 and
                    a.mean()>0 and b.mean()>0 and max(ea,eb)<.20)
            checks.append(dict(camera=name,roi=roi,passed=bool(good),cool_response=float(cool.mean()),
                warm_response=float(warm.mean()),off_peak_mean_rgb=float(abs(off).max()),
                relative_mix_residual_A=ea,relative_mix_residual_B=eb))
    passed = all(c["passed"] for c in checks)
    publish(output/"receipt.json",dict(passed=passed, checks=checks, rows=rows, spp=spp,
        gate="Positive cool-only and warm-only responses, dark all-off, both measured mixtures within 20% of predicted raw ROI RGB",
        roi_source="2 A training cameras only; GT metallic and geometry used for diagnostics only",
        models=receipt["models"], device=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),code_commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()))
    if not passed:
        raise RuntimeError(f"Training-view light-response gate failed; inspect {output/'receipt.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--checkpoint",type=Path,required=True)
    prep.add_argument("--output",type=Path,required=True)
    check = commands.add_parser("gate")
    for flag in ("lights","dataset","output"):
        check.add_argument("--"+flag,type=Path,required=True)
    check.add_argument("--spp",type=int,default=64)
    args = parser.parse_args()
    if args.action=="prepare":
        prepare(args.checkpoint,args.output)
    else:
        gate(args.lights,args.dataset,args.output,args.spp)


if __name__=="__main__":
    main()
