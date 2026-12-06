"""Attach the three published Modern Kitchen area lights and check A/B training responses."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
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
STATES = ("off","cool","warm","A","B")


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
    lum = a @ [.2126,.7152,.0722]
    if not mask["metal"].any():
        raise ValueError(f"No annotated training metal in {name}")
    mask["highlight_A"] = mask["metal"] & (lum>=np.quantile(lum[mask["metal"]],.9))
    if min(int(m.sum()) for m in mask.values()) < 64:
        raise ValueError(f"Insufficient training ROI coverage {name}: {[(k,m.sum()) for k,m in mask.items()]}")
    return mask, a


def response_change(before, after):
    """Signed change in mean scene-linear RGB and Rec.709 luminance, after minus before."""
    delta = np.asarray(after, dtype="f8") - np.asarray(before, dtype="f8")
    luminance = float(delta @ [.2126, .7152, .0722])
    return dict(rgb=delta.tolist(), luminance=luminance, luminance_sign=int(np.sign(luminance)))


def mean_roi(img, masks):
    return {key:img[m].mean(axis=0,dtype="f8").tolist() for key,m in masks.items()}


def measurement_signature(lights, dataset, spp):
    import torch
    import eag_pt_tracer_optix as native
    from _scripts.metal_studio_fit import PROTOCOL, read
    from _scripts.modern_kitchen_stage0 import METADATA, checked
    from _scripts.modern_kitchen_score import SETTINGS

    if spp < 1 or any(os.environ.get(k,"0")!="0" for k in ("EAG_PT_PATH_SEED","EAG_PT_EXACT_GGX")):
        raise ValueError("Gate requires positive SPP, seed 0 and historical GGX settings")
    files={p:checked(dataset,p,METADATA[p]) for p in ("ab-inputs.json","splits.json","loaders/A_train/transforms.json")}
    payloads=read(dataset/"ab-inputs.json")["files"]
    for name in TRAIN_CAMERAS:
        for prefix,fields in (("loaders/A_train",("Image","Depth","Emit")),("diagnostics/A_train",("Valid","Metallic"))):
            for field in fields:
                p=f"{prefix}/{field}/{name}.exr"
                files[p]=checked(dataset,p,payloads[p])
    receipt=read(lights/"receipt.json")
    for state in ("A","B"):
        checked(lights,state+".ply",receipt["models"][state])
    native_sha=digest(Path(native.__file__))
    if native_sha != "b34bd129cd216cc000640c955860962a15a144581c9162be0b70918fa7c3d71c":
        raise ValueError("Native measurement requires the matched tracer")
    project=Path(__file__).resolve().parents[1]
    scripts=("_scripts/modern_kitchen_lights.py","_scripts/modern_kitchen_score.py",
             "_scripts/modern_kitchen_fit.py","_scripts/metal_studio_fit.py",
             "libraries/classes.py","libraries/utilities.py")
    return dict(schema=1,cameras=list(TRAIN_CAMERAS),models=receipt["models"],
                lights_receipt_sha256=digest(lights/"receipt.json"),inputs=files,
                seven_bounce=dict(SETTINGS,spp=spp,seed=0,exact_ggx=0),
                singlebounce=dict(spp=read(PROTOCOL)["rgb_only"]["spp"],native_seed=0,fixed_proposal=True),
                native_sha256=native_sha,implementation={p:digest(project/p) for p in scripts})


def gate_data(dataset):
    intrinsics=json.loads((dataset/"loaders/A_train/transforms.json").read_text())
    poses={c["file_name"]:np.array(c["transform_matrix"]) for c in intrinsics["frames"]}
    return {name:train_masks(dataset,name,poses[name],intrinsics) for name in TRAIN_CAMERAS}


def native_measure(lights, dataset, output, spp):
    import gc
    import torch
    from _scripts.modern_kitchen_fit import rgb_cameras
    from _scripts.modern_kitchen_score import make_trace
    from _scripts.metal_studio_fit import make_renderer
    from libraries.classes import EmissionAwareGaussians, Differentiable_EAG_OptiX_singlebounce
    from libraries.utilities import UTILITIES_IO, setup_torch_and_random

    output.mkdir(parents=True,exist_ok=True)
    if (output/"native-measurements.json").exists():
        raise FileExistsError("Use a fresh measurement attempt or verify an existing native measurement")
    signature=measurement_signature(lights,dataset,spp)
    receipt = json.loads((lights/"receipt.json").read_text())
    setup_torch_and_random()
    cameras = rgb_cameras(dataset,"A","train",names=TRAIN_CAMERAS)
    data=gate_data(dataset)
    rows = {name:{} for name in TRAIN_CAMERAS}
    fit_spp=signature["singlebounce"]["spp"]
    fit_rows = {name: {"rgb_arm": {}, "rgb_lambert": {}} for name in TRAIN_CAMERAS}
    files={}
    def save_raw(tensor,rel):
        UTILITIES_IO.SaveExrImage(tensor,output/rel)
        files[rel]=digest(output/rel)
    torch.cuda.reset_peak_memory_stats()
    for state in STATES:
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
                rows[name][state] = mean_roi(arr,data[name][0])
                save_raw(raw,f"{name}-{state}.exr")
        del trace
        # The training integrator reads A's cached incident radiance on nonemitting surfels,
        # even in the panel-off state. Keep that cache and the fitted geometry fixed here.
        fit_renderer = make_renderer(model)
        with torch.no_grad():
            for variant in ("rgb_arm", "rgb_lambert"):
                fit_renderer.setPbrLambertShading(variant == "rgb_lambert")
                for name, cam in cameras.items():
                    pixels, _ = Differentiable_EAG_OptiX_singlebounce(
                        cam, fit_spp, fit_renderer, model, fixed_proposal=True)
                    arr = pixels.detach().cpu().reshape(cam.image_height, cam.image_width, 3).numpy()
                    if not np.isfinite(arr).all():
                        raise ValueError(f"Nonfinite single-bounce diagnostic: {variant}, {state}, {name}")
                    fit_rows[name][variant][state] = mean_roi(arr, data[name][0])
                    save_raw(pixels.reshape(cam.image_height,cam.image_width,3).permute(2,0,1),
                             f"singlebounce-raw/{name}-{variant}-{state}.exr")
        del fit_renderer,model
        gc.collect()
    checks = native_checks(rows,data)
    passed=all(c["passed"] for c in checks)
    publish(output/"native-measurements.json",dict(signature=signature,raw_sha256=files,rows=rows,
        singlebounce_means=fit_rows,checks=checks,passed=passed,device=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),code_commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()))
    return passed


def native_checks(rows,data):
    checks=[]
    for name, modes in rows.items():
        masks, target_a = data[name]
        modes["GT_A"] = mean_roi(target_a,masks)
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
    return checks


def gate(lights,dataset,output,spp,native_root=None,native_only=False):
    from _scripts.diagnose_kitchen_relighting import Inputs, RGB
    from _scripts.modern_kitchen_stage0 import METADATA, checked, read

    output.mkdir(parents=True,exist_ok=True)
    if native_root is None:
        native_measure(lights,dataset,output,spp)
        native_root=output
    source=native_root/"native-measurements.json"
    snapshot=read(source)
    signature=measurement_signature(lights,dataset,spp)
    if snapshot["signature"]!=signature:
        raise ValueError("Native gate measurement differs in inputs, lights, implementation or sampling")
    # Read back all actual EXRs and recompute every reported ROI. This verifies both the
    # archived bytes and the direction diagnostics before accepting an earlier measurement.
    data=gate_data(dataset)
    inputs=Inputs()
    rows={name:{} for name in TRAIN_CAMERAS}
    fit_rows={name:{"rgb_arm":{},"rgb_lambert":{}} for name in TRAIN_CAMERAS}
    seen=set()
    for name in TRAIN_CAMERAS:
        for state in STATES:
            raw_name=f"{name}-{state}.exr"
            for rel,dest in [(raw_name,rows[name]),*[(f"singlebounce-raw/{name}-{v}-{state}.exr",fit_rows[name][v])
                                                     for v in fit_rows[name]]]:
                raw_path=native_root/rel
                dest[state]=mean_roi(inputs.exr(raw_path,RGB),data[name][0])
                if inputs.hashes[str(raw_path)]!=snapshot["raw_sha256"][rel]:
                    raise ValueError(f"Changed raw native measurement {rel}")
                seen.add(rel)
    checks=native_checks(rows,data)
    passed=all(c["passed"] for c in checks)
    if (seen!=set(snapshot["raw_sha256"]) or rows!=snapshot["rows"] or fit_rows!=snapshot["singlebounce_means"]
            or checks!=snapshot["checks"] or passed!=snapshot["passed"]):
        raise ValueError("Published native gate numbers differ from independent raw EXR measurements")
    if native_only:
        if not passed: raise RuntimeError(f"Native gate did not pass; inspect {source}")
        return
    checked(dataset,"loaders/B_train/transforms.json",METADATA["loaders/B_train/transforms.json"])
    payloads=read(dataset/"ab-inputs.json")["files"]
    gt_hashes={}
    for name,modes in rows.items():
        rel=f"loaders/B_train/Image/{name}.exr"
        target_b=inputs.exr(dataset/rel,RGB)
        gt_hashes[rel]=inputs.hashes[str(dataset/rel)]
        if gt_hashes[rel]!=payloads[rel]: raise ValueError(f"Unexpected B training reference {name}")
        modes["GT_B"]=mean_roi(target_b,data[name][0])
        if native_root.resolve()!=output.resolve():
            for state in STATES:
                raw_name=f"{name}-{state}.exr"
                dest=output/raw_name
                if dest.exists():
                    if digest(dest)!=snapshot["raw_sha256"][raw_name]: raise ValueError(f"Conflicting raw frame {dest}")
                else:
                    try: os.link(native_root/raw_name,dest)
                    except OSError: shutil.copyfile(native_root/raw_name,dest)
    directions = {}
    for name, modes in rows.items():
        directions[name] = {}
        for roi in modes["support"]:
            truth = response_change(modes["GT_A"][roi], modes["GT_B"][roi])
            by_integrator = {"seven_bounce_rgb_arm": modes, **fit_rows[name]}
            changes = {}
            for variant, measured in by_integrator.items():
                delta = response_change(measured["A"][roi], measured["B"][roi])
                changes[variant] = dict(
                    B_minus_A=delta,
                    matches_gt_luminance_sign=delta["luminance_sign"] == truth["luminance_sign"],
                    cool_minus_off=response_change(measured["off"][roi], measured["cool"][roi]),
                    warm_minus_off=response_change(measured["off"][roi], measured["warm"][roi]))
            directions[name][roi] = dict(gt_B_minus_A=truth, measured=changes)
    diagnostic = output/"singlebounce-response.json"
    publish(diagnostic, dict(cameras=TRAIN_CAMERAS, models=signature["models"], singlebounce_spp=signature["singlebounce"]["spp"],
        singlebounce_native_seed=0, singlebounce_fixed_proposal=True, seven_bounce_spp=spp,
        units="Linear RGB ROI means; luminance_sign is -1, 0 or +1 for the signed mean change.",
        scope="Fixed pre-fit model. Panel-off preserves the nonemitter A radiance cache in the training integrator.",
        singlebounce_means=fit_rows, directions=directions))
    publish(output/"receipt.json",dict(passed=passed, checks=checks, rows=rows, spp=spp,
        gate="Positive cool-only and warm-only responses, dark all-off, both measured mixtures within 20% of predicted raw ROI RGB",
        roi_source="2 A training cameras only; GT metallic and geometry used for diagnostics only",
        response_diagnostic=dict(file=diagnostic.name, sha256=digest(diagnostic)),
        native_measurement=dict(file=os.path.relpath(source,output),sha256=digest(source),code_commit=snapshot["code_commit"]),
        gt_B_sha256=gt_hashes,models=signature["models"], device=snapshot["device"],
        peak_allocated_bytes=snapshot["peak_allocated_bytes"],code_commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip()))
    if not passed:
        raise RuntimeError(f"Training-view light-response gate failed; inspect {output/'receipt.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--checkpoint",type=Path,required=True)
    prep.add_argument("--output",type=Path,required=True)
    for cmd in ("gate","measure"):
        check = commands.add_parser(cmd)
        for flag in ("lights","dataset","output"):
            check.add_argument("--"+flag,type=Path,required=True)
        check.add_argument("--spp",type=int,default=64)
        check.add_argument("--native-root",type=Path,help="Verify and reuse a completed measurement directory")
    args = parser.parse_args()
    if args.action=="prepare":
        prepare(args.checkpoint,args.output)
    else:
        gate(args.lights,args.dataset,args.output,args.spp,args.native_root,native_only=args.action=="measure")


if __name__=="__main__":
    main()
