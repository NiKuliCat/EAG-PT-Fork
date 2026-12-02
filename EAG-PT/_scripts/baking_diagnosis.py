"""Compare two fixed-geometry exports to registered teachers on preselected cameras."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from libraries.bake_teachers import digest, teacher_paths
from libraries.classes import Differentiable_EAG_OptiX_nobounce, EAGNvsDataset, EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.radiance_bake import build_renderer
from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IO, setup_torch_and_random
from _scripts.kitchen_render_comparison import save
from _scripts.roadmap_bake import array
from _scripts.score_window_edit import psnr, srgb


def diagnostic_region(camera, teacher, scene):
    lum = teacher @ np.array([.2126, .7152, .0722])
    if scene == "kitchen":
        normals = array(camera.gt_image_normal)
        # Two orthogonal vertical wall directions. Choose a dark wall tile near a seam.
        wall = (np.abs(normals[..., :2]).max(axis=-1) > .90) & (np.abs(normals[..., 2]) < .2)
        domain = wall & (lum > 1e-6)
        if not domain.any():
            raise ValueError(f"No valid wall surface on {camera.name}")
        mask = domain & (lum <= np.quantile(lum[domain], .25))
    else:
        # The alloy block alone has Metallic=1 and Roughness=.42.
        rough = camera.gt_image_roughness[0].numpy()
        domain = (camera.gt_image_metallic[0].numpy() > .95) & (np.abs(rough-.42) < .025)
        if not domain.any():
            return domain, domain, (0, 0)
        mask = domain & (lum >= np.quantile(lum[domain], .90))
    # Crops are chosen exclusively from teacher luminance and source AOVs.
    best, origin = -1, (0, 0)
    for y in range(0, lum.shape[0]-64+1, 16):
        for x in range(0, lum.shape[1]-64+1, 16):
            ys, xs = slice(y,y+64), slice(x,x+64)
            score = int(mask[ys,xs].sum())
            if scene == "kitchen":
                directions = np.abs(normals[ys,xs,:2]).argmax(axis=-1)
                score += min(int((mask[ys,xs] & (directions == a)).sum()) for a in (0,1))
            if score > best:
                best, origin = score, (x,y)
    if scene == "kitchen":
        x,y = origin
        selected = np.zeros_like(mask)
        selected[y:y+64,x:x+64] = mask[y:y+64,x:x+64]
        mask = selected
    return mask, domain, origin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","edited","baked","teachers","names","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scene",choices=["kitchen","metal-studio"],required=True)
    p.add_argument("--split",choices=["train","dev"],required=True)
    args = p.parse_args()
    setup_torch_and_random()
    names = json.loads(args.names.read_text())
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH = args.dataset
    cfg.PBR_ENABLED = True
    cfg.PBR_USE_LEGACY_DATASET = not (args.dataset/"Image").is_dir()
    cfg.DATASET_IS_SYNTHETIC = not cfg.PBR_USE_LEGACY_DATASET
    cfg.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = 1.
    cams = EAGNvsDataset.LoadBlenderTransformsJson(cfg,args.dataset/"transforms.json",frame_names=names)
    by_name = {c.name:c for c in cams}
    cams = [by_name[n] for n in names]
    manifest = json.loads((args.teachers/"teachers.json").read_text())
    if (manifest["spp"],manifest["bounces"],manifest["scenario"]) != (64,7,100 if args.scene=="kitchen" else 2):
        raise ValueError("Wrong teacher settings")
    paths = teacher_paths(args.teachers,cams,args.edited,require_manifest=True,split=args.split,allow_subset=True)
    args.out.mkdir(parents=True,exist_ok=False)
    models = {k:EmissionAwareGaussians.LoadPly(path) for k,path in (("edited",args.edited),("baked",args.baked))}
    renderers = {k:build_renderer(model) for k,model in models.items()}
    rows = {}
    with torch.no_grad():
        for c,path in zip(cams,paths,strict=True):
            teacher = UTILITIES_IO.ReadExrImage(path)[:3].cpu()
            b = array(teacher)
            mask,domain,(x,y) = diagnostic_region(c,b,args.scene)
            if b.shape != (360,540,3) or not np.isfinite(b).all():
                raise ValueError(f"Invalid teacher {path}")
            np.savez_compressed(args.out/(c.name+"-mask.npz"),region=mask,domain=domain)
            row = {"pixels":int(mask.sum()),"domain_pixels":int(domain.sum()),"crop_xy":[x,y],
                   "teacher_sha256":digest(path)}
            crops = [srgb(b)]
            for k,model in models.items():
                image = Differentiable_EAG_OptiX_nobounce(c,renderers[k],model)[0].image_radiance.cpu()
                a = array(image)
                error = a-b
                metrics = {"linear_mae":float(np.abs(error).mean(dtype=np.float64)),
                           "srgb_psnr":psnr((srgb(a)-srgb(b))**2,np.ones(b.shape[:2],bool)),
                           "pq_l1":float((UTILITIES_COLOUR.LinearToPq(image)-UTILITIES_COLOUR.LinearToPq(teacher)).abs().mean())}
                if mask.any():
                    lum,ref = (v @ [.2126,.7152,.0722] for v in (a,b))
                    threshold = np.quantile(ref[domain], .90)
                    err = error[mask]
                    metrics.update(local_mae=float(np.abs(err).mean()),
                        chroma_residual=float(np.abs(err-err.mean(axis=1,keepdims=True)).mean()),
                        peak_luminance95=float(np.quantile(lum[domain],.95)),
                        teacher_peak95=float(np.quantile(ref[domain],.95)),
                        bright_area_ratio=float((lum[domain]>=threshold).sum()/max(1,(ref[domain]>=threshold).sum())))
                    raw = model.radiances
                    nzero = (raw == 0).sum(dim=1)
                    model.radiances = torch.stack(((nzero==1)|(nzero==2),nzero==3,nzero>=0),dim=1).to(raw)
                    try:
                        visibility = array(Differentiable_EAG_OptiX_nobounce(c,renderers[k],model)[0].image_radiance)
                    finally:
                        model.radiances = raw
                    w = visibility[mask].sum(axis=0,dtype=np.float64)
                    metrics["partial_zero_visible_fraction"] = float(w[0]/max(1e-9,w[2]))
                    metrics["all_zero_visible_fraction"] = float(w[1]/max(1e-9,w[2]))
                row[k] = metrics
                crops.extend([srgb(a),np.clip(np.abs(srgb(a)-srgb(b))*4,0,1)])
            canvas = np.concatenate([v[y:y+64,x:x+64] for v in crops],axis=1)
            Image.fromarray(np.rint(canvas*255).astype(np.uint8)).resize((960,192),Image.Resampling.NEAREST).save(args.out/(c.name+".png"))
            rows[c.name] = row
    means = {}
    for k in models:
        keys = sorted(set().union(*(v[k].keys() for v in rows.values())))
        means[k] = {m:float(np.mean([v[k][m] for v in rows.values() if m in v[k]])) for m in keys}
    save(args.out/"evaluation.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        scene=args.scene,split=args.split,edited=digest(args.edited),baked=digest(args.baked),
        teachers=digest(args.teachers/"teachers.json"),names=digest(args.names),views=rows,means=means))


if __name__ == "__main__":
    main()
