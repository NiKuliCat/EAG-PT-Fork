"""Attribute paired HDR residuals and measure teacher variation at fixed world points."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from _scripts.baking_diagnosis import diagnostic_region
from _scripts.kitchen_render_comparison import save
from _scripts.roadmap_bake import array
from _scripts.run_baking_quality import read
from _scripts.score_window_edit import psnr, srgb
from libraries.bake_teachers import digest, teacher_paths
from libraries.classes import Differentiable_EAG_OptiX_nobounce, EAGNvsDataset, EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.radiance_bake import build_renderer
from libraries.utilities import UTILITIES_COLOUR, UTILITIES_IO, setup_torch_and_random

LUMA = np.array([.2126, .7152, .0722])


def kitchen_masks(camera, teacher):
    luminance = teacher @ LUMA
    bins = np.digitize(luminance, [.01, .1, 1., 4.])
    # Masks describe source geometry before the edit. The teacher defines all bins.
    light = camera.gt_image_emissive[0].numpy() > .5
    normal = array(camera.gt_image_normal)
    wall = (np.abs(normal[..., :2]).max(-1) > .90) & (np.abs(normal[..., 2]) < .2)
    regions = np.where(light, 0, np.where(wall, 1, 2))
    return {f"{name}/bin{n}": (regions == i) & (bins == n)
            for i, name in enumerate(("source-emitter", "wall", "other")) for n in range(5)}


def surface_points():
    # Interior of the alloy block's flat top, outside the .105 m bevel.
    xx, yy = np.meshgrid(np.linspace(-.28, .28, 9), np.linspace(-.23, .23, 9))
    c, s = np.cos(.25), np.sin(.25)
    return np.column_stack((.52+c*xx.ravel()-s*yy.ravel(), .23+s*xx.ravel()+c*yy.ravel(),
                            np.full(xx.size, 1.10)))


def probe(camera, xyz, domain, images):
    center = camera.camera_t.cpu().numpy()
    delta = xyz-center
    local = delta @ camera.camera_R.cpu().numpy()
    z = -local[:, 2]
    u = np.floor(camera.center_x + camera.focal_x*local[:, 0]/z).astype(int)
    v = np.floor(camera.center_y - camera.focal_y*local[:, 1]/z).astype(int)
    depth = camera.gt_image_depth[0].numpy()
    observations = {}
    for i, (x, y) in enumerate(zip(u, v)):
        if not (center[2] > 1.1 and z[i] > 0 and 1 <= x < 539 and 1 <= y < 359):
            continue
        patch = np.s_[y-1:y+2, x-1:x+2]
        distance = np.linalg.norm(delta[i])
        if not domain[patch].all() or abs(float(depth[y, x])-distance) > .035:
            continue
        observations[i] = dict(direction=(-delta[i]/distance).tolist(), pixel=[int(x), int(y)],
                               **{k: a[patch].mean(axis=(0, 1)).tolist() for k, a in images.items()})
    return observations


def angular_probe(observations):
    points = {}
    for i in range(81):
        train, dev = [[r[i] for r in observations[split] if i in r] for split in ("train", "dev")]
        if len(train) < 6 or not dev:
            continue
        dirs = np.array([r["direction"] for r in train])
        X = np.column_stack((np.ones(len(train)), dirs))
        if np.linalg.matrix_rank(X) < 4:
            continue
        Y = np.array([r["teacher"] for r in train])
        coeff = np.linalg.lstsq(X, Y, rcond=None)[0]
        truth = np.array([r["teacher"] for r in dev])
        pred = np.array([[1, *r["direction"]] for r in dev]) @ coeff
        points[i] = dict(train=len(train), dev=len(dev), angle_span_deg=float(np.degrees(
            np.arccos(np.clip((dirs@dirs.T).min(), -1, 1)))),
            teacher_luma_span=float(np.ptp(Y @ LUMA)),
            fixed_dev_mae=float(np.abs(truth-Y.mean(0)).mean()),
            first_order_dev_mae=float(np.abs(truth-np.maximum(0, pred)).mean()))
    if not points:
        raise ValueError("No registered alloy surface point has enough directions")
    return dict(points=points, means={k:float(np.mean([r[k] for r in points.values()]))
                                      for k in next(iter(points.values()))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "previous", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--scene", choices=("kitchen", "metal-studio"), required=True)
    args = p.parse_args()
    scene = args.scene
    old, prev = args.baseline/("baking-"+scene), args.previous/scene
    args.out.mkdir(parents=True, exist_ok=False)
    setup_torch_and_random()
    inputs, lock = read(old/"result.json")["inputs"], read(prev/"candidate-lock.json")
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    dataset = Path(inputs["dataset"])
    cfg.NVS_DATASET_PATH = dataset
    cfg.PBR_ENABLED = True
    cfg.PBR_USE_LEGACY_DATASET = not (dataset/"Image").is_dir()
    cfg.DATASET_IS_SYNTHETIC = not cfg.PBR_USE_LEGACY_DATASET
    cfg.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = 1.
    edited = old/"train64/edited.ply"
    paths = {"original":old/"fit/baked.ply", "lr001":prev/"lr001-fit/baked.ply"}
    fingerprints = {k:digest(path) for k, path in paths.items()}
    if list(fingerprints.values()) != [lock["models"][k] for k in ("baseline", "candidate")] or digest(edited)!=inputs["edited_model"]:
        raise ValueError("Archived models changed")
    models = {k:EmissionAwareGaussians.LoadPly(path) for k, path in paths.items()}
    renderers = {k:build_renderer(m) for k, m in models.items()}
    splits, probes, source = {}, {}, {}
    for split in ("train", "dev"):
        names = read(prev/(split+".json"))
        teachers = old/"train64" if split == "train" else prev/"dev64"
        cams = EAGNvsDataset.LoadBlenderTransformsJson(cfg, dataset/"transforms.json", frame_names=names)
        by_name = {c.name:c for c in cams}
        cams = [by_name[n] for n in names]
        teacher_files = teacher_paths(teachers, cams, edited, require_manifest=True, split=split, allow_subset=True)
        source[split] = dict(teachers=digest(teachers/"teachers.json"), names=digest(prev/(split+".json")))
        rows, observations = {}, []
        with torch.no_grad():
            for c, path in zip(cams, teacher_files, strict=True):
                teacher = UTILITIES_IO.ReadExrImage(path)[:3].cpu()
                b = array(teacher)
                mask, domain, _ = diagnostic_region(c, b, scene)
                groups = kitchen_masks(c, b) if scene == "kitchen" else {}
                images, row = {"teacher":b}, {}
                for k, model in models.items():
                    image = Differentiable_EAG_OptiX_nobounce(c, renderers[k], model)[0].image_radiance.cpu()
                    a = images[k] = array(image)
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError(f"Nonfinite image at {c.name}")
                    error = a-b
                    ae = np.abs(error).mean(-1)
                    row[k] = dict(linear_mae=float(ae.mean()), local_mae=float(ae[mask].mean()) if mask.any() else None,
                                  pq_l1=float((UTILITIES_COLOUR.LinearToPq(image)-UTILITIES_COLOUR.LinearToPq(teacher)).abs().mean()),
                                  srgb_psnr=psnr((srgb(a)-srgb(b))**2, np.ones(b.shape[:2], bool)))
                    if groups:
                        bias = error @ LUMA
                        row[k]["bins"] = {key:dict(pixels=int(g.sum()), abs_sum=float(ae[g].sum(dtype=np.float64)),
                                                   bias_sum=float(bias[g].sum())) for key, g in groups.items()}
                if scene == "metal-studio":
                    observations.append(probe(c, surface_points(), domain, images))
                rows[c.name] = row
        splits[split], probes[split] = rows, observations
    report = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), scene=scene,
                  models=fingerprints, source=source, views=splits, bin_edges=[.01,.1,1.,4.])
    if scene == "metal-studio":
        report.update(angular=angular_probe(probes), samples=probes, world_points=surface_points().tolist())
    save(args.out/"residuals.json",report)


if __name__ == "__main__":
    main()
