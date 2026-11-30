"""Verify the Stage 0 checkpoint against development RGB, ray distance, normals and emitters."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from _scripts.kitchen_render_comparison import save, sha256
from _scripts.metal_studio_fit import release
from libraries.classes import Differentiable_EAG_OptiX_nobounce, EAGNvsDataset, EAGTracingResult, EmissionAwareGaussians
from libraries.configs import TracerConfig
from libraries.radiance_bake import build_renderer
from libraries.utilities import setup_torch_and_random


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","checkpoint","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--engineering-one-view",action="store_true")
    args = p.parse_args()
    identities = release(args.dataset)["dev"]
    if args.engineering_one_view:
        identities = identities[:1]
    cfg = TracerConfig(parser=argparse.ArgumentParser())
    cfg.NVS_DATASET_PATH = args.dataset/"L0"
    cfg.DATASET_IS_SYNTHETIC = cfg.PBR_ENABLED = True
    cfg.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = 1.
    setup_torch_and_random()
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(cfg,cfg.NVS_DATASET_PATH/"transforms.json",frame_names=identities)
    if set(identities)!={c.name for c in cameras}:
        raise ValueError("Incomplete geometry development set")
    model = EmissionAwareGaussians.LoadPly(args.checkpoint)
    renderer = build_renderer(model)
    rows = {}
    with torch.no_grad():
        for c in cameras:
            image = Differentiable_EAG_OptiX_nobounce(c,renderer,model)[0]
            alpha = image.image_alpha[0]
            depth = c.gt_image_depth[0].to(alpha)
            normal = c.gt_image_normal[:3].to(alpha)
            gt = c.gt_image_radiance_rgb_linear_premultiplied[:3].to(alpha)
            valid = (depth>0)&(depth<1e8)&torch.isfinite(depth)
            hit = valid&(alpha>.5)
            nvalid = hit&(normal.norm(dim=0)>.5)&(image.image_normal.norm(dim=0)>1e-6)
            if not hit.any() or not nvalid.any():
                raise ValueError(f"No overlapping source surface at {c.name}")
            rgb = image.image_radiance
            predicted_depth = EAGTracingResult.DeriveDepthFromDistanceGivenCamera(
                buffer_distances=image.buffer_distances, camera=c)[0] / alpha.clamp_min(1e-6)
            alignment = (F.normalize(image.image_normal,dim=0)*F.normalize(normal,dim=0)).sum(0).clamp(-1,1)
            angular = torch.rad2deg(alignment[nvalid].acos())
            emit = c.gt_image_emissive[0].to(alpha)>.5
            pred_emit = image.image_emissive[0]>.1
            rows[c.name] = {"valid_depth":int(valid.sum()),"hits":int(hit.sum()),"normals":int(nvalid.sum()),
                "image_pixels":alpha.numel(),"rgb_linear_l1_sum":float((rgb-gt).abs().mean(0).double().sum()),
                "depth_abs_sum":float((predicted_depth-depth).abs()[hit].double().sum()),
                "normal_angle_deg_sum":float(angular.double().sum()),"emit_tp":int((emit&pred_emit).sum()),
                "emit_fp":int((~emit&pred_emit).sum()),"emit_fn":int((emit&~pred_emit).sum())}
    totals = {key:sum(row[key] for row in rows.values()) for key in next(iter(rows.values()))}
    union = totals["emit_tp"]+totals["emit_fp"]+totals["emit_fn"]
    metrics = {"rgb_linear_mae":totals["rgb_linear_l1_sum"]/totals["image_pixels"],
        "valid_depth_hit_fraction":totals["hits"]/totals["valid_depth"],
        "alpha_normalized_camera_z_mae":totals["depth_abs_sum"]/totals["hits"],
        "signed_normal_mean_angle_degrees":totals["normal_angle_deg_sum"]/totals["normals"],
        "emitter_iou":totals["emit_tp"]/union if union else None}
    json.dumps(metrics,allow_nan=False)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"geometry.json",{"split":"dev","engineering_one_view":args.engineering_one_view,
             "model_sha256":sha256(args.checkpoint),"metrics":metrics,"totals":totals,"per_camera":rows})


if __name__=="__main__":
    main()
