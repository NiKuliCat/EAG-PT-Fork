"""Run a one-step Kitchen Stage 2 handoff on a training view with both material classes."""
import argparse
from pathlib import Path

import numpy as np

from _scripts.kitchen_render_comparison import camera_schedule, save, sha256


def check_ply(source, updated):
    from plyfile import PlyData

    before, after = (PlyData.read(p)["vertex"].data for p in (source, updated))
    if before.shape != after.shape or before.dtype.names != after.dtype.names:
        raise ValueError("The Stage 2 checkpoint changed the PLY schema or Gaussian count.")
    for name in ("albedos_0", "albedos_1", "albedos_2", "roughnesses", "metallics"):
        for values in (before[name], after[name]):
            if not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Invalid PBR value in {name}")
    if np.max(np.abs(before["metallics"])) > 2e-6:
        raise ValueError("Expected a Kitchen Stage 1 checkpoint with fixed near-zero Metallic.")
    frozen = {}
    for name in before.dtype.names:
        if name == "metallics":
            continue
        # Frozen activated parameters can change slightly after a sigmoid/logit or quaternion round trip.
        if not np.isfinite(before[name]).all() or not np.isfinite(after[name]).all():
            raise ValueError(f"Nonfinite frozen PLY field {name}")
        np.testing.assert_allclose(before[name], after[name], atol=2e-6, rtol=2e-6)
        frozen[name] = float(np.abs(after[name] - before[name]).max())
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the disposable ARM PLY and receipt")
    parser.add_argument("--frame", type=int, default=101)
    args = parser.parse_args()

    import torch
    import eag_pt_tracer_optix as optix
    from libraries.classes import (
        Differentiable_EAG_OptiX_materialpass, EAGNvsDataset, EmissionAwareGaussians,
        LearnableEmissionAwareGaussians,
    )
    from libraries.configs import TracerConfig
    from libraries.utilities import setup_torch_and_random

    setup_torch_and_random()
    config = TracerConfig(argparse.ArgumentParser())
    config.PBR_ENABLED = config.DATASET_IS_SYNTHETIC = True
    config.PBR_STAGE, config.PBR_ITERATIONS = 2, 1
    config.NVS_DATASET_PATH = args.dataset
    config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA = 1.0
    config.OUTPUT_FOLDER_PATH = args.output
    names, _ = camera_schedule(args.dataset, str(args.frame), 1)
    cameras = EAGNvsDataset.LoadBlenderTransformsJson(
        config, args.dataset / "transforms.json", frame_names=names,
    )
    camera, = cameras
    target = camera.gt_image_metallic.cuda()
    depth = camera.gt_image_depth.cuda()
    valid = (depth > 0) & (depth < 1e8) & (camera.gt_image_emissive.cuda() == 0)
    metal = valid & (target > .5)
    dielectric = valid & (target <= .05)
    if not (metal.any() and dielectric.any() and torch.isfinite(target).all()):
        raise ValueError(f"{camera.name} must contain finite metallic and dielectric targets.")

    initial_hash = sha256(args.checkpoint)
    source = EmissionAwareGaussians.LoadPly(args.checkpoint)
    model = LearnableEmissionAwareGaussians(source, EAGNvsDataset(cameras, []))
    initial = config.PBR_METALLIC_STAGE2_INITIAL
    renderer = optix.SampleRenderer()
    vertices, indices = source.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vertices, indices = vertices.contiguous(), indices.contiguous()
    renderer.buildAccel(vertices.shape[0], vertices.data_ptr(), indices.shape[0], indices.data_ptr())

    @torch.no_grad()
    def measure(gaussians):
        pred = Differentiable_EAG_OptiX_materialpass(camera, renderer, gaussians)[2]
        mask = depth > 0  # Same reduction and mask as the production Stage 2 training objective.
        loss = torch.nn.functional.smooth_l1_loss(pred * mask, target * mask)
        return {"smooth_l1": loss.item(), "metal_mae": (pred[metal] - target[metal]).abs().mean().item(),
                "dielectric_mae": (pred[dielectric] - target[dielectric]).abs().mean().item()}

    source.metallics = torch.full_like(source.metallics, initial)
    before = measure(source)
    args.output.mkdir(parents=True, exist_ok=False)
    model.optimizePbrMaterials(config)
    grad = model.parameters_metallics.grad
    if grad is None or not torch.isfinite(grad).all() or not (grad.min() < 0 < grad.max()):
        raise RuntimeError(f"Expected finite gradients of both signs for Metallic on {camera.name}")
    updated = args.output / "optimized-2d-gaussians_pbr_arm.ply"
    reloaded = EmissionAwareGaussians.LoadPly(updated)
    frozen = check_ply(args.checkpoint, updated)
    after = measure(reloaded)
    if not after["smooth_l1"] < before["smooth_l1"]:
        raise RuntimeError(f"Stage 2 did not reduce the sampled Metallic objective: {before} -> {after}")
    delta = reloaded.metallics - initial
    increased = int((delta > 1e-7).sum().item())
    decreased = int((delta < -1e-7).sum().item())
    if not (increased and decreased):
        raise RuntimeError("Saved Metallic must respond in both directions around initialization.")
    if sha256(args.checkpoint) != initial_hash:
        raise RuntimeError("The handoff changed its input checkpoint.")
    save(args.output / "handoff.json", {
        "stage": 2, "iterations": 1, "frame": camera.name, "split": "train", "gaussians": source.count,
        "metal_pixels": int(metal.sum().item()), "dielectric_pixels": int(dielectric.sum().item()),
        "initial_metallic": initial, "lr": config.LEARNING_RATE_METALLIC,
        "gradient_l2": grad.norm().item(), "gradient_min": grad.min().item(), "gradient_max": grad.max().item(),
        "increased": increased, "decreased": decreased,
        "output_metallic_min": reloaded.metallics.min().item(), "output_metallic_max": reloaded.metallics.max().item(),
        "before": before, "after_reload": after, "frozen_field_max_abs_delta": frozen,
        "stage1_sha256": initial_hash, "smoke_stage2_sha256": sha256(updated),
        "camera_manifest_sha256": sha256(args.dataset / "transforms.json"),
        "metallic_gt_sha256": sha256(args.dataset / "Metallic" / (camera.name + ".exr")),
    })


if __name__ == "__main__":
    main()
