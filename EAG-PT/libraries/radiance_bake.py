"""Radiance-only optimization with the fixed EAG geometry acceleration structure."""

import json
from pathlib import Path
import random
import time

import numpy as np
from plyfile import PlyData
import torch
import eag_pt_tracer_optix

from libraries.bake_teachers import digest
from libraries.classes import Differentiable_EAG_OptiX_nobounce
from libraries.utilities import UTILITIES_COLOUR


def build_renderer(model):
    renderer = eag_pt_tracer_optix.SampleRenderer()
    vertices, indices = model.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    vertices, indices = vertices.contiguous(), indices.contiguous()
    renderer.buildAccel(len(vertices), vertices.data_ptr(), len(indices), indices.data_ptr())
    return renderer


def save_frozen_model(source, output, colors):
    ply = PlyData.read(str(source), mmap=False)
    vertices = ply["vertex"].data
    params = [f"radiances_{i}" for i in range(3)]
    if not np.isfinite(colors).all() or colors.shape != (len(vertices), 3):
        raise ValueError("Invalid optimized radiance")
    for i, name in enumerate(params):
        vertices[name] = colors[:, i]
    ply.write(str(output))
    saved, original = PlyData.read(str(output)), PlyData.read(str(source))
    frozen = []
    for name in original["vertex"].data.dtype.names:
        if name not in params:
            if saved["vertex"][name].tobytes() != original["vertex"][name].tobytes():
                raise ValueError(f"Frozen field changed: {name}")
            frozen.append(name)
    return frozen


def train_radiance(model, cameras, source, output, *, steps=3000, lr=.01, seed=0, scale_hdr_step=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"baked.ply").exists() or steps < 1 or lr <= 0 or not cameras:
        raise ValueError("Expected a fresh bake output with cameras and a positive training budget")
    renderer = build_renderer(model)
    colors = torch.nn.Parameter(model.radiances.detach().clone())
    model.radiances = colors
    gain = colors.detach().amax(dim=1, keepdim=True).clamp(min=1) if scale_hdr_step else None
    optimizer = torch.optim.Adam([colors], lr=lr)
    rng, losses = random.Random(seed), []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(steps):
        camera = rng.choice(cameras)
        teacher = camera.gt_image_radiance_rgb_linear_premultiplied[:3].to(colors.device)
        optimizer.zero_grad(set_to_none=True)
        image = Differentiable_EAG_OptiX_nobounce(camera, renderer, model)[0].image_radiance
        loss = (UTILITIES_COLOUR.LinearToPq(image) - UTILITIES_COLOUR.LinearToPq(teacher)).abs().mean()
        loss.backward()
        if not torch.isfinite(loss) or colors.grad is None or not torch.isfinite(colors.grad).all():
            raise ValueError(f"Invalid baking loss or gradient at {camera.name}, step {step+1}")
        if gain is not None:
            before = colors.detach().clone()
        optimizer.step()
        with torch.no_grad():
            if gain is not None:
                colors.copy_(torch.lerp(before, colors, gain))
            colors.clamp_(min=0)
        losses.append([step+1, camera.name, loss.item()])
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    target = output/"baked.ply"
    frozen = save_frozen_model(source, target, colors.detach().cpu().numpy())
    receipt = {"steps": steps, "objective": "mean PQ L1", "lr": lr, "seed": seed, "seconds": duration,
               "device": torch.cuda.get_device_name(), "peak_pytorch_bytes": torch.cuda.max_memory_allocated(),
               "edited_sha256": digest(source), "baked_sha256": digest(target), "bytes": target.stat().st_size,
               "gaussians": len(colors), "frozen_fields": frozen, "camera_sequence_and_loss": losses}
    if gain is not None:
        receipt["adam_step_gain"] = dict(rule="max(1, initial max RGB)",
                                         affected=int((gain > 1).sum()), maximum=float(gain.max()))
    (output/"bake.json").write_text(json.dumps(receipt, allow_nan=False)+"\n")
    return receipt
