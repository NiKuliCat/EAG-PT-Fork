"""Check material-pass forward and backward after rebuilding the OptiX tracer."""

import math
from types import SimpleNamespace

import torch
import eag_pt_tracer_optix as optix

from libraries.classes import (
    Differentiable_EAG_OptiX_materialpass,
    EmissionAwareGaussians,
)
from libraries.utilities import setup_torch_and_random


def main():
    setup_torch_and_random()
    surfels = EmissionAwareGaussians(
        count=1,
        positions=torch.tensor([[0.0, 0.0, 1.0]]),
        scales=torch.tensor([[0.3, 0.3]]),
        quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        opacities=torch.tensor([[0.75]]),
        radiances=torch.zeros((1, 3)),
        emissives=torch.zeros((1, 1)),
        albedos=torch.tensor([[0.2, 0.4, 0.6]], requires_grad=True),
        roughnesses=torch.tensor([[0.5]], requires_grad=True),
        metallics=torch.tensor([[0.3]], requires_grad=True),
    )
    # Offset the ray within the quad to avoid hitting the shared triangle edge.
    rays = SimpleNamespace(
        origins=torch.tensor([[0.15, 0.0, 0.0]]),
        directions=torch.tensor([[0.0, 0.0, 1.0]]),
    )
    camera = SimpleNamespace(image_height=1, image_width=1, generateRays=lambda: rays)

    renderer = optix.SampleRenderer()
    vertices, indices = (
        surfels.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    )
    vertices, indices = vertices.contiguous(), indices.contiguous()
    renderer.buildAccel(len(vertices), vertices.data_ptr(), len(indices), indices.data_ptr())
    outputs = Differentiable_EAG_OptiX_materialpass(camera, renderer, surfels)
    materials = (surfels.albedos, surfels.roughnesses, surfels.metallics)
    weight = 0.75 * math.exp(-0.5 * (0.15 / 0.3) ** 2)
    for value, output in zip(materials, outputs):
        torch.testing.assert_close(output.reshape_as(value), value.detach() * weight)

    sum(output.sum() for output in outputs).backward()
    for value in materials:
        torch.testing.assert_close(value.grad, torch.full_like(value, weight))

    print(f"OptiX extension: {optix.__file__}")
    print("Material pass forward/backward passed on one Gaussian and one ray.")


if __name__ == "__main__":
    main()
