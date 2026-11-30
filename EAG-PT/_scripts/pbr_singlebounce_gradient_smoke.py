"""Check fixed-proposal single-bounce material gradients on a Linux OptiX build."""

import argparse
from types import SimpleNamespace

import torch
import eag_pt_tracer_optix as optix

from libraries.classes import (
    Differentiable_EAG_OptiX_singlebounce,
    EmissionAwareGaussians,
)
from libraries.utilities import setup_torch_and_random


@torch.no_grad()
def centered_differences(render_loss, material):
    # Leave enough separation for differences of FP32 render outputs.
    step = 0.002
    baseline = material.clone()
    gradient = torch.empty_like(material)
    for row in range(material.shape[0]):
        for channel in range(material.shape[1]):
            value = material[row, channel]
            value.copy_(baseline[row, channel] + step)
            plus = render_loss().item()
            value.copy_(baseline[row, channel] - step)
            minus = render_loss().item()
            value.copy_(baseline[row, channel])
            gradient[row, channel] = (plus - minus) / (2.0 * step)
    return gradient


def main(lambert=False):
    setup_torch_and_random()
    # The camera ray hits only the receiver. Reflected rays can see the
    # off-axis light behind the camera, which gives a measurable roughness slope.
    surfels = EmissionAwareGaussians(
        count=2,
        positions=torch.tensor([[0.0, 0.0, 1.0], [1.1, -0.1, 0.0]]),
        scales=torch.tensor([[0.3, 0.3], [0.22, 0.7]]),
        quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        opacities=torch.tensor([[0.75], [0.85]]),
        radiances=torch.tensor([[0.15, 0.25, 0.35], [4.0, 2.4, 1.3]]),
        emissives=torch.tensor([[0.3], [1.0]]),
        albedos=torch.tensor([[0.35, 0.5, 0.65], [0.2, 0.4, 0.6]], requires_grad=True),
        roughnesses=torch.tensor([[0.62], [0.52]], requires_grad=True),
        metallics=torch.tensor([[0.4], [0.3]], requires_grad=True),
    )
    # Keep the camera ray off the receiver's shared triangle edge.
    rays = SimpleNamespace(
        origins=torch.tensor([[0.15, 0.0, 0.05]]),
        directions=torch.tensor([[0.0, 0.0, 1.0]]),
    )
    camera = SimpleNamespace(image_height=1, image_width=1, generateRays=lambda: rays)

    renderer = optix.SampleRenderer()
    if lambert:
        renderer.setPbrLambertShading(True)
    vertices, indices = (
        surfels.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
    )
    vertices, indices = vertices.contiguous(), indices.contiguous()
    renderer.buildAccel(len(vertices), vertices.data_ptr(), len(indices), indices.data_ptr())
    channel_weights = torch.tensor([0.29, 0.53, 0.85])

    def render_loss():
        rgb, _ = Differentiable_EAG_OptiX_singlebounce(
            camera, 256, renderer, surfels, fixed_proposal=True
        )
        if not torch.isfinite(rgb).all():
            raise AssertionError("Single-bounce radiance contains a nonfinite value.")
        return (rgb * channel_weights).sum()

    render_loss().backward()
    for name, material in (
        ("BaseColor", surfels.albedos),
        ("Roughness", surfels.roughnesses),
        ("Metallic", surfels.metallics),
    ):
        actual = material.grad
        if actual is None or not torch.isfinite(actual).all():
            raise AssertionError(f"{name} gradient is missing or nonfinite.")
        expected = centered_differences(render_loss, material)
        if lambert and name != "BaseColor":
            torch.testing.assert_close(expected, torch.zeros_like(expected), rtol=0, atol=1e-7)
            torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=1e-7)
        elif not (expected[0].abs() > 1e-4).all():
            raise AssertionError(f"{name} finite differences are degenerate: {expected[0]}")
        torch.testing.assert_close(actual[0], expected[0], rtol=0.02, atol=3e-4)
        # The light supplies fixed incident radiance, so its material has zero gradient.
        zero = torch.zeros_like(expected[1])
        torch.testing.assert_close(expected[1], zero, rtol=0.0, atol=1e-7)
        torch.testing.assert_close(actual[1], zero, rtol=0.0, atol=1e-7)
        print(f"{name}: backward={actual[0].tolist()}, finite difference={expected[0].tolist()}")

    print(f"OptiX extension: {optix.__file__}")
    print("Fixed-proposal single-bounce material gradient check passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambert", action="store_true")
    main(parser.parse_args().lambert)
