from __future__ import annotations

import pathlib, json, math, math, time, random, os, copy


import numpy as np
import torch
import plyfile
import einops
import tqdm
import open3d as o3d

import torch.nn.functional as F

from libraries.configs import TracerConfig
from libraries.camera_splits import load_camera_split
from libraries.bake_teachers import record_teacher, write_manifest
from libraries.pbr_roughness import build_roughness_neighbor_edges, roughness_neighbor_loss
from libraries.utilities import (
    ExLog,
    ExTimer,
    UTILITIES_IO,
    UTILITIES_IMAGE,
    UTILITY_FLIP,
    UTILITIES_COLOUR,
)


import eag_pt_tracer_optix
from libraries.kitchen_relighting import configure_window_clip

# [START: add backward]


def Differentiable_EAG_OptiX_nobounce(
    camera: EAGCamera,
    sample_renderer: eag_pt_tracer_optix.SampleRenderer,
    surfels: EmissionAwareGaussians,
) -> tuple[EAGTracingResult, float]:
    (
        pixels_hitcounts,
        pixels_alphas,
        pixels_distances,
        pixels_normals,
        pixels_radiances,
        pixels_emissives,
        pixels_albedos,
        time_duration,
    ) = EAG_OptiX_nobounce.apply(
        camera,
        sample_renderer,
        surfels.positions,
        surfels.scales,
        surfels.quaternions,
        surfels.opacities,
        surfels.radiances,
        surfels.emissives,
        surfels.albedos,
    )
    render_results = EAGTracingResult(
        buffer_hitcounts=pixels_hitcounts,
        buffer_alphas=pixels_alphas,
        buffer_distances=pixels_distances,
        buffer_normals=pixels_normals,
        buffer_radiances=pixels_radiances,
        buffer_emissives=pixels_emissives,
        buffer_albedos=pixels_albedos,
    )
    render_results.convertBuffersToImages(
        image_height=camera.image_height,
        image_width=camera.image_width,
    )
    return render_results, time_duration


class EAG_OptiX_nobounce(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        camera: EAGCamera,
        sample_renderer: eag_pt_tracer_optix.SampleRenderer,
        surfels_positions: torch.Tensor,
        surfels_scales: torch.Tensor,
        surfels_quaternions: torch.Tensor,
        surfels_opacities: torch.Tensor,
        surfels_radiances: torch.Tensor,
        surfels_emissives: torch.Tensor,
        surfels_albedos: torch.Tensor,
    ):

        camera_image_height = camera.image_height
        camera_image_width = camera.image_width
        rays = camera.generateRays()
        rays_origins = rays.origins
        rays_directions = rays.directions

        pixels_alphas = torch.zeros(
            (camera.image_height * camera.image_width, 1),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_distances = torch.zeros(
            (camera.image_height * camera.image_width, 1),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_normals = torch.zeros(
            (camera.image_height * camera.image_width, 3),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_radiances = torch.zeros(
            (camera.image_height * camera.image_width, 3),
            dtype=torch.float32,
            device="cuda",
        )

        pixels_emissives = torch.zeros(
            (camera.image_height * camera.image_width, 1),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_albedos = torch.zeros(
            (camera.image_height * camera.image_width, 3),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_hitcounts = torch.zeros(
            (camera.image_height * camera.image_width, 1),
            dtype=torch.int32,
            device="cuda",
        )

        time_start = time.perf_counter()
        sample_renderer.nobounce(
            # [numbers]
            camera_image_height,
            camera_image_width,
            # [input - surfels]
            surfels_positions.contiguous().data_ptr(),
            surfels_scales.contiguous().data_ptr(),
            surfels_quaternions.contiguous().data_ptr(),
            surfels_opacities.contiguous().data_ptr(),
            surfels_radiances.contiguous().data_ptr(),
            surfels_emissives.contiguous().data_ptr(),
            surfels_albedos.contiguous().data_ptr(),
            # [input - rays]
            rays_origins.contiguous().data_ptr(),
            rays_directions.contiguous().data_ptr(),
            # [output - results]
            pixels_hitcounts.contiguous().data_ptr(),
            pixels_alphas.contiguous().data_ptr(),
            pixels_distances.contiguous().data_ptr(),
            pixels_normals.contiguous().data_ptr(),
            pixels_radiances.contiguous().data_ptr(),
            pixels_emissives.contiguous().data_ptr(),
            pixels_albedos.contiguous().data_ptr(),
        )
        time_end = time.perf_counter()
        time_duration = time_end - time_start

        ctx.camera_image_height = camera_image_height
        ctx.camera_image_width = camera_image_width
        ctx.sample_renderer = sample_renderer
        ctx.save_for_backward(
            surfels_positions,
            surfels_scales,
            surfels_quaternions,
            surfels_opacities,
            surfels_radiances,
            surfels_emissives,
            surfels_albedos,
            rays_origins,
            rays_directions,
            pixels_radiances,
            pixels_emissives,
            pixels_alphas,
            pixels_normals,
            pixels_distances,
        )

        return (
            pixels_hitcounts,
            pixels_alphas,
            pixels_distances,
            pixels_normals,
            pixels_radiances,
            pixels_emissives,
            pixels_albedos,
            time_duration,
        )

    @staticmethod
    def backward(
        ctx,
        _useless_d_L_d_pixels_hitcounts,
        d_L_d_pixels_alphas,
        d_L_d_pixels_distances,
        d_L_d_pixels_normals,
        d_L_d_pixels_radiances,
        d_L_d_pixels_emissives,
        d_L_d_pixels_albedos,
        _useless_d_L_d_time_duration,
    ):
        # [get saved from ctx]

        camera_image_height = ctx.camera_image_height
        camera_image_width = ctx.camera_image_width
        sample_renderer = ctx.sample_renderer
        (
            surfels_positions,
            surfels_scales,
            surfels_quaternions,
            surfels_opacities,
            surfels_radiances,
            surfels_emissives,
            surfels_albedos,
            rays_origins,
            rays_directions,
            pixels_radiances,
            pixels_emissives,
            pixels_alphas,
            pixels_normals,
            pixels_distances,
        ) = ctx.saved_tensors

        # [create outputs]

        count_surfels = surfels_positions.shape[0]

        d_L_d_surfels_radiances = torch.zeros(
            (count_surfels, 3),
            dtype=torch.float32,
            device="cuda",
        )
        d_L_d_surfels_emissives = torch.zeros(
            (count_surfels, 1),
            dtype=torch.float32,
            device="cuda",
        )
        d_L_d_surfels_opacities = torch.zeros(
            (count_surfels, 1),
            dtype=torch.float32,
            device="cuda",
        )
        d_L_d_surfels_scales = torch.zeros(
            (count_surfels, 2),
            dtype=torch.float32,
            device="cuda",
        )
        d_L_d_surfels_positions = torch.zeros(
            (count_surfels, 3),
            dtype=torch.float32,
            device="cuda",
        )
        d_L_d_surfels_quaternions = torch.zeros(
            (count_surfels, 4),
            dtype=torch.float32,
            device="cuda",
        )

        # [call backward]

        sample_renderer.nobounce_backward(
            # [numbers]
            camera_image_height,
            camera_image_width,
            # [input - surfels]
            surfels_positions.contiguous().data_ptr(),
            surfels_scales.contiguous().data_ptr(),
            surfels_quaternions.contiguous().data_ptr(),
            surfels_opacities.contiguous().data_ptr(),
            surfels_radiances.contiguous().data_ptr(),
            surfels_emissives.contiguous().data_ptr(),
            surfels_albedos.contiguous().data_ptr(),
            # [input - rays]
            rays_origins.contiguous().data_ptr(),
            rays_directions.contiguous().data_ptr(),
            # [backward - input - forward results]
            pixels_radiances.contiguous().data_ptr(),
            pixels_emissives.contiguous().data_ptr(),
            pixels_alphas.contiguous().data_ptr(),
            pixels_normals.contiguous().data_ptr(),
            pixels_distances.contiguous().data_ptr(),
            # [backward - input - pytorch gradients]
            d_L_d_pixels_radiances.contiguous().data_ptr(),  # (WxH, 3)
            d_L_d_pixels_emissives.contiguous().data_ptr(),  # (WxH, 1)
            d_L_d_pixels_alphas.contiguous().data_ptr(),  # (WxH, 1)
            d_L_d_pixels_normals.contiguous().data_ptr(),  # (WxH, 3)
            d_L_d_pixels_distances.contiguous().data_ptr(),
            # [backward - output]
            d_L_d_surfels_radiances.contiguous().data_ptr(),
            d_L_d_surfels_emissives.contiguous().data_ptr(),
            d_L_d_surfels_opacities.contiguous().data_ptr(),
            d_L_d_surfels_scales.contiguous().data_ptr(),
            d_L_d_surfels_positions.contiguous().data_ptr(),
            d_L_d_surfels_quaternions.contiguous().data_ptr(),
        )

        # [return gradients]

        # ExLog(f"{d_L_d_surfels_positions.sum()=}")

        return (
            None,  # camera: EAGCamera
            None,  # sample_renderer: eag_pt_tracer_optix.SampleRenderer
            # start
            d_L_d_surfels_positions,  # surfels_positions: torch.Tensor
            d_L_d_surfels_scales,  # surfels_scales: torch.Tensor
            d_L_d_surfels_quaternions,  # surfels_quaternions: torch.Tensor
            d_L_d_surfels_opacities,  # surfels_opacities: torch.Tensor
            d_L_d_surfels_radiances,  # surfels_radiances: torch.Tensor
            d_L_d_surfels_emissives,  # surfels_emissives: torch.Tensor
            None,  # surfels_albedos: torch.Tensor
        )


def select_frame_cameras(cameras, frame_ids):
    """Resolve requested numeric frame IDs only within the supplied split."""
    if len(set(frame_ids)) != len(frame_ids) or any(i < 0 for i in frame_ids):
        raise ValueError(f"Expected unique nonnegative frame IDs: {frame_ids}")
    selected = {}
    for camera in cameras:
        prefix = str(camera.name).replace("\\", "/").rsplit("/", 1)[-1].split("-", 1)[0]
        if prefix.isdecimal() and int(prefix) in frame_ids:
            key = int(prefix)
            if key in selected:
                raise ValueError(f"Ambiguous frame ID {key}")
            selected[key] = camera
    if missing := set(frame_ids) - selected.keys():
        raise ValueError(f"Missing frame IDs in requested split: {sorted(missing)}")
    return [selected[key] for key in frame_ids]


def singlebounce_rgb_errors(camera, renderer, surfels, spp, cache_gain=None):
    """Return PQ and linear residual magnitudes on the same GT-defined pixels."""
    if spp < 1:
        raise ValueError("Single-bounce SPP must be positive.")
    pixels, _ = Differentiable_EAG_OptiX_singlebounce(
        camera, spp, renderer, surfels, fixed_proposal=True
    )
    if cache_gain is not None:
        from libraries.pbr_cache_calibration import calibrated_radiance
        pixels = calibrated_radiance(camera, renderer, surfels, pixels, cache_gain)
    prediction = pixels.T.reshape(3, camera.image_height, camera.image_width)
    target = camera.gt_image_radiance_rgb_linear_premultiplied[:3].to(pixels.device)
    depth = camera.gt_image_depth[0].to(pixels.device)
    emit = camera.gt_image_emission_rgb[:3].to(pixels.device)
    valid = (depth > 0) & depth.isfinite() & target.isfinite().all(dim=0)
    valid &= emit.abs().amax(dim=0) <= 1e-6
    if not valid.any():
        raise ValueError(f"No valid non-emissive RGB pixels in {camera.name}.")
    prediction, target = prediction[:, valid], target[:, valid]
    if not prediction.isfinite().all():
        raise ValueError(f"Nonfinite single-bounce prediction in {camera.name}.")
    pq = (UTILITIES_COLOUR.LinearToPq(prediction) - UTILITIES_COLOUR.LinearToPq(target)).abs()
    return pq, (prediction - target).abs()


def Differentiable_EAG_OptiX_singlebounce(
    camera: EAGCamera,
    spp: int,
    sample_renderer: eag_pt_tracer_optix.SampleRenderer,
    surfels: EmissionAwareGaussians,
    *,
    fixed_proposal: bool = False,
) -> tuple[torch.Tensor, float]:
    pixels_rendering_radiances, duration = EAG_OptiX_singlebounce.apply(
        camera,
        spp,
        sample_renderer,
        surfels.positions,
        surfels.scales,
        surfels.quaternions,
        surfels.opacities,
        surfels.radiances,
        surfels.emissives,
        surfels.albedos,
        surfels.roughnesses,
        surfels.metallics,
        fixed_proposal,
    )
    return pixels_rendering_radiances, duration


@torch.no_grad()
def EAG_OptiX_materialpass(
    camera: EAGCamera,
    sample_renderer: eag_pt_tracer_optix.SampleRenderer,
    surfels: EmissionAwareGaussians,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rays = camera.generateRays()
    count = camera.image_height * camera.image_width
    basecolor = torch.zeros((count, 3), dtype=torch.float32, device="cuda")
    roughness = torch.zeros((count, 1), dtype=torch.float32, device="cuda")
    metallic = torch.zeros((count, 1), dtype=torch.float32, device="cuda")
    sample_renderer.materialpass(
        camera.image_height,
        camera.image_width,
        surfels.positions.contiguous().data_ptr(),
        surfels.scales.contiguous().data_ptr(),
        surfels.quaternions.contiguous().data_ptr(),
        surfels.opacities.contiguous().data_ptr(),
        surfels.albedos.contiguous().data_ptr(),
        surfels.roughnesses.contiguous().data_ptr(),
        surfels.metallics.contiguous().data_ptr(),
        rays.origins.contiguous().data_ptr(),
        rays.directions.contiguous().data_ptr(),
        basecolor.contiguous().data_ptr(),
        roughness.contiguous().data_ptr(),
        metallic.contiguous().data_ptr(),
    )
    shape = (camera.image_height, camera.image_width)
    return (
        basecolor.reshape(shape[0], shape[1], 3).permute(2, 0, 1),
        roughness.reshape(shape[0], shape[1], 1).permute(2, 0, 1),
        metallic.reshape(shape[0], shape[1], 1).permute(2, 0, 1),
    )



class EAG_OptiX_materialpass(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        camera,
        sample_renderer,
        surfels_positions,
        surfels_scales,
        surfels_quaternions,
        surfels_opacities,
        surfels_albedos,
        surfels_roughnesses,
        surfels_metallics,
    ):
        rays = camera.generateRays()
        count = camera.image_height * camera.image_width
        basecolor = torch.zeros((count, 3), dtype=torch.float32, device="cuda")
        roughness = torch.zeros((count, 1), dtype=torch.float32, device="cuda")
        metallic = torch.zeros((count, 1), dtype=torch.float32, device="cuda")
        sample_renderer.materialpass(
            camera.image_height, camera.image_width,
            surfels_positions.contiguous().data_ptr(),
            surfels_scales.contiguous().data_ptr(),
            surfels_quaternions.contiguous().data_ptr(),
            surfels_opacities.contiguous().data_ptr(),
            surfels_albedos.contiguous().data_ptr(),
            surfels_roughnesses.contiguous().data_ptr(),
            surfels_metallics.contiguous().data_ptr(),
            rays.origins.contiguous().data_ptr(),
            rays.directions.contiguous().data_ptr(),
            basecolor.contiguous().data_ptr(),
            roughness.contiguous().data_ptr(),
            metallic.contiguous().data_ptr(),
        )
        ctx.camera = camera
        ctx.sample_renderer = sample_renderer
        ctx.save_for_backward(
            surfels_positions, surfels_scales, surfels_quaternions,
            surfels_opacities, surfels_albedos, surfels_roughnesses,
            surfels_metallics, rays.origins, rays.directions,
        )
        return basecolor, roughness, metallic

    @staticmethod
    def backward(ctx, d_basecolor, d_roughness, d_metallic):
        (
            positions, scales, quaternions, opacities, albedos,
            roughnesses, metallics, rays_origins, rays_directions,
        ) = ctx.saved_tensors
        da = torch.zeros_like(albedos)
        dr = torch.zeros_like(roughnesses)
        dm = torch.zeros_like(metallics)
        if d_basecolor is None:
            d_basecolor = torch.zeros((ctx.camera.image_height * ctx.camera.image_width, 3), device="cuda")
        if d_roughness is None:
            d_roughness = torch.zeros((ctx.camera.image_height * ctx.camera.image_width, 1), device="cuda")
        if d_metallic is None:
            d_metallic = torch.zeros((ctx.camera.image_height * ctx.camera.image_width, 1), device="cuda")
        ctx.sample_renderer.materialpass_backward(
            ctx.camera.image_height, ctx.camera.image_width,
            positions.contiguous().data_ptr(), scales.contiguous().data_ptr(),
            quaternions.contiguous().data_ptr(), opacities.contiguous().data_ptr(),
            albedos.contiguous().data_ptr(), roughnesses.contiguous().data_ptr(),
            metallics.contiguous().data_ptr(), rays_origins.contiguous().data_ptr(),
            rays_directions.contiguous().data_ptr(),
            d_basecolor.contiguous().data_ptr(),
            d_roughness.contiguous().data_ptr(),
            d_metallic.contiguous().data_ptr(),
            da.contiguous().data_ptr(), dr.contiguous().data_ptr(),
            dm.contiguous().data_ptr(),
        )
        return (None, None, None, None, None, None, da, dr, dm)


def Differentiable_EAG_OptiX_materialpass(
    camera, sample_renderer, surfels
):
    basecolor, roughness, metallic = EAG_OptiX_materialpass.apply(
        camera, sample_renderer,
        surfels.positions, surfels.scales, surfels.quaternions,
        surfels.opacities, surfels.albedos, surfels.roughnesses,
        surfels.metallics,
    )
    shape = (camera.image_height, camera.image_width)
    return (
        basecolor.reshape(shape[0], shape[1], 3).permute(2, 0, 1),
        roughness.reshape(shape[0], shape[1], 1).permute(2, 0, 1),
        metallic.reshape(shape[0], shape[1], 1).permute(2, 0, 1),
    )

class EAG_OptiX_singlebounce(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        camera: EAGCamera,
        spp: int,
        sample_renderer: eag_pt_tracer_optix.SampleRenderer,
        surfels_positions: torch.Tensor,
        surfels_scales: torch.Tensor,
        surfels_quaternions: torch.Tensor,
        surfels_opacities: torch.Tensor,
        surfels_radiances: torch.Tensor,
        surfels_emissives: torch.Tensor,
        surfels_albedos: torch.Tensor,
        surfels_roughnesses: torch.Tensor,
        surfels_metallics: torch.Tensor,
        fixed_proposal: bool = False,
    ):

        camera_image_height = camera.image_height
        camera_image_width = camera.image_width
        count_pixels = camera_image_height * camera_image_width
        rays = camera.generateRays()
        rays_origins = rays.origins.contiguous()
        rays_directions = rays.directions.contiguous()
        # Keep any contiguous copies alive across the native pointer call.
        surfel_buffers = tuple(
            tensor.contiguous()
            for tensor in (
                surfels_positions,
                surfels_scales,
                surfels_quaternions,
                surfels_opacities,
                surfels_radiances,
                surfels_emissives,
                surfels_albedos,
                surfels_roughnesses,
                surfels_metallics,
            )
        )

        pixels_albedos = torch.zeros(
            (count_pixels, 3),
            dtype=torch.float32,
            device="cuda",
        )
        pixels_rendering_radiances = torch.zeros(
            (count_pixels, 3),
            dtype=torch.float32,
            device="cuda",
        )
        # One RGB BaseColor diagonal in legacy mode. Fixed mode also stores
        # one RGB derivative for each of Roughness and Metallic.
        derivative_shape = (count_pixels, 3, 3) if fixed_proposal else (count_pixels, 3)
        d_pixels_rendering_radiances_d_P = torch.zeros(
            derivative_shape,
            dtype=torch.float32,
            device="cuda",
        )

        time_start = time.perf_counter()
        sample_renderer.singlebounce(
            # [numbers]
            camera_image_height,
            camera_image_width,
            spp,
            # [input - surfels]
            *(tensor.data_ptr() for tensor in surfel_buffers),
            # [input - rays]
            rays_origins.data_ptr(),
            rays_directions.data_ptr(),
            # [output - results]
            pixels_albedos.contiguous().data_ptr(),
            pixels_rendering_radiances.contiguous().data_ptr(),
            d_pixels_rendering_radiances_d_P.contiguous().data_ptr(),
            fixed_proposal,
        )
        time_end = time.perf_counter()
        time_duration = time_end - time_start

        ctx.camera_image_height = camera_image_height
        ctx.camera_image_width = camera_image_width
        ctx.fixed_proposal = fixed_proposal
        ctx.sample_renderer = sample_renderer
        ctx.save_for_backward(
            *surfel_buffers,
            rays_origins,
            rays_directions,
            pixels_albedos,
            pixels_rendering_radiances,
            d_pixels_rendering_radiances_d_P,
        )

        return (
            pixels_rendering_radiances,
            time_duration,
        )

    @staticmethod
    def backward(
        ctx,
        d_L_d_pixels_rendering_radiances,
        _useless_d_L_d_time_duration,
    ):
        # [get saved from ctx]

        camera_image_height = ctx.camera_image_height
        camera_image_width = ctx.camera_image_width
        sample_renderer = ctx.sample_renderer
        (
            *surfel_buffers,
            rays_origins,
            rays_directions,
            pixels_albedos,
            pixels_rendering_radiances,
            d_pixels_rendering_radiances_d_P,
        ) = ctx.saved_tensors

        # [create outputs]

        surfels_albedos, surfels_roughnesses, surfels_metallics = surfel_buffers[-3:]
        d_L_d_surfels_albedos = torch.zeros_like(surfels_albedos)
        d_L_d_surfels_roughnesses = None
        d_L_d_surfels_metallics = None
        if ctx.fixed_proposal:
            d_L_d_surfels_roughnesses = torch.zeros_like(surfels_roughnesses)
            d_L_d_surfels_metallics = torch.zeros_like(surfels_metallics)

        # ExLog(f"{(pixels_albedos==0.0).sum()=}")
        # ExLog(f"{(d_pixels_rendering_radiances_d_P.isnan()).sum()=}")

        # [call backward]

        d_L_d_pixels_rendering_radiances = d_L_d_pixels_rendering_radiances.contiguous()
        sample_renderer.singlebounce_backward(
            # [numbers]
            camera_image_height,
            camera_image_width,
            # [input - surfels]
            *(tensor.data_ptr() for tensor in surfel_buffers[:-2]),
            # [input - rays]
            rays_origins.contiguous().data_ptr(),
            rays_directions.contiguous().data_ptr(),
            # [backward - input - forward results]
            pixels_albedos.contiguous().data_ptr(),
            pixels_rendering_radiances.contiguous().data_ptr(),
            d_pixels_rendering_radiances_d_P.contiguous().data_ptr(),
            # [backward - input - pytorch gradients]
            d_L_d_pixels_rendering_radiances.contiguous().data_ptr(),  # (WxH, 3)
            # [backward - output]
            d_L_d_surfels_albedos.contiguous().data_ptr(),
            ctx.fixed_proposal,
            0 if d_L_d_surfels_roughnesses is None else d_L_d_surfels_roughnesses.data_ptr(),
            0 if d_L_d_surfels_metallics is None else d_L_d_surfels_metallics.data_ptr(),
        )

        # [return gradients]

        # ExLog(f"{d_L_d_surfels_positions.sum()=}")

        # if d_L_d_pixels_rendering_radiances.isnan().sum() != 0:
        #     ExLog(f"{d_L_d_pixels_rendering_radiances.isnan().sum()=}")
        #     exit()

        gradients = (
            None,  # camera: EAGCamera
            None,  # spp: int
            None,  # sample_renderer: eag_pt_tracer_optix.SampleRenderer
            # start
            None,  # surfels_positions: torch.Tensor
            None,  # surfels_scales: torch.Tensor
            None,  # surfels_quaternions: torch.Tensor
            None,  # surfels_opacities: torch.Tensor
            None,  # surfels_radiances: torch.Tensor
            None,  # surfels_emissives: torch.Tensor
            d_L_d_surfels_albedos,  # surfels_albedos: torch.Tensor
            d_L_d_surfels_roughnesses,  # surfels_roughnesses: torch.Tensor
            d_L_d_surfels_metallics,  # surfels_metallics: torch.Tensor
            None,  # fixed_proposal: bool
        )
        return gradients[: len(ctx.needs_input_grad)]


# [END: add backward]


class EAGNvsDataset:

    def LoadBlenderTransformsJson(
        tracer_config: TracerConfig,
        transforms_json_path: pathlib.Path,
        *, frame_names=None, geometry_only=False,
    ) -> list[EAGCamera]:
        ExLog(f"Loading {transforms_json_path}...")
        cameras: list[EAGCamera] = []

        with open(transforms_json_path) as f:
            contents = json.load(f)

        # []

        pbr_layout = geometry_only or (tracer_config.PBR_ENABLED and not getattr(tracer_config, "PBR_USE_LEGACY_DATASET", False))
        frames = contents["frames"]
        if frame_names is not None:
            selected = set(frame_names)
            frames = [f for f in frames if f["file_name"] in selected]
            if len(frames) != len(selected):
                raise ValueError("Incomplete or ambiguous camera selection.")
        for i_frame, frame in enumerate(tqdm.tqdm(frames)):

            # [skip train set]

            # 260310: "kitchen" is ambiguous: B- or E-
            # if "kitchen" in str(tracer_config.NVS_DATASET_PATH):
            #     if not frame["file_name"].startswith("23/23_DSC"):
            #         continue
            # elif ("furnishedroom" in str(tracer_config.NVS_DATASET_PATH)) or (
            #     "emptyroom" in str(tracer_config.NVS_DATASET_PATH)
            # ):
            #     if not frame["file_name"].startswith("26/26_DSC"):
            #         continue

            # [remove cabinet in EFT-room]

            # ExLog(f"{int(frame['file_name'][-4:])=}"); exit()
            if (
                "furnishedroom" in str(tracer_config.NVS_DATASET_PATH)
                and int(frame["file_name"][-4:]) < 108
            ):
                continue
            elif (
                "emptyroom" in str(tracer_config.NVS_DATASET_PATH)
                and int(frame["file_name"][-4:]) < 207
            ):
                continue

            # (3 or 4, h, w)
            # [FR]
            # image_radiance_rgb_linear_premultiplied: torch.Tensor = (
            #     UTILITIES_IO.ReadExrImage(
            #         transforms_json_path.parent / f"Image/{frame['file_name']}.exr"
            #     )
            # )
            # [EFT]
            image_dir = "Image" if pbr_layout else "Radiance-exr"
            image_radiance_rgb_linear_premultiplied: torch.Tensor = (
                UTILITIES_IO.ReadExrImage(
                    transforms_json_path.parent
                    / f"{image_dir}/{frame['file_name']}.exr"
                )
            )

            image_width = image_radiance_rgb_linear_premultiplied.shape[2]
            image_height = image_radiance_rgb_linear_premultiplied.shape[1]

            # [transform matrix]

            transform_matrix = torch.tensor(
                frame["transform_matrix"], dtype=torch.float32
            )
            # camera position
            camera_t = transform_matrix[:3, 3]
            # camera rotation (Blender/OpenGL R: X right, -Z forward)
            camera_R_Blender = transform_matrix[:3, :3]
            # Blender R to colmap R
            camera_R_COLMAP = camera_R_Blender.clone()
            camera_R_COLMAP[:, 1:3] *= -1

            Rt = torch.zeros((4, 4), dtype=torch.float32)
            Rt[:3, :3] = camera_R_COLMAP
            Rt[:3, 3] = camera_t
            Rt[3, 3] = 1.0
            view_matrix: torch.Tensor = torch.linalg.inv(Rt)

            # [different camera models: shared through all images]

            if "camera_angle_x" in contents:
                # ExLog(f"Use simple pinhole camera with camera_angle_x.")
                fov_x = contents["camera_angle_x"]
                focal_x = EAGCamera.FovToFocal(fov_x, image_width)
                focal_y = focal_x
                center_x = image_width / 2
                center_y = image_height / 2
            elif (
                "fx" in contents
                and "fy" in contents
                and not "cx" in contents
                and not "cy" in contents
            ):
                # ExLog(f"Use simple pinhole camera with fx and fy.")
                focal_x = contents["fx"]
                focal_y = contents["fy"]
                center_x = image_width / 2
                center_y = image_height / 2
            elif (
                "fx" in contents
                and "fy" in contents
                and "cx" in contents
                and "cy" in contents
            ):
                # ExLog(f"Use pinhole camera with fx,cx and fy,cy.")
                focal_x = contents["fx"]
                center_x = contents["cx"]
                focal_y = contents["fy"]
                center_y = contents["cy"]
            elif "fx" in frame and "fy" in frame and "cx" in frame and "cy" in frame:
                # assign different intrinsic to different camera
                # ExLog(f"Use pinhole camera with fx,cx and fy,cy for each camera.")
                focal_x = frame["fx"]
                center_x = frame["cx"]
                focal_y = frame["fy"]
                center_y = frame["cy"]
            else:
                ExLog(f"Unknow camera model.")
                raise NotImplementedError

            camera = EAGCamera(
                image_width=image_width,
                image_height=image_height,
                focal_x=focal_x,
                center_x=center_x,
                focal_y=focal_y,
                center_y=center_y,
                camera_R=camera_R_Blender,
                camera_t=camera_t,
                view_matrix=view_matrix,
                name=frame["file_name"],
            )

            # [rgb]

            camera.gt_image_radiance_rgb_linear_premultiplied = (
                image_radiance_rgb_linear_premultiplied.cpu()
            )

            # [load image_emissive]

            possible_labeled_emissive_path = (
                transforms_json_path.parent
                / ("Emit" if pbr_layout else "Emissive-exr")
                / f"{frame['file_name']}.exr"
            )
            if possible_labeled_emissive_path.exists():
                labeled_emissive = UTILITIES_IO.ReadExrDepthFromBlender(
                    possible_labeled_emissive_path
                ).to(dtype=torch.float32)
                if pbr_layout:
                    # Emit is RGB radiance, while the original EAG-PT emissive
                    # property is a scalar light-source mask.
                    labeled_emissive = (
                        labeled_emissive[:3].abs().amax(dim=0, keepdim=True) > 1.0e-6
                    ).to(dtype=torch.float32)
                camera.gt_image_emissive = labeled_emissive.cpu()
            else:
                camera.gt_image_emissive = None

            # ExLog(f"[DEBUG] {camera.gt_image_emissive.shape=}")

            # [load image_normal and image_depth]

            normal_dir = "Normal" if pbr_layout else "Normal-exr"
            image_normal = UTILITIES_IO.ReadExrNormalFromBlender(
                transforms_json_path.parent / f"{normal_dir}/{frame['file_name']}.exr"
            )
            camera.gt_image_normal = image_normal.cpu()

            if tracer_config.DATASET_IS_SYNTHETIC:

                depth_dir = "Depth" if pbr_layout else "Depth-exr"
                image_depth = UTILITIES_IO.ReadExrDepthFromBlender(
                    transforms_json_path.parent / f"{depth_dir}/{frame['file_name']}.exr"
                )
                camera.gt_image_depth = image_depth.cpu()

                if not pbr_layout:
                    # Legacy synthetic datasets expose DiffCol.
                    image_albedo = UTILITIES_IO.ReadExrDepthFromBlender(
                        transforms_json_path.parent / f"DiffCol/{frame['file_name']}.exr"
                    )[:3]
                    camera.gt_image_albedo = image_albedo.cpu()

            if pbr_layout and not geometry_only:
                pbr_root = transforms_json_path.parent
                required_pbr_paths = {
                    "Emit": pbr_root / f"Emit/{frame['file_name']}.exr",
                    "BaseColor": pbr_root / f"BaseColor/{frame['file_name']}.exr",
                    "Metallic": pbr_root / f"Metallic/{frame['file_name']}.exr",
                    "Roughness": pbr_root / f"Roughness/{frame['file_name']}.exr",
                }
                missing = [str(p) for p in required_pbr_paths.values() if not p.exists()]
                if missing:
                    raise FileNotFoundError(
                        "PBR_ENABLED requires AOV files: " + ", ".join(missing)
                    )
                camera.gt_image_emission_rgb = UTILITIES_IO.ReadExrImage(
                    required_pbr_paths["Emit"]
                ).cpu()
                camera.gt_image_basecolor = UTILITIES_IO.ReadExrImage(
                    required_pbr_paths["BaseColor"]
                ).cpu()
                camera.gt_image_metallic = UTILITIES_IO.ReadExrDepthFromBlender(
                    required_pbr_paths["Metallic"]
                )[:1].cpu()
                camera.gt_image_roughness = UTILITIES_IO.ReadExrDepthFromBlender(
                    required_pbr_paths["Roughness"]
                )[:1].cpu()

            # [load gt alpha]

            possible_alpha_path = (
                transforms_json_path.parent / "Alpha-exr" / f"{frame['file_name']}.exr"
            )
            if possible_alpha_path.exists():
                image_alpha = UTILITIES_IO.ReadExrDepthFromBlender(possible_alpha_path)
            else:
                image_alpha = torch.ones(
                    (
                        1,
                        image_height,
                        image_width,
                    )
                )

            camera.gt_image_alpha = image_alpha.cpu()

            # [downsample]

            camera.gt_image_radiance_rgb_linear_premultiplied = F.interpolate(
                camera.gt_image_radiance_rgb_linear_premultiplied.unsqueeze(0),
                scale_factor=1.0 / tracer_config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)

            width_downsample_scale: float = (
                camera.image_width
                / camera.gt_image_radiance_rgb_linear_premultiplied.shape[2]
            )
            height_downsample_scale: float = (
                camera.image_height
                / camera.gt_image_radiance_rgb_linear_premultiplied.shape[1]
            )
            camera.image_width = (
                camera.gt_image_radiance_rgb_linear_premultiplied.shape[2]
            )
            camera.image_height = (
                camera.gt_image_radiance_rgb_linear_premultiplied.shape[1]
            )
            # ExLog(f"{width_downsample_scale=} {height_downsample_scale=} {camera.image_width=} {camera.image_height=}"); exit()
            camera.focal_x = camera.focal_x / width_downsample_scale
            camera.center_x = (camera.center_x + 0.5) / width_downsample_scale - 0.5
            camera.focal_y = camera.focal_y / height_downsample_scale
            camera.center_y = (camera.center_y + 0.5) / height_downsample_scale - 0.5

            if camera.gt_image_emissive != None:
                camera.gt_image_emissive = F.interpolate(
                    camera.gt_image_emissive.unsqueeze(0),
                    scale_factor=1.0
                    / tracer_config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA,
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            for attr in ("gt_image_emission_rgb", "gt_image_basecolor", "gt_image_metallic", "gt_image_roughness"):
                value = getattr(camera, attr, None)
                if value is not None:
                    setattr(
                        camera,
                        attr,
                        F.interpolate(
                            value.unsqueeze(0),
                            scale_factor=1.0 / tracer_config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA,
                            mode="bilinear",
                            align_corners=False,
                            antialias=True,
                        ).squeeze(0),
                    )
            camera.gt_image_normal = F.interpolate(
                camera.gt_image_normal.unsqueeze(0),
                scale_factor=1.0 / tracer_config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)
            camera.gt_image_alpha = F.interpolate(
                camera.gt_image_alpha.unsqueeze(0),
                scale_factor=1.0 / tracer_config.DOWN_SAMPLE_SCALE_WHEN_LOADING_DATA,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)

            # [return]

            cameras.append(camera)

        return cameras

    def LoadBlenderTransformsJsonTrainAndTest(
        transforms_train_json_path: pathlib.Path,
        transforms_test_json_path: pathlib.Path,
    ) -> EAGNvsDataset:
        return EAGNvsDataset(
            train_set_cameras=EAGNvsDataset.LoadBlenderTransformsJson(
                transforms_train_json_path
            ),
            test_set_cameras=EAGNvsDataset.LoadBlenderTransformsJson(
                transforms_test_json_path
            ),
        )

    def LoadBlenderTransformsSingle(
        tracer_config: TracerConfig,
        transforms_json_path: pathlib.Path,
    ) -> EAGNvsDataset:
        if getattr(tracer_config, "NVS_CAMERA_SPLIT", ""):
            train, evaluation = load_camera_split(
                tracer_config.NVS_CAMERA_SPLIT, transforms_json_path, tracer_config.NVS_EVAL_SPLIT
            )
            cameras = EAGNvsDataset.LoadBlenderTransformsJson(
                tracer_config, transforms_json_path, frame_names=train + evaluation
            )
            by_name = {camera.name: camera for camera in cameras}
            absent = set(train + evaluation) - set(by_name)
            if absent:
                raise ValueError(f"Camera loader excluded named frames: {sorted(absent)[:5]}")
            return EAGNvsDataset(
                train_set_cameras=[by_name[name] for name in train],
                test_set_cameras=[by_name[name] for name in evaluation],
            )
        all_cameras: list[EAGCamera] = EAGNvsDataset.LoadBlenderTransformsJson(
            tracer_config, transforms_json_path
        )

        # ExLog(f"{all_cameras=}")

        if "/" in all_cameras[0].name:  # EFT dataset
            train_cam_infos = [
                cam
                for cam in all_cameras
                if (
                    not cam.name.startswith("10/10_DSC")
                    and not cam.name.startswith("11/11_DSC")
                    and not cam.name.startswith("12/12_DSC")
                )
            ]
            test_cam_infos = [
                cam
                for cam in all_cameras
                if (
                    cam.name.startswith("26/26_DSC")
                    if not "kitchen" in str(tracer_config.NVS_DATASET_PATH)
                    else cam.name.startswith("23/23_DSC")
                )
            ]
            print(f"[DEBUG] {len(train_cam_infos)=} {len(test_cam_infos)=}")
            return EAGNvsDataset(
                train_set_cameras=train_cam_infos,
                test_set_cameras=test_cam_infos,
            )
        if "SelfCaptured" in str(tracer_config.NVS_DATASET_PATH):
            return EAGNvsDataset(
                train_set_cameras=all_cameras,
                test_set_cameras=all_cameras,
            )
        else:  # Blender and FR dataset
            return EAGNvsDataset(
                train_set_cameras=[
                    camera for i, camera in enumerate(all_cameras) if i % 8 != 0
                ],
                test_set_cameras=[
                    camera for i, camera in enumerate(all_cameras) if i % 8 == 0
                ],
            )
            print(f"[DEBUG] {len(train_cam_infos)=} {len(test_cam_infos)=}")

    def __init__(
        self,
        train_set_cameras: list[EAGCamera],
        test_set_cameras: list[EAGCamera],
    ) -> None:
        self.train_set_cameras: list[EAGCamera] = train_set_cameras
        self.test_set_cameras: list[EAGCamera] = test_set_cameras


class EAGCamera:

    def FocalToFov(focal: float, pixels: int) -> float:
        return 2 * math.atan(pixels / (2 * focal))

    def FovToFocal(fov: float, pixels: int) -> float:
        return pixels / (2 * math.tan(fov / 2))

    def __init__(
        self,
        image_width: int,
        image_height: int,
        focal_x: float,
        center_x: float,
        focal_y: float,
        center_y: float,
        camera_R: torch.tensor,
        camera_t: torch.tensor,
        view_matrix: torch.tensor,
        name: str = "None",
    ) -> None:
        self.name = name

        self.image_width: int = image_width
        self.image_height: int = image_height
        self.focal_x: int = focal_x
        self.center_x: int = center_x
        self.focal_y: int = focal_y
        self.center_y: int = center_y

        self.camera_R: torch.tensor = camera_R
        self.camera_t: torch.tensor = camera_t

        self.view_matrix: torch.tensor = view_matrix

        self.fov_x = EAGCamera.FocalToFov(focal=self.focal_x, pixels=self.image_width)
        self.fov_y = EAGCamera.FocalToFov(focal=self.focal_y, pixels=self.image_height)

        # save gt data inside the camera

        self.gt_image_radiance_rgb_linear_premultiplied: torch.Tensor | None = None
        self.path_tracing_radiance_rgb_linear: torch.Tensor | None = None
        self.gt_image_alpha: torch.Tensor | None = None

        self.gt_image_emissive: torch.Tensor | None = None

        self.gt_image_emission_rgb: torch.Tensor | None = None
        self.gt_image_basecolor: torch.Tensor | None = None
        self.gt_image_metallic: torch.Tensor | None = None
        self.gt_image_roughness: torch.Tensor | None = None

        self.gt_image_albedo: torch.Tensor | None = None

        self.gt_image_depth: torch.Tensor | None = None
        self.gt_image_normal: torch.Tensor | None = None

    def generateRays(
        self,
    ) -> EAGRays:
        count_rays = self.image_height * self.image_width

        # [ray_indices]

        # (hxw,)
        ray_indices = torch.arange(count_rays, dtype=torch.int32)

        # [rays_origins]

        # (hxw, 3)
        rays_origins = torch.tile(input=self.camera_t, dims=(count_rays, 1))

        # [rays_directions]

        # (hxw, 3)
        rays_directions = torch.ones((count_rays, 3), dtype=torch.float32)
        pixel_columns = (ray_indices % self.image_width)[:, None]
        rays_directions[:, [0]] = (pixel_columns + 0.5 - self.center_x) / self.focal_x
        pixel_rows = (ray_indices // self.image_width)[:, None]
        rays_directions[:, [1]] = (pixel_rows + 0.5 - self.center_y) / self.focal_y

        rays_directions = rays_directions @ self.view_matrix[:3, :3]
        rays_directions = torch.nn.functional.normalize(rays_directions, dim=-1)

        return EAGRays(
            count=count_rays,
            ray_indices=ray_indices,
            origins=rays_origins,
            directions=rays_directions,
            facetos=(torch.tensor([[0.0, 0.0, 1.0]]) @ self.view_matrix[:3, :3]).repeat(
                count_rays, 1
            ),
        )


class EAGRays:

    def __init__(
        self,
        count: int,
        # (N,) int32
        ray_indices: torch.Tensor,
        # (N, 3) float32
        origins: torch.Tensor,
        # (N, 3) float32
        directions: torch.Tensor,
        # (N, 3) float32
        facetos: torch.Tensor,
    ) -> None:
        self.count: int = count
        self.ray_indices: torch.Tensor = ray_indices
        self.origins: torch.Tensor = origins
        self.directions: torch.Tensor = directions
        self.facetos: torch.Tensor = facetos

    def filter(
        self,
        # (self.count,)
        mask: torch.Tensor,
    ) -> EAGRays:
        # TODO index mask or bool mask?
        assert mask.shape[0] == self.count
        return EAGRays(
            count=mask.sum().item(),
            ray_indices=self.ray_indices[mask],
            origins=self.origins[mask],
            directions=self.directions[mask],
        )


class EAGTracingResult:

    # pixel_color to color_pixel
    def pc2cp(
        buffer: torch.Tensor,
        image_height: int,
        image_width: int,
    ) -> torch.Tensor:
        assert buffer.shape[0] == image_height * image_width
        data_length = buffer.shape[1]
        return einops.rearrange(buffer, "p c -> c p").reshape(
            (data_length, image_height, image_width)
        )

    # this function should be differentiable
    def DeriveDepthFromDistanceGivenCamera(
        buffer_distances: torch.Tensor,
        camera: EAGCamera,
    ) -> torch.Tensor:

        camera_rays: EAGRays = camera.generateRays()

        image_depth = EAGTracingResult.pc2cp(
            buffer_distances
            * (camera_rays.directions * camera_rays.facetos).sum(dim=1, keepdim=True),
            camera.image_height,
            camera.image_width,
        )
        return image_depth

    # this function should be differentiable
    def DeriveNormalFromDistanceGivenCamera(
        buffer_distances: torch.Tensor,
        camera: EAGCamera,
    ) -> torch.Tensor:

        camera_rays: EAGRays = camera.generateRays()

        buffer_3d_points = (
            camera_rays.origins + camera_rays.directions * buffer_distances
        )
        image_points = EAGTracingResult.pc2cp(
            buffer_3d_points, camera.image_height, camera.image_width
        )

        dx = image_points[:, 2:, 1:-1] - image_points[:, :-2, 1:-1]
        dy = image_points[:, 1:-1, 2:] - image_points[:, 1:-1, :-2]
        normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=0), dim=0)

        depth_normal = torch.zeros((3, camera.image_height, camera.image_width))
        depth_normal[:, 1:-1, 1:-1] = normal_map

        return depth_normal

    def __init__(
        self,
        buffer_hitcounts: torch.Tensor | None = None,
        buffer_alphas: torch.Tensor | None = None,
        #
        buffer_distances: torch.Tensor | None = None,
        buffer_normals: torch.Tensor | None = None,
        #
        buffer_radiances: torch.Tensor | None = None,
        buffer_emissives: torch.Tensor | None = None,
        buffer_albedos: torch.Tensor | None = None,
    ) -> None:

        self.buffer_hitcounts: torch.Tensor | None = buffer_hitcounts
        self.buffer_alphas: torch.Tensor | None = buffer_alphas

        # avoid distance==0.0 and alpha==0.0
        if False:
            # this also works
            distance = buffer_distances / buffer_alphas
            self.buffer_distances: torch.Tensor | None = torch.nan_to_num(
                distance, 0.0, 0.0, 0.0
            )
        if True:
            self.buffer_distances: torch.Tensor | None = torch.zeros_like(
                buffer_distances
            )
            mask = buffer_hitcounts != 0
            self.buffer_distances[mask] = buffer_distances[mask] / buffer_alphas[mask]

        self.buffer_normals: torch.Tensor | None = torch.nn.functional.normalize(
            buffer_normals, dim=1
        )

        self.buffer_radiances: torch.Tensor | None = buffer_radiances
        self.buffer_emissives: torch.Tensor | None = buffer_emissives
        self.buffer_albedos: torch.Tensor | None = buffer_albedos

    def convertBuffersToImages(
        self, image_height: int, image_width: int
    ) -> torch.Tensor:

        if self.buffer_hitcounts != None:
            self.image_hitcount = EAGTracingResult.pc2cp(
                buffer=self.buffer_hitcounts,
                image_height=image_height,
                image_width=image_width,
            )
        if self.buffer_alphas != None:
            self.image_alpha = EAGTracingResult.pc2cp(
                buffer=self.buffer_alphas,
                image_height=image_height,
                image_width=image_width,
            )
        #
        if self.buffer_distances != None:
            self.image_distance = EAGTracingResult.pc2cp(
                buffer=self.buffer_distances,
                image_height=image_height,
                image_width=image_width,
            )
        if self.buffer_normals != None:
            self.image_normal = EAGTracingResult.pc2cp(
                buffer=self.buffer_normals,
                image_height=image_height,
                image_width=image_width,
            )
        #
        if self.buffer_radiances != None:
            self.image_radiance = EAGTracingResult.pc2cp(
                buffer=self.buffer_radiances,
                image_height=image_height,
                image_width=image_width,
            )
        if self.buffer_emissives != None:
            self.image_emissive = EAGTracingResult.pc2cp(
                buffer=self.buffer_emissives,
                image_height=image_height,
                image_width=image_width,
            )
        if self.buffer_albedos != None:
            self.image_albedo = EAGTracingResult.pc2cp(
                buffer=self.buffer_albedos,
                image_height=image_height,
                image_width=image_width,
            )


class EmissionAwareGaussians:

    def Normalize(x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).sum(dim=1).sqrt()[:, None]
        return x / norm

    def LoadPly(path: pathlib.Path) -> EmissionAwareGaussians:
        points: plyfile.PlyElement = plyfile.PlyData.read(path)["vertex"]
        ExLog(f"Read {points.count} points from {path}.")

        gsply_positions: np.ndarray = np.column_stack(
            (
                points["x"],
                points["y"],
                points["z"],
            )
        )
        gsply_scales: np.ndarray = np.column_stack(
            (
                points["scales_0"],
                points["scales_1"],
            )
        )
        gsply_quaternions: np.ndarray = np.column_stack(
            (
                points["quaternions_0"],
                points["quaternions_1"],
                points["quaternions_2"],
                points["quaternions_3"],
            )
        )
        gsply_opacities: np.ndarray = np.column_stack((points["opacities"],)).astype(
            np.float32
        )
        gsply_sh0s: np.ndarray = np.column_stack(
            (
                points["radiances_0"],
                points["radiances_1"],
                points["radiances_2"],
            )
        )

        gsply_emissives: np.ndarray = np.column_stack((points["emissives"],))

        gsply_albedos: np.ndarray = np.column_stack(
            (
                points["albedos_0"],
                points["albedos_1"],
                points["albedos_2"],
            )
        )

        if "roughnesses" in points.data.dtype.names:
            gsply_roughnesses = np.column_stack((points["roughnesses"],))
        else:
            gsply_roughnesses = np.full((points.count, 1), 0.5, dtype=np.float32)
        if "metallics" in points.data.dtype.names:
            gsply_metallics = np.column_stack((points["metallics"],))
        else:
            gsply_metallics = np.zeros((points.count, 1), dtype=np.float32)

        return EmissionAwareGaussians(
            count=points.count,
            positions=torch.tensor(gsply_positions, dtype=torch.float32),
            scales=torch.tensor(gsply_scales, dtype=torch.float32),
            quaternions=torch.tensor(gsply_quaternions, dtype=torch.float32),
            opacities=torch.tensor(gsply_opacities, dtype=torch.float32),
            radiances=torch.tensor(gsply_sh0s, dtype=torch.float32),
            emissives=torch.tensor(gsply_emissives, dtype=torch.float32),
            albedos=torch.tensor(gsply_albedos, dtype=torch.float32),
            roughnesses=torch.tensor(gsply_roughnesses, dtype=torch.float32),
            metallics=torch.tensor(gsply_metallics, dtype=torch.float32),
        )

    def GetGaussiansTangentAndNormalVectors(
        count: int,
        # (N_gaussians, 4)
        quaternions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quaternions_norms = torch.sqrt(
            quaternions[:, 0] * quaternions[:, 0]
            + quaternions[:, 1] * quaternions[:, 1]
            + quaternions[:, 2] * quaternions[:, 2]
            + quaternions[:, 3] * quaternions[:, 3]
        )[:, None]
        normalized_quaternions = quaternions / quaternions_norms

        r = normalized_quaternions[:, 0]
        x = normalized_quaternions[:, 1]
        y = normalized_quaternions[:, 2]
        z = normalized_quaternions[:, 3]

        R = torch.zeros((count, 3, 3), dtype=torch.float32)

        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 1, 0] = 2 * (x * y + r * z)
        R[:, 2, 0] = 2 * (x * z - r * y)

        R[:, 0, 1] = 2 * (x * y - r * z)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 2, 1] = 2 * (y * z + r * x)

        R[:, 0, 2] = 2 * (x * z + r * y)
        R[:, 1, 2] = 2 * (y * z - r * x)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)

        return R[:, :, 0], R[:, :, 1], R[:, :, 2]  # (N_gaussians, 3)

    def GetGaussiansRotationMatrices(
        count: int,
        # (N_gaussians, 4)
        quaternions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        quaternions_norms = torch.sqrt(
            quaternions[:, 0] * quaternions[:, 0]
            + quaternions[:, 1] * quaternions[:, 1]
            + quaternions[:, 2] * quaternions[:, 2]
            + quaternions[:, 3] * quaternions[:, 3]
        )[:, None]
        normalized_quaternions = quaternions / quaternions_norms

        r = normalized_quaternions[:, 0]
        x = normalized_quaternions[:, 1]
        y = normalized_quaternions[:, 2]
        z = normalized_quaternions[:, 3]

        R = torch.zeros((count, 3, 3), dtype=torch.float32)
        R[:, 0, 0] = 1 - 2 * (y * y + z * z)
        R[:, 0, 1] = 2 * (x * y - r * z)
        R[:, 0, 2] = 2 * (x * z + r * y)
        R[:, 1, 0] = 2 * (x * y + r * z)
        R[:, 1, 1] = 1 - 2 * (x * x + z * z)
        R[:, 1, 2] = 2 * (y * z - r * x)
        R[:, 2, 0] = 2 * (x * z - r * y)
        R[:, 2, 1] = 2 * (y * z + r * x)
        R[:, 2, 2] = 1 - 2 * (x * x + y * y)

        return R

    def InitializeGaussiansFromPointCloudFile(
        ply_path: pathlib.Path,
    ) -> EmissionAwareGaussians:
        points: plyfile.PlyElement = plyfile.PlyData.read(ply_path)["vertex"]
        ExLog(f"Read {points.count} points from {ply_path}.")

        pc_positions: np.ndarray = np.column_stack(
            (
                points["x"],
                points["y"],
                points["z"],
            )
        )

        pc_rgbs: np.ndarray = (
            np.column_stack((points["red"], points["green"], points["blue"])).astype(
                np.float32
            )
            / 255.0
        )

        random_quaternions = torch.rand((points.count, 4), dtype=torch.float32)
        random_quaternions = random_quaternions / (
            (random_quaternions.square()).sum(dim=1, keepdim=True).sqrt()
        )

        return EmissionAwareGaussians(
            count=points.count,
            positions=torch.tensor(pc_positions),
            scales=torch.ones((points.count, 2), dtype=torch.float32) * 0.01,
            quaternions=random_quaternions,
            opacities=torch.ones((points.count, 1), dtype=torch.float32) * 0.1,
            radiances=torch.tensor(pc_rgbs),
            emissives=torch.ones((points.count, 1), dtype=torch.float32) * 0.1,
            albedos=torch.ones((points.count, 3), dtype=torch.float32) * 0.25,
            roughnesses=torch.ones((points.count, 1), dtype=torch.float32) * 0.5,
            metallics=torch.zeros((points.count, 1), dtype=torch.float32),
        )

    def __init__(
        self,
        count: int,
        positions: torch.Tensor,
        scales: torch.Tensor,
        quaternions: torch.Tensor,
        opacities: torch.Tensor,
        radiances: torch.Tensor,
        emissives: torch.Tensor,
        albedos: torch.Tensor,
        roughnesses: torch.Tensor | None = None,
        metallics: torch.Tensor | None = None,
    ) -> None:
        # count of 2D Gaussians, row count of properties
        self.count: int = count

        # (n, 3)
        self.positions: torch.Tensor = positions
        # (n, 2)
        self.scales: torch.Tensor = scales
        # (n, 4)
        self.quaternions: torch.Tensor = quaternions

        # (n, 1)
        self.opacities: torch.Tensor = opacities
        # (n, 3)
        # linear rgb
        self.radiances: torch.Tensor = radiances

        # (n, 1)
        # non-emissive (0.0) or emissive (1.0)
        self.emissives: torch.Tensor = emissives

        # (n, 3)
        self.albedos: torch.Tensor = albedos

        self.roughnesses: torch.Tensor = (
            roughnesses
            if roughnesses is not None
            else torch.ones((count, 1), dtype=albedos.dtype, device=albedos.device) * 0.5
        )
        self.metallics: torch.Tensor = (
            metallics
            if metallics is not None
            else torch.zeros((count, 1), dtype=albedos.dtype, device=albedos.device)
        )

    def filter(self, mask_bool: torch.Tensor) -> EmissionAwareGaussians:
        return EmissionAwareGaussians(
            count=mask_bool.sum().item(),
            positions=self.positions[mask_bool].clone(),
            scales=self.scales[mask_bool].clone(),
            quaternions=self.quaternions[mask_bool].clone(),
            opacities=self.opacities[mask_bool].clone(),
            radiances=self.radiances[mask_bool].clone(),
            emissives=self.emissives[mask_bool].clone(),
            albedos=self.albedos[mask_bool].clone(),
            roughnesses=self.roughnesses[mask_bool].clone(),
            metallics=self.metallics[mask_bool].clone(),
        )

    def merge(self, extra_gaussians: EmissionAwareGaussians) -> EmissionAwareGaussians:
        return EmissionAwareGaussians(
            count=self.count + extra_gaussians.count,
            positions=torch.cat([self.positions, extra_gaussians.positions]),
            scales=torch.cat([self.scales, extra_gaussians.scales]),
            quaternions=torch.cat([self.quaternions, extra_gaussians.quaternions]),
            opacities=torch.cat([self.opacities, extra_gaussians.opacities]),
            radiances=torch.cat([self.radiances, extra_gaussians.radiances]),
            emissives=torch.cat([self.emissives, extra_gaussians.emissives]),
            albedos=torch.cat([self.albedos, extra_gaussians.albedos]),
            roughnesses=torch.cat([self.roughnesses, extra_gaussians.roughnesses]),
            metallics=torch.cat([self.metallics, extra_gaussians.metallics]),
        )

    @torch.no_grad()
    def get_triangles_vertices_and_indices_for_optix_build_acceleration_structure(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        SIGMA_VALUE = 3.0

        # (4N, 3)
        gaussians_vertices = torch.tensor(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
        ).repeat(self.count, 1)
        gaussians_vertices[:, 0:2] = (
            gaussians_vertices[:, 0:2]
            * self.scales.repeat_interleave(4, dim=0)
            * SIGMA_VALUE
        )

        # (4N, 3, 3)
        gaussians_Rs: torch.Tensor = (
            EmissionAwareGaussians.GetGaussiansRotationMatrices(
                count=self.count, quaternions=self.quaternions
            ).repeat_interleave(4, dim=0)
        )

        # (4N, 1, 3)
        surfels_rotated_vertices = gaussians_vertices[
            :, None, :
        ] @ gaussians_Rs.transpose(1, 2)
        # (4N, 3)
        surfels_rotated_vertices = surfels_rotated_vertices[:, 0, :]
        # (4N, 3)
        surfels_rotated_and_moved_vertices = (
            surfels_rotated_vertices + self.positions.repeat_interleave(4, dim=0)
        )

        # (2, 3)
        surfels_indices_offset = torch.tensor([[0, 1, 2], [3, 2, 1]])
        # (2N, 3)
        surfels_indices_offsets = surfels_indices_offset.repeat(self.count, 1)
        # (N, 1)
        surfels_indices_base = torch.arange(self.count)[:, None] * 4
        # (2N, 1)
        surfels_indices_bases = surfels_indices_base.repeat_interleave(2, dim=0)
        # (2N, 3)
        surfels_indices = surfels_indices_bases + surfels_indices_offsets

        return surfels_rotated_and_moved_vertices.to(
            dtype=torch.float32
        ), surfels_indices.to(dtype=torch.int32)

    # Save activated properties.
    def savePly(self, path: pathlib.Path) -> None:
        ply_points = np.concatenate(
            [
                self.positions.cpu().numpy(),
                self.scales.cpu().numpy(),
                self.quaternions.cpu().numpy(),
                self.opacities.cpu().numpy(),
                self.radiances.cpu().numpy(),
                self.emissives.cpu().numpy(),
                self.albedos.cpu().numpy(),
                self.roughnesses.cpu().numpy(),
                self.metallics.cpu().numpy(),
            ],
            axis=1,
        )
        ply_properties = (
            [
                ("x", "f4"),
                ("y", "f4"),
                ("z", "f4"),
            ]
            + [
                ("scales_0", "f4"),
                ("scales_1", "f4"),
            ]
            + [
                ("quaternions_0", "f4"),
                ("quaternions_1", "f4"),
                ("quaternions_2", "f4"),
                ("quaternions_3", "f4"),
            ]
            + [("opacities", "f4")]
            + [
                ("radiances_0", "f4"),
                ("radiances_1", "f4"),
                ("radiances_2", "f4"),
            ]
            + [("emissives", "f4")]
            + [
                ("albedos_0", "f4"),
                ("albedos_1", "f4"),
                ("albedos_2", "f4"),
            ]
            + [("roughnesses", "f4"), ("metallics", "f4")]
        )
        UTILITIES_IO.SavePlyUsingPlyfilePackage(
            path=path,
            points=ply_points,
            properties=ply_properties,
        )
        ExLog(f"Saved {self.count} points to {path}.")

    @torch.no_grad()
    def buildEmitterSamplingDistribution(
        self,
        emissive_threshold: float = 0.1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the power-weighted emitter distribution used by P4 NEE."""
        gaussian_z = 1.0 - math.exp(-0.5 * 3.0 * 3.0)
        effective_area = (
            2.0
            * math.pi
            * self.scales[:, 0].abs()
            * self.scales[:, 1].abs()
            * gaussian_z
        )
        radiance_luminance = (
            0.2126 * self.radiances[:, 0]
            + 0.7152 * self.radiances[:, 1]
            + 0.0722 * self.radiances[:, 2]
        ).clamp_min(0.0)
        powers = (
            radiance_luminance
            * self.emissives[:, 0].clamp(0.0, 1.0)
            * self.opacities[:, 0].clamp(0.0, 1.0)
            * effective_area
        )
        valid = (
            torch.isfinite(powers)
            & (powers > 0.0)
            & (self.emissives[:, 0] > emissive_threshold)
        )
        emitter_ids = torch.nonzero(valid, as_tuple=False)[:, 0].to(torch.int32)
        reverse_pdf = torch.zeros(
            (self.count,), dtype=torch.float32, device=self.positions.device
        )
        if emitter_ids.numel() == 0:
            empty = torch.empty(
                (0,), dtype=torch.float32, device=self.positions.device
            )
            return emitter_ids, empty, empty, reverse_pdf

        emitter_powers = powers[valid].to(torch.float32)
        emitter_pdf = emitter_powers / emitter_powers.sum()
        emitter_cdf = torch.cumsum(emitter_pdf, dim=0)
        emitter_cdf[-1] = 1.0
        reverse_pdf[emitter_ids.to(torch.long)] = emitter_pdf
        return emitter_ids, emitter_pdf, emitter_cdf, reverse_pdf

    def saveColoredPointCloud(self, path: pathlib.Path) -> None:
        ply_points = np.concatenate(
            [
                self.positions.cpu().numpy(),
                (UTILITIES_COLOUR.LinearToSrgb(self.radiances).clip(0.0, 1.0) * 255.0)
                .cpu()
                .numpy()
                .astype(np.uint8),
            ],
            axis=1,
        )
        ply_properties = [
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
        ] + [
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
        UTILITIES_IO.SavePlyUsingPlyfilePackage(
            path=path,
            points=ply_points,
            properties=ply_properties,
        )

    def saveColoredPointCloudEmissivesWithThreshold(
        self,
        path: pathlib.Path,
        threshold: float = 0.5,
    ) -> None:
        # colors = torch.zeros_like(self.positions)
        colors = UTILITIES_COLOUR.LinearToSrgb(self.radiances).clip(0.0, 1.0)
        colors[(self.emissives > threshold)[:, 0], 1] = 1.0  # green
        colors[(self.emissives > threshold)[:, 0], 0] = 0.0  # green
        colors[(self.emissives > threshold)[:, 0], 2] = 0.0  # green

        ply_points = np.concatenate(
            [
                self.positions.cpu().numpy(),
                (colors * 255.0).cpu().numpy().astype(np.uint8),
            ],
            axis=1,
        )
        ply_properties = [
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
        ] + [
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
        UTILITIES_IO.SavePlyUsingPlyfilePackage(
            path=path,
            points=ply_points,
            properties=ply_properties,
        )

    @torch.no_grad()
    def saveColoredBoundingRectangles(
        self, path: pathlib.Path, scale_multiple: float = 1.0
    ) -> None:

        triangles_vertices, triangles_ids = (
            self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        )

        triangles_vertex_colors = torch.repeat_interleave(
            UTILITIES_COLOUR.LinearToSrgb(self.radiances).clip(0.0, 1.0)
            * self.opacities,
            # UTILITIES_COLOUR.LinearToSrgb(self.radiances).clip(0.0, 1.0),
            4,
            dim=0,
        )

        ply_points = np.concatenate(
            [
                triangles_vertices.cpu().numpy(),
                (triangles_vertex_colors * 255.0).cpu().numpy().astype(np.uint8),
            ],
            axis=1,
        )
        ply_properties = [
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
        ] + [
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]

        vertices = plyfile.PlyElement.describe(
            np.array(list(map(tuple, ply_points)), dtype=ply_properties),
            "vertex",
        )
        faces = plyfile.PlyElement.describe(
            np.array(
                [(face,) for face in triangles_ids.cpu().numpy()],
                dtype=[("vertex_indices", "i4", (3,))],
            ),
            "face",
        )
        plyfile.PlyData([vertices, faces]).write(path)

    def saveTsdfMeshFromDepthAndRgb(
        self,
        tracer_config: TracerConfig,
        train_set_cameras: list[EAGCamera],
        folder: pathlib.Path,
    ) -> None:
        class Frame:
            def __init__(
                self,
                width,
                height,
                fx,
                fy,
                cx,
                cy,
                world_view_transform,
                rgb,
                depth,
            ) -> None:

                self.width = width
                self.height = height
                self.fx = fx
                self.fy = fy
                self.cx = cx
                self.cy = cy

                self.world_view_transform: np.ndarray = world_view_transform

                intrinsic = o3d.camera.PinholeCameraIntrinsic(
                    width=width,
                    height=height,
                    cx=cx,
                    cy=cy,
                    fx=fx,
                    fy=fy,
                )
                extrinsic = np.asarray((world_view_transform.T).cpu().numpy())
                camera = o3d.camera.PinholeCameraParameters()
                camera.extrinsic = extrinsic
                camera.intrinsic = intrinsic
                self.o3d_camera = camera

                self.rgb: torch.Tensor = rgb
                self.depth: torch.Tensor = depth

        def post_process_mesh(mesh, cluster_to_keep=1000):
            """
            Post-process a mesh to filter out floaters and disconnected parts
            """

            print(
                "post processing the mesh to have {} clusterscluster_to_kep".format(
                    cluster_to_keep
                )
            )
            mesh_0 = copy.deepcopy(mesh)
            with o3d.utility.VerbosityContextManager(
                o3d.utility.VerbosityLevel.Debug
            ) as cm:
                triangle_clusters, cluster_n_triangles, cluster_area = (
                    mesh_0.cluster_connected_triangles()
                )

            triangle_clusters = np.asarray(triangle_clusters)
            cluster_n_triangles = np.asarray(cluster_n_triangles)
            cluster_area = np.asarray(cluster_area)
            if cluster_to_keep < len(cluster_n_triangles):
                n_cluster = np.sort(cluster_n_triangles.copy())[-cluster_to_keep]
            else:
                n_cluster = 50
            n_cluster = max(n_cluster, 50)  # filter meshes smaller than 50
            triangles_to_remove = cluster_n_triangles[triangle_clusters] < n_cluster
            mesh_0.remove_triangles_by_mask(triangles_to_remove)
            mesh_0.remove_unreferenced_vertices()
            mesh_0.remove_degenerate_triangles()
            print("num vertices raw {}".format(len(mesh.vertices)))
            print("num vertices post {}".format(len(mesh_0.vertices)))
            return mesh_0

        # [START: optix backend - build scene acceleration structure]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        triangles_vertices, triangles_indices = (
            self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        )
        sample_renderer.buildAccel(
            triangles_vertices.shape[0],
            triangles_vertices.contiguous().data_ptr(),
            triangles_indices.shape[0],
            triangles_indices.contiguous().data_ptr(),
        )

        # [END: optix backend - build scene acceleration structure]

        depth_trunc = tracer_config.TSDF_MESH_EXPORT_DEPTH_TRUNC
        voxel_size = depth_trunc / tracer_config.TSDF_MESH_EXPORT_MESH_RESOLUTION
        sdf_trunc = 5.0 * voxel_size

        print("Running tsdf volume integration ...")
        print(f"voxel_size: {voxel_size}")
        print(f"sdf_trunc: {sdf_trunc}")
        print(f"depth_truc: {depth_trunc}")

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        with torch.no_grad():
            for i_camera, camera in enumerate(train_set_cameras):

                render_results, _ = Differentiable_EAG_OptiX_nobounce(
                    camera,
                    sample_renderer,
                    self,
                )

                rgb = UTILITIES_COLOUR.LinearToSrgb(render_results.image_radiance).clip(
                    0.0, 1.0
                )
                depth = EAGTracingResult.DeriveDepthFromDistanceGivenCamera(
                    buffer_distances=render_results.buffer_distances,
                    camera=camera,
                )

                current_frame = Frame(
                    width=camera.image_width,
                    height=camera.image_height,
                    fx=camera.focal_x,
                    fy=camera.focal_y,
                    cx=camera.center_x,
                    cy=camera.center_y,
                    world_view_transform=camera.view_matrix.T,
                    rgb=rgb,
                    depth=depth,
                )

                rgb = current_frame.rgb
                depth = current_frame.depth

                # make open3d rgbd
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(
                        np.asarray(
                            np.clip(rgb.permute(1, 2, 0).cpu().numpy(), 0.0, 1.0) * 255,
                            order="C",
                            dtype=np.uint8,
                        )
                    ),
                    o3d.geometry.Image(
                        np.asarray(depth.permute(1, 2, 0).cpu().numpy(), order="C")
                    ),
                    depth_trunc=depth_trunc,
                    convert_rgb_to_intensity=False,
                    depth_scale=1.0,
                )

                volume.integrate(
                    rgbd,
                    intrinsic=current_frame.o3d_camera.intrinsic,
                    extrinsic=current_frame.o3d_camera.extrinsic,
                )

        mesh = volume.extract_triangle_mesh()

        mesh_path = folder / "tsdf-mesh.ply"
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        print(f"[LOG] mesh saved at {mesh_path}")

        mesh_post = post_process_mesh(
            mesh,
            cluster_to_keep=tracer_config.TSDF_MESH_EXPORT_NUM_CLUSTERS,
        )

        mesh_post_path = folder / "tsdf-mesh-post.ply"
        o3d.io.write_triangle_mesh(mesh_post_path, mesh_post)
        print(f"[LOG] mesh post processed saved at {mesh_post_path}")

        mesh_post_path = folder / "scene.obj"
        o3d.io.write_triangle_mesh(mesh_post_path, mesh_post)
        print(f"[LOG] mesh post processed saved at {mesh_post_path}")

    @torch.no_grad()
    def saveNoBounceResultsOnCameras(
        self,
        tracer_config: TracerConfig,
        cameras: list[EAGCamera],
        folder_path: pathlib.Path,
        bounding_rectanges_scale_multiple: float = 3.0,
        is_to_save_groundtruths: bool = False,
    ) -> None:

        # [prepare records]

        record_durations = []
        record_psnrs_radiance_linear = []
        record_psnrs_radiance_pq = []
        record_psnrs_radiance_srgbclip = []
        record_lpipss_radiance_srgbclip = []
        record_flips_radiance_linear = []
        record_psnrs_emissive_linear = []
        if tracer_config.DATASET_IS_SYNTHETIC:
            record_psnrs_albedo_linear = []
            record_psnrs_albedo_srgbclip = []
        record_psnrs_alpha_linear = []

        # [optix backend - build scene acceleration structure]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        configure_window_clip(sample_renderer, tracer_config)
        triangles_vertices, triangles_indices = (
            self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        )
        sample_renderer.buildAccel(
            triangles_vertices.shape[0],
            triangles_vertices.contiguous().data_ptr(),
            triangles_indices.shape[0],
            triangles_indices.contiguous().data_ptr(),
        )

        for i_camera, camera in enumerate(cameras):

            # [load gt from cpu memory to gpu memory]

            gt_image_radiance = camera.gt_image_radiance_rgb_linear_premultiplied.cuda()
            gt_image_radiance_pq = UTILITIES_COLOUR.LinearToPq(gt_image_radiance)
            gt_image_radiance_rgb_srgbclip_premultiplied: torch.Tensor = (
                UTILITIES_COLOUR.LinearToSrgb(gt_image_radiance).clip(min=0.0, max=1.0)
            )

            gt_image_alpha = camera.gt_image_alpha.cuda()

            if camera.gt_image_emissive != None:
                gt_image_emissive = camera.gt_image_emissive.cuda()
            else:
                gt_image_emissive = None

            if tracer_config.DATASET_IS_SYNTHETIC:
                gt_material = (
                    camera.gt_image_basecolor
                    if tracer_config.PBR_ENABLED
                    else camera.gt_image_albedo
                )
                if gt_material is None:
                    material_name = "BaseColor" if tracer_config.PBR_ENABLED else "Albedo"
                    raise RuntimeError(f"Synthetic dataset has no {material_name} ground truth.")
                gt_image_albedo = gt_material.cuda()

            # [save gt: rgb/a/rgba emissives depth/normal]

            if is_to_save_groundtruths:
                UTILITIES_IO.SaveExrImage(
                    gt_image_radiance,
                    folder_path / f"gt-Radiance-exr/camera{i_camera}-Radiance-gt.exr",
                )

                UTILITIES_IO.SaveExrImage(
                    gt_image_alpha,
                    folder_path / f"gt-Alpha-exr/camera{i_camera}-Alpha-gt.exr",
                )

                if gt_image_emissive != None:
                    UTILITIES_IO.SaveExrImage(
                        gt_image_emissive,
                        folder_path
                        / f"gt-Emissive-exr/camera{i_camera}-Emissive-gt.exr",
                    )
                    UTILITIES_IO.SaveExrImage(
                        gt_image_emissive * torch.tensor([0.0, 1.0, 0.0])[:, None, None]
                        + (1.0 - gt_image_emissive) * gt_image_radiance,
                        folder_path
                        / f"gt-Emissive-exr/camera{i_camera}-Emissive-gt-w-radiances.exr",
                    )

                UTILITIES_IO.SaveExrImage(
                    camera.gt_image_normal,
                    folder_path / f"gt-Normal-exr/camera{i_camera}-Normal-gt.exr",
                )
                UTILITIES_IO.SaveImage(
                    (camera.gt_image_normal + 1.0) / 2.0,
                    folder_path / f"gt-Normal-png/camera{i_camera}-Normal-gt.png",
                )

                if tracer_config.DATASET_IS_SYNTHETIC:
                    UTILITIES_IO.SaveExrImage(
                        camera.gt_image_depth,
                        folder_path / f"gt-Depth-exr/camera{i_camera}-Depth-gt.exr",
                    )

                    UTILITIES_IO.SaveImage(
                        (camera.gt_image_depth - camera.gt_image_depth.min())
                        / (camera.gt_image_depth.max() - camera.gt_image_depth.min()),
                        folder_path / f"gt-Depth-png/camera{i_camera}-Depth-gt.png",
                    )

                    UTILITIES_IO.SaveExrImage(
                        gt_image_albedo,
                        folder_path / f"gt-Albedo-exr/camera{i_camera}-Albedo-gt.exr",
                    )

            # [render]

            with torch.no_grad():
                render_results, time_duration = Differentiable_EAG_OptiX_nobounce(
                    camera,
                    sample_renderer,
                    self,
                )

            record_durations.append(time_duration)

            # [save Hitcount]

            UTILITIES_IO.SaveExrImage(
                render_results.image_hitcount,
                folder_path
                / f"render-Hitcount-exr/camera{i_camera}-Hitcount-render.exr",
            )

            try:

                # [save Alpha]

                psnr_alpha_linear = UTILITIES_IMAGE.Psnr(
                    image=render_results.image_alpha,
                    target=gt_image_alpha,
                )
                record_psnrs_alpha_linear.append(psnr_alpha_linear.item())

                UTILITIES_IO.SaveExrImage(
                    render_results.image_alpha,
                    folder_path
                    / f"render-Alpha-exr/camera{i_camera}-Alpha-render_psnr{psnr_alpha_linear.item():.2f}.exr",
                )

            except:

                # [250116 for Teaser]

                UTILITIES_IO.SaveExrImage(
                    render_results.image_radiance,
                    folder_path
                    / f"render-Radiance-exr/camera{i_camera}-Radiance-render_duration{time_duration:.3f}s.exr",
                )

                return

            # [save Radiance]

            # image metrics - preparation

            image_radiance = render_results.image_radiance
            image_radiance_pq = UTILITIES_COLOUR.LinearToPq(image_radiance)
            image_radiance_srgbclip = UTILITIES_COLOUR.LinearToSrgb(
                image_radiance
            ).clip(min=0.0, max=1.0)

            # image metrics - psnr

            psnr_radiance_linear = UTILITIES_IMAGE.Psnr(
                image=image_radiance,
                target=gt_image_radiance,
            )
            record_psnrs_radiance_linear.append(psnr_radiance_linear.item())

            psnr_radiance_pq = UTILITIES_IMAGE.Psnr(
                image=image_radiance_pq,
                target=gt_image_radiance_pq,
            )
            record_psnrs_radiance_pq.append(psnr_radiance_pq.item())

            psnr_radiance_srgbclip = UTILITIES_IMAGE.Psnr(
                image=image_radiance_srgbclip,
                target=gt_image_radiance_rgb_srgbclip_premultiplied,
            )
            record_psnrs_radiance_srgbclip.append(psnr_radiance_srgbclip.item())

            lpips_radiance_srgbclip = UTILITIES_IMAGE.Lpips(
                image=image_radiance_srgbclip,
                target=gt_image_radiance_rgb_srgbclip_premultiplied,
            )
            record_lpipss_radiance_srgbclip.append(lpips_radiance_srgbclip.item())

            # image metrics - flip

            # ExLog(f"{image_radiance_rgb_linear_premultiplied.shape=} {image_radiance_rgb_linear_premultiplied.min()=} {image_radiance_rgb_linear_premultiplied.max()=}")
            # ExLog(f"{image_radiance_rgb_linear_premultiplied.shape=} {gt_image_radiance_rgb_linear_premultiplied.min()=} {gt_image_radiance_rgb_linear_premultiplied.max()=}")
            flip_values, flip_value = UTILITY_FLIP.CalculateFlipValues(
                image_test=image_radiance,
                image_reference=gt_image_radiance,
            )
            record_flips_radiance_linear.append(flip_value)
            UTILITIES_IO.SaveImage(
                flip_values,
                folder_path
                / f"render-Radiance-flip-linear/camera{i_camera}-flip{flip_value:.4f}.png",
            )

            UTILITIES_IO.SaveExrImage(
                render_results.image_radiance,
                folder_path
                / f"render-Radiance-exr/camera{i_camera}-Radiance-render_duration{time_duration:.3f}s_psnrsrgbclip{psnr_radiance_srgbclip.item():.2f}_lpipssrgbclip{lpips_radiance_srgbclip.item():.4f}_flip{flip_value:.4f}.exr",
            )

            # [save Emissive]

            if gt_image_emissive != None:
                psnr_emissive_linear = UTILITIES_IMAGE.Psnr(
                    image=camera.gt_image_emissive.cuda(),
                    target=render_results.image_emissive,
                )
                record_psnrs_emissive_linear.append(psnr_emissive_linear.item())

                UTILITIES_IO.SaveExrImage(
                    render_results.image_emissive,
                    folder_path
                    / f"render-Emissive-exr/camera{i_camera}-Emissive-render_psnrlinear{psnr_emissive_linear.item():.2f}.exr",
                )
            else:
                UTILITIES_IO.SaveExrImage(
                    render_results.image_emissive,
                    folder_path
                    / f"render-Emissive-exr/camera{i_camera}-Emissive-render.exr",
                )

            render_results_image_emissive_float = (
                render_results.image_emissive > 0.10
            ).to(dtype=torch.float32)

            UTILITIES_IO.SaveExrImage(
                render_results_image_emissive_float
                * torch.tensor([0.0, 1.0, 0.0])[:, None, None]
                + (1.0 - render_results_image_emissive_float)
                * render_results.image_radiance,
                folder_path
                / f"render-Emissive-exr/camera{i_camera}-Emissive-render_w-radiances.exr",
            )

            # [save Albedo]

            if tracer_config.DATASET_IS_SYNTHETIC:
                psnr_albedo_linear = UTILITIES_IMAGE.Psnr(
                    image=gt_image_albedo
                    * (1.0 - render_results_image_emissive_float),
                    target=render_results.image_albedo
                    * (1.0 - render_results_image_emissive_float),
                )
                record_psnrs_albedo_linear.append(psnr_albedo_linear.item())

                psnr_albedo_srgbclip = UTILITIES_IMAGE.Psnr(
                    image=UTILITIES_COLOUR.LinearToSrgb(
                        (
                            gt_image_albedo
                            * (1.0 - render_results_image_emissive_float)
                        )
                    ).clip(min=0.0, max=1.0),
                    target=UTILITIES_COLOUR.LinearToSrgb(
                        (
                            render_results.image_albedo
                            * (1.0 - render_results_image_emissive_float)
                        )
                    ).clip(min=0.0, max=1.0),
                )
                record_psnrs_albedo_srgbclip.append(psnr_albedo_srgbclip.item())

                UTILITIES_IO.SaveExrImage(
                    render_results.image_albedo
                    * (1.0 - render_results_image_emissive_float),
                    folder_path
                    / f"render-Albedo-exr/camera{i_camera}-Albedo-render_psnrlinear{psnr_albedo_linear.item():.2f}_psnrsrgbclip{psnr_albedo_srgbclip.item():.2f}.exr",
                )
            else:
                UTILITIES_IO.SaveExrImage(
                    render_results.image_albedo
                    * (1.0 - render_results_image_emissive_float),
                    folder_path
                    / f"render-Albedo-exr/camera{i_camera}-Albedo-render.exr",
                )

            # [save Normal]

            UTILITIES_IO.SaveExrImage(
                render_results.image_normal,
                folder_path / f"render-Normal-exr/camera{i_camera}-Normal-render.exr",
            )
            UTILITIES_IO.SaveImage(
                (render_results.image_normal + 1.0) / 2.0,
                folder_path / f"render-Normal-png/camera{i_camera}-Normal-render.png",
            )

            # [save Distance]

            UTILITIES_IO.SaveExrImage(
                render_results.image_distance,
                folder_path
                / f"render-Distance-exr/camera{i_camera}-Distance-render.exr",
            )

            render_image_depth_normal = (
                EAGTracingResult.DeriveNormalFromDistanceGivenCamera(
                    buffer_distances=render_results.buffer_distances, camera=camera
                )
            )

            UTILITIES_IO.SaveExrImage(
                render_image_depth_normal,
                folder_path
                / f"render-DepthNormal-exr/camera{i_camera}-DepthNormal-render.exr",
            )
            UTILITIES_IO.SaveImage(
                (render_image_depth_normal + 1.0) / 2.0,
                folder_path
                / f"render-DepthNormal-png/camera{i_camera}-DepthNormal-render.png",
            )

            # [save Depth]

            render_image_depth = EAGTracingResult.DeriveDepthFromDistanceGivenCamera(
                buffer_distances=render_results.buffer_distances, camera=camera
            )

            UTILITIES_IO.SaveExrImage(
                render_image_depth,
                folder_path / f"render-Depth-exr/camera{i_camera}-Depth-render.exr",
            )
            UTILITIES_IO.SaveImage(
                (render_image_depth - render_image_depth.min())
                / (render_image_depth.max() - render_image_depth.min()),
                folder_path / f"render-Depth-png/camera{i_camera}-Depth-render.png",
            )

        record_file_path = folder_path / "_records.py"
        with open(record_file_path, "w") as f:
            f.write(f"avg_duration = {sum(record_durations)/len(record_durations)}\n")
            f.write(
                f"avg_psnr_radiance_linear = {sum(record_psnrs_radiance_linear)/len(record_psnrs_radiance_linear)}\n"
            )
            f.write(
                f"avg_psnr_radiance_pq = {sum(record_psnrs_radiance_pq)/len(record_psnrs_radiance_pq)}\n"
            )
            f.write(
                f"avg_psnr_radiance_srgbclip = {sum(record_psnrs_radiance_srgbclip)/len(record_psnrs_radiance_srgbclip)}\n"
            )
            f.write(
                f"avg_lpips_radiance_srgbclip = {sum(record_lpipss_radiance_srgbclip)/len(record_lpipss_radiance_srgbclip)}\n"
            )

            f.write(
                f"avg_flip_radiance_linear = {sum(record_flips_radiance_linear)/len(record_flips_radiance_linear)}\n"
            )
            if len(record_psnrs_emissive_linear) != 0:
                f.write(
                    f"avg_psnr_emissive_linear = {sum(record_psnrs_emissive_linear)/len(record_psnrs_emissive_linear)}\n"
                )
            if tracer_config.DATASET_IS_SYNTHETIC:
                f.write(
                    f"avg_psnr_albedo_linear = {sum(record_psnrs_albedo_linear)/len(record_psnrs_albedo_linear)}\n"
                )
                f.write(
                    f"avg_psnr_albedo_srgbclip = {sum(record_psnrs_albedo_srgbclip)/len(record_psnrs_albedo_srgbclip)}\n"
                )
            f.write(
                f"avg_psnr_alpha_linear = {sum(record_psnrs_alpha_linear)/len(record_psnrs_alpha_linear)}\n"
            )

            f.write(f"\n")

            f.write(f"durations = {record_durations}\n")
            f.write(f"psnrs_radiance_linear = {record_psnrs_radiance_linear}\n")
            f.write(f"psnrs_radiance_pq = {record_psnrs_radiance_pq}\n")
            f.write(f"psnrs_radiance_srgbclip = {record_psnrs_radiance_srgbclip}\n")
            f.write(f"lpipss_radiance_srgbclip = {record_lpipss_radiance_srgbclip}\n")
            f.write(f"psnrs_emissive_linear = {record_psnrs_emissive_linear}\n")
            if tracer_config.DATASET_IS_SYNTHETIC:
                f.write(f"psnrs_albedo_linear = {record_psnrs_albedo_linear}\n")
                f.write(f"psnrs_albedo_srgbclip = {record_psnrs_albedo_srgbclip}\n")
            f.write(f"flips_radiance_linear = {record_flips_radiance_linear}\n")
            f.write(f"psnrs_alpha_linear = {record_psnrs_alpha_linear}\n")

        ExLog(f"Saved records at {record_file_path}.")

    @torch.no_grad()
    def saveSingleBounceResultsOnCameras(
        self,
        cameras: list[EAGCamera],
        tracer_config: TracerConfig,
        folder_path: pathlib.Path = None,
        spp: int = 8,
    ):
        if folder_path == None:
            folder_path = tracer_config.OUTPUT_FOLDER_PATH / f"single-bounce-spp{spp}"
        from libraries.pbr_cache_calibration import calibrated_radiance, load_cache_gain
        cache_gain = load_cache_gain(tracer_config.PBR_CACHE_CALIBRATION)
        if cache_gain is not None and tracer_config.I_SCENE_EDITING_SCENARIO not in (-1, 0):
            raise ValueError("The fitted incident cache applies to original-light single-bounce renders.")

        # [optix backend]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        configure_window_clip(sample_renderer, tracer_config)
        triangles_vertices, triangles_indices = (
            self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        )
        sample_renderer.buildAccel(
            triangles_vertices.shape[0],
            triangles_vertices.contiguous().data_ptr(),
            triangles_indices.shape[0],
            triangles_indices.contiguous().data_ptr(),
        )

        # [records]

        record_durations: list[float] = []
        record_denoised_gamma_psnrs: list[float] = []
        record_denoised_gamma_lpipss: list[float] = []
        record_denoised_linear_flips: list[float] = []
        for i_camera, camera in enumerate(cameras):

            with torch.no_grad():
                if cache_gain is not None:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                pixels_rendering_radiances, duration = (
                    Differentiable_EAG_OptiX_singlebounce(
                        camera, spp, sample_renderer, self, fixed_proposal=cache_gain is not None
                    )
                )
                if cache_gain is not None:
                    pixels_rendering_radiances = calibrated_radiance(
                        camera, sample_renderer, self, pixels_rendering_radiances, cache_gain
                    )
                    torch.cuda.synchronize()
                    duration = time.perf_counter() - start

            record_durations.append(duration)

            image_averaged_noisy = einops.rearrange(
                pixels_rendering_radiances, "p c -> c p"
            ).reshape((3, camera.image_height, camera.image_width))

            # [save image]

            # gt

            gt_image_linear = camera.gt_image_radiance_rgb_linear_premultiplied.cuda()
            UTILITIES_IO.SaveExrImage(
                gt_image_linear,
                path=folder_path / f"camera{i_camera}_gt-radiance_rgb.exr",
            )

            # noisy

            psnr_gamma_rendered_noisy = UTILITIES_IMAGE.Psnr(
                UTILITIES_COLOUR.LinearToSrgb(image_averaged_noisy).clip(
                    min=0.0, max=1.0
                ),
                UTILITIES_COLOUR.LinearToSrgb(gt_image_linear).clip(min=0.0, max=1.0),
            )
            UTILITIES_IO.SaveExrImage(
                image_averaged_noisy,
                path=folder_path
                / f"camera{i_camera}_spp{spp}_radiance_noisy_psnrsrgbclip{psnr_gamma_rendered_noisy.item():.2f}.exr",
            )

            # denoised

            image_averaged_denoised = UTILITIES_IMAGE.Denoise(
                image=image_averaged_noisy
            )

            image_render_denoised_gamma_clipped = UTILITIES_COLOUR.LinearToSrgb(
                image_averaged_denoised
            ).clip(min=0.0, max=1.0)
            image_gt_gamma_clipped = UTILITIES_COLOUR.LinearToSrgb(
                gt_image_linear
            ).clip(min=0.0, max=1.0)

            # [psnr]
            psnr_gamma_rendered_denoised = UTILITIES_IMAGE.Psnr(
                image_render_denoised_gamma_clipped,
                image_gt_gamma_clipped,
            )
            record_denoised_gamma_psnrs.append(psnr_gamma_rendered_denoised.item())
            # [lpips]
            lpips_gamma_rendered_denoised = UTILITIES_IMAGE.Lpips(
                image_render_denoised_gamma_clipped,
                image_gt_gamma_clipped,
            )
            record_denoised_gamma_lpipss.append(lpips_gamma_rendered_denoised.item())
            # [flip]
            image_flip_values, flip_linear_rendered_denoised = (
                UTILITY_FLIP.CalculateFlipValues(
                    image_test=image_averaged_denoised,
                    image_reference=gt_image_linear,
                )
            )
            record_denoised_linear_flips.append(flip_linear_rendered_denoised)
            UTILITIES_IO.SaveImage(
                image_flip_values,
                folder_path
                / f"camera{i_camera}_spp{spp}_fliplinear{flip_linear_rendered_denoised:.4f}.png",
            )

            UTILITIES_IO.SaveExrImage(
                image_averaged_denoised,
                path=folder_path
                / f"camera{i_camera}_spp{spp}_radiance_duration{duration:.3f}_denoised_psnrsrgbclip{psnr_gamma_rendered_denoised.item():.2f}_lpipssrgbclip{lpips_gamma_rendered_denoised.item():.4f}_fliplinear{flip_linear_rendered_denoised:.4f}.exr",
            )

        record_file_path = folder_path / "_records.py"

        with open(record_file_path, "w") as f:
            f.write(f"avg_duration = {sum(record_durations)/len(record_durations)}\n")
            f.write(
                f"avg_denoised_gamma_psnrs = {sum(record_denoised_gamma_psnrs)/len(record_denoised_gamma_psnrs)}\n"
            )

            f.write(
                f"avg_denoised_gamma_lpipss = {sum(record_denoised_gamma_lpipss)/len(record_denoised_gamma_lpipss)}\n"
            )
            f.write(
                f"avg_denoised_linear_flips = {sum(record_denoised_linear_flips)/len(record_denoised_linear_flips)}\n"
            )

            f.write(f"\n")

            f.write(f"durations = {record_durations}\n")
            f.write(f"denoised_gamma_psnrs = {record_denoised_gamma_psnrs}\n")
            f.write(f"cache_gain = {cache_gain!r}\n")

            f.write(f"denoised_gamma_lpipss = {record_denoised_gamma_lpipss}\n")
            f.write(f"denoised_linear_flips = {record_denoised_linear_flips}\n")

    @torch.no_grad()
    def savePathTracingResultsOnCameras(
        self,
        tracer_config: TracerConfig,
        cameras: list[EAGCamera],
        spp: int = 8,
        bounce_limit: int = 8,
        folder_path: pathlib.Path = None,
    ):
        if folder_path == None:
            folder_path = tracer_config.OUTPUT_FOLDER_PATH / "path-tracing"

        # [optix backend]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        configure_window_clip(sample_renderer, tracer_config)
        if getattr(tracer_config, "PBR_PT_LAMBERT_SHADING", False):
            if not tracer_config.PBR_ENABLED:
                raise ValueError("PBR_PT_LAMBERT_SHADING requires the A8 integrator")
            sample_renderer.setPbrLambertShading(True)
        triangles_vertices, triangles_indices = (
            self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        )
        sample_renderer.buildAccel(
            triangles_vertices.shape[0],
            triangles_vertices.contiguous().data_ptr(),
            triangles_indices.shape[0],
            triangles_indices.contiguous().data_ptr(),
        )

        emitter_ids, emitter_pdf, emitter_cdf, reverse_emitter_pdf = (
            self.buildEmitterSamplingDistribution(
                emissive_threshold=tracer_config.PBR_PT_EMITTER_THRESHOLD
            )
        )
        ExLog(
            f"P4 emitter distribution contains {emitter_ids.numel()} surfels "
            f"above threshold {tracer_config.PBR_PT_EMITTER_THRESHOLD}."
        )

        # [records]

        record_durations: list[float] = []
        record_denoised_gamma_psnrs: list[float] = []
        record_denoised_gamma_lpipss: list[float] = []
        record_denoised_linear_flips: list[float] = []
        record_decomposition_errors: list[float] = []
        record_frame_ids: list[str] = []
        record_noisy_gamma_psnrs: list[float] = []
        record_shadow_means: list[float] = []
        record_shadow_mins: list[float] = []
        record_shadow_maxs: list[float] = []
        record_direct_means: list[float] = []
        record_direct_maxs: list[float] = []
        record_indirect_means: list[float] = []
        record_indirect_maxs: list[float] = []
        baking_teachers = tracer_config.PBR_ENABLED and getattr(tracer_config, "RENDER_FOR_LIGHT_BAKING", False)
        teacher_records = []
        if baking_teachers and len({c.name for c in cameras}) != len(cameras):
            raise ValueError("Teacher rendering requires unique camera names")

        for i_camera, camera in enumerate(cameras):
            # if i_camera in [26, 23, 33, 15, 27]: # [my-box]
            # middle (26)
            # left (23), right (33)
            # left back (15), right back (27)

            # if i_camera in [8, 9, 14, 20, 29]:  # [FR-classroom]

            rays = camera.generateRays()

            frame_id = str(camera.name).replace("\\", "/").split("/")[-1]
            if not frame_id:
                frame_id = f"camera{i_camera}"

            pixels_rendering_radiances = torch.zeros(
                (camera.image_height * camera.image_width, 3),
                dtype=torch.float32,
                device="cuda",
            )
            pixels_direct_radiances = torch.zeros_like(pixels_rendering_radiances)
            pixels_indirect_radiances = torch.zeros_like(pixels_rendering_radiances)
            pixels_emission_radiances = torch.zeros_like(pixels_rendering_radiances)
            pixels_shadow_visibilities = torch.zeros(
                (camera.image_height * camera.image_width, 1),
                dtype=torch.float32,
                device="cuda",
            )

            with ExTimer(f"path tracing, spp {spp}", enable=True):
                timer = ExTimer("tmp")
                sample_renderer.pathtracing(
                    # [numbers]
                    camera.image_height,
                    camera.image_width,
                    bounce_limit,  # bounce_limit
                    spp,  # spp
                    tracer_config.PBR_ENABLED
                    and tracer_config.PBR_PT_USE_DISNEY_SAMPLING,
                    tracer_config.PBR_ENABLED and tracer_config.PBR_PT_USE_NEE,
                    tracer_config.PBR_ENABLED and tracer_config.PBR_PT_USE_MIS,
                    tracer_config.PBR_ENABLED
                    and tracer_config.PBR_PT_EXCLUDE_SHADOW_SOURCE,
                    tracer_config.PBR_ENABLED
                    and tracer_config.PBR_PT_EXCLUDE_SHADOW_TARGET,
                    tracer_config.PBR_ENABLED
                    and tracer_config.PBR_PT_USE_RUSSIAN_ROULETTE,
                    tracer_config.PBR_PT_RR_START_BOUNCE,
                    tracer_config.PBR_PT_LIGHT_SAMPLES,
                    tracer_config.PBR_PT_SHADOW_TMIN,
                    # [input - surfels]
                    self.positions.contiguous().data_ptr(),
                    self.scales.contiguous().data_ptr(),
                    self.quaternions.contiguous().data_ptr(),
                    self.opacities.contiguous().data_ptr(),
                    self.radiances.contiguous().data_ptr(),
                    self.emissives.contiguous().data_ptr(),
                    self.albedos.contiguous().data_ptr(),
                    self.roughnesses.contiguous().data_ptr(),
                    self.metallics.contiguous().data_ptr(),
                    # [input - emitter sampling]
                    emitter_ids.numel(),
                    emitter_ids.contiguous().data_ptr(),
                    emitter_pdf.contiguous().data_ptr(),
                    emitter_cdf.contiguous().data_ptr(),
                    reverse_emitter_pdf.contiguous().data_ptr(),
                    # [input - rays]
                    rays.origins.contiguous().data_ptr(),
                    rays.directions.contiguous().data_ptr(),
                    # [output - results]
                    pixels_rendering_radiances.contiguous().data_ptr(),
                    pixels_direct_radiances.contiguous().data_ptr(),
                    pixels_indirect_radiances.contiguous().data_ptr(),
                    pixels_emission_radiances.contiguous().data_ptr(),
                    pixels_shadow_visibilities.contiguous().data_ptr(),
                )
                duration = timer.stop()
            record_durations.append(duration)

            image_averaged_noisy = einops.rearrange(
                pixels_rendering_radiances, "p c -> c p"
            ).reshape((3, camera.image_height, camera.image_width))
            image_direct = EAGTracingResult.pc2cp(
                pixels_direct_radiances, camera.image_height, camera.image_width
            )
            image_indirect = EAGTracingResult.pc2cp(
                pixels_indirect_radiances, camera.image_height, camera.image_width
            )
            image_emission = EAGTracingResult.pc2cp(
                pixels_emission_radiances, camera.image_height, camera.image_width
            )
            image_shadow = EAGTracingResult.pc2cp(
                pixels_shadow_visibilities, camera.image_height, camera.image_width
            )

            p4_outputs = {
                "total": image_averaged_noisy,
                "direct": image_direct,
                "indirect": image_indirect,
                "emission": image_emission,
                "shadow": image_shadow,
            }
            for output_name, output in p4_outputs.items():
                if not torch.isfinite(output).all():
                    raise RuntimeError(
                        f"P4 {output_name} contains NaN/Inf for {frame_id}."
                    )
            if image_shadow.min().item() < 0.0 or image_shadow.max().item() > 1.0:
                raise RuntimeError(f"P4 shadow is outside [0, 1] for {frame_id}.")

            record_frame_ids.append(frame_id)
            record_shadow_means.append(image_shadow.mean().item())
            record_shadow_mins.append(image_shadow.min().item())
            record_shadow_maxs.append(image_shadow.max().item())
            record_direct_means.append(image_direct.mean().item())
            record_direct_maxs.append(image_direct.max().item())
            record_indirect_means.append(image_indirect.mean().item())
            record_indirect_maxs.append(image_indirect.max().item())

            decomposition_error = (
                image_averaged_noisy - image_direct - image_indirect - image_emission
            ).abs().max().item()
            record_decomposition_errors.append(decomposition_error)
            if decomposition_error >= 1.0e-4:
                raise RuntimeError(
                    f"P4 decomposition mismatch for {frame_id}: {decomposition_error}"
                )

            if baking_teachers:
                path = folder_path / f"teacher-{i_camera:04d}_spp{spp}_denoised.exr"
                denoised = UTILITIES_IMAGE.Denoise(image=image_averaged_noisy)
                if not torch.isfinite(denoised).all():
                    raise ValueError(f"Nonfinite baking teacher for {camera.name}")
                UTILITIES_IO.SaveExrImage(denoised, path=path)
                teacher_records.append(record_teacher(camera, path))
                continue

            if tracer_config.PBR_PT_SAVE_DECOMPOSITION:
                UTILITIES_IO.SaveExrImage(
                    image_direct, path=folder_path / f"{frame_id}_direct.exr"
                )
                UTILITIES_IO.SaveExrImage(
                    image_indirect, path=folder_path / f"{frame_id}_indirect.exr"
                )
                UTILITIES_IO.SaveExrImage(
                    image_emission, path=folder_path / f"{frame_id}_emission.exr"
                )
                UTILITIES_IO.SaveExrImage(
                    image_shadow, path=folder_path / f"{frame_id}_shadow.exr"
                )
                material_basecolor, material_roughness, material_metallic = (
                    Differentiable_EAG_OptiX_materialpass(
                        camera, sample_renderer, self
                    )
                )
                UTILITIES_IO.SaveExrImage(
                    material_basecolor,
                    path=folder_path / f"{frame_id}_BaseColor.exr",
                )
                UTILITIES_IO.SaveExrImage(
                    material_roughness,
                    path=folder_path / f"{frame_id}_Roughness.exr",
                )
                UTILITIES_IO.SaveExrImage(
                    material_metallic,
                    path=folder_path / f"{frame_id}_Metallic.exr",
                )

            # [save image]

            # gt

            gt_image_linear = camera.gt_image_radiance_rgb_linear_premultiplied.cuda()
            UTILITIES_IO.SaveExrImage(
                gt_image_linear,
                path=folder_path / f"{frame_id}_gt-radiance_rgb.exr",
            )

            try:

                # noisy

                psnr_gamma_rendered_noisy = UTILITIES_IMAGE.Psnr(
                    UTILITIES_COLOUR.LinearToSrgb(image_averaged_noisy).clip(
                        min=0.0, max=1.0
                    ),
                    UTILITIES_COLOUR.LinearToSrgb(gt_image_linear).clip(
                        min=0.0, max=1.0
                    ),
                )
                record_noisy_gamma_psnrs.append(
                    psnr_gamma_rendered_noisy.item()
                )
                UTILITIES_IO.SaveExrImage(
                    image_averaged_noisy,
                    path=folder_path
                    / f"{frame_id}_spp{spp}_radiance_noisy_psnrsrgbclip{psnr_gamma_rendered_noisy.item():.2f}.exr",
                )

            except:

                # [260116 for Teaser]

                UTILITIES_IO.SaveExrImage(
                    image_averaged_noisy,
                    path=folder_path / f"{frame_id}_spp{spp}_radiance_noisy.exr",
                )

                image_averaged_denoised = UTILITIES_IMAGE.Denoise(
                    image=image_averaged_noisy
                )

                UTILITIES_IO.SaveExrImage(
                    image_averaged_denoised,
                    path=folder_path
                    / f"{frame_id}_spp{spp}_radiance_duration{duration:.3f}_denoised.exr",
                )

                ExLog(f"Saved {spp=}", "Teaser")

                return

            # denoised

            image_averaged_denoised = UTILITIES_IMAGE.Denoise(
                image=image_averaged_noisy
            )
            psnr_linear_rendered_denoised = UTILITIES_IMAGE.Psnr(
                image_averaged_denoised, gt_image_linear
            )
            image_render_denoised_gamma_clipped = UTILITIES_COLOUR.LinearToSrgb(
                image_averaged_denoised
            ).clip(min=0.0, max=1.0)
            image_gt_gamma_clipped = UTILITIES_COLOUR.LinearToSrgb(
                gt_image_linear
            ).clip(min=0.0, max=1.0)

            psnr_gamma_rendered_denoised = UTILITIES_IMAGE.Psnr(
                image_render_denoised_gamma_clipped,
                image_gt_gamma_clipped,
            )
            record_denoised_gamma_psnrs.append(psnr_gamma_rendered_denoised.item())

            lpips_gamma_rendered_denoised = UTILITIES_IMAGE.Lpips(
                image_render_denoised_gamma_clipped,
                image_gt_gamma_clipped,
            )
            record_denoised_gamma_lpipss.append(lpips_gamma_rendered_denoised.item())

            image_flip_values, flip_linear_rendered_denoised = (
                UTILITY_FLIP.CalculateFlipValues(
                    image_test=image_averaged_denoised,
                    image_reference=gt_image_linear,
                )
            )
            record_denoised_linear_flips.append(flip_linear_rendered_denoised)
            UTILITIES_IO.SaveImage(
                image_flip_values,
                folder_path
                / f"{frame_id}_spp{spp}_fliplinear{flip_linear_rendered_denoised:.4f}.png",
            )

            UTILITIES_IO.SaveExrImage(
                image_averaged_denoised,
                path=folder_path
                / f"{frame_id}_spp{spp}_radiance_duration{duration:.3f}_denoised_psnrsrgbclip{psnr_gamma_rendered_denoised.item():.2f}_lpipssrgbclip{lpips_gamma_rendered_denoised.item():.4f}_fliplinear{flip_linear_rendered_denoised:.4f}.exr",
            )

        if baking_teachers:
            write_manifest(folder_path, teacher_records, tracer_config.OUTPUT_FOLDER_PATH / "edited.ply",
                           spp, bounce_limit, tracer_config.I_SCENE_EDITING_SCENARIO,
                           split=getattr(tracer_config, "bake_manifest_split", "train"))
            return
        record_file_path = folder_path / "_records.py"

        with open(record_file_path, "w") as f:
            f.write(f"avg_duration = {sum(record_durations)/len(record_durations)}\n")
            f.write(
                f"avg_noisy_gamma_psnrs = {sum(record_noisy_gamma_psnrs)/len(record_noisy_gamma_psnrs)}\n"
            )
            f.write(
                f"avg_denoised_gamma_psnrs = {sum(record_denoised_gamma_psnrs)/len(record_denoised_gamma_psnrs)}\n"
            )

            f.write(
                f"avg_denoised_gamma_lpipss = {sum(record_denoised_gamma_lpipss)/len(record_denoised_gamma_lpipss)}\n"
            )
            f.write(
                f"avg_denoised_linear_flips = {sum(record_denoised_linear_flips)/len(record_denoised_linear_flips)}\n"
            )

            f.write(f"\n")

            f.write(f"durations = {record_durations}\n")
            f.write(f"frame_ids = {record_frame_ids}\n")
            f.write(f"noisy_gamma_psnrs = {record_noisy_gamma_psnrs}\n")
            f.write(f"denoised_gamma_psnrs = {record_denoised_gamma_psnrs}\n")

            f.write(f"denoised_gamma_lpipss = {record_denoised_gamma_lpipss}\n")
            f.write(f"denoised_linear_flips = {record_denoised_linear_flips}\n")
            f.write(f"decomposition_errors = {record_decomposition_errors}\n")
            f.write(f"shadow_means = {record_shadow_means}\n")
            f.write(f"shadow_mins = {record_shadow_mins}\n")
            f.write(f"shadow_maxs = {record_shadow_maxs}\n")
            f.write(f"direct_means = {record_direct_means}\n")
            f.write(f"direct_maxs = {record_direct_maxs}\n")
            f.write(f"indirect_means = {record_indirect_means}\n")
            f.write(f"indirect_maxs = {record_indirect_maxs}\n")
            f.write(f"emissive_surfels_count = {emitter_ids.numel()}\n")
            f.write(
                f"pbr_pt_use_disney_sampling = {tracer_config.PBR_PT_USE_DISNEY_SAMPLING}\n"
                f"pbr_pt_lambert_shading = {getattr(tracer_config, 'PBR_PT_LAMBERT_SHADING', False)}\n"
            )
            f.write(f"pbr_pt_use_nee = {tracer_config.PBR_PT_USE_NEE}\n")
            f.write(f"pbr_pt_use_mis = {tracer_config.PBR_PT_USE_MIS}\n")
            f.write(
                f"pbr_pt_exclude_shadow_source = {tracer_config.PBR_PT_EXCLUDE_SHADOW_SOURCE}\n"
            )
            f.write(
                f"pbr_pt_exclude_shadow_target = {tracer_config.PBR_PT_EXCLUDE_SHADOW_TARGET}\n"
            )
            f.write(f"pbr_pt_shadow_tmin = {tracer_config.PBR_PT_SHADOW_TMIN}\n")
            f.write(
                f"pbr_pt_use_russian_roulette = {tracer_config.PBR_PT_USE_RUSSIAN_ROULETTE}\n"
            )


class LearnableEmissionAwareGaussians(torch.nn.Module):

    def ActivationScales(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationScales(y: torch.Tensor) -> torch.Tensor:
        return torch.log(y / (1 - y))

    def ActivationQauternions(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(x)

    def ActivationOpacities(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationOpacities(y: torch.Tensor) -> torch.Tensor:
        return torch.log(y / (1 - y))

    def ActivationRadiances(x: torch.Tensor) -> torch.Tensor:
        return 100.0 * torch.sigmoid(x)

    def InverseActivationRadiance(y: torch.Tensor) -> torch.Tensor:
        return torch.log((y / 100.0) / (1 - (y / 100.0)))

    def ActivationEmissives(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationEmissives(y: torch.Tensor) -> torch.Tensor:
        return torch.log(y / (1 - y))

    def ActivationAlbedos(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationAlbedos(y: torch.Tensor) -> torch.Tensor:
        return torch.log(y / (1 - y))

    def ActivationRoughnesses(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationRoughnesses(y: torch.Tensor) -> torch.Tensor:
        y = y.clamp(1e-6, 1.0 - 1e-6)
        return torch.log(y / (1 - y))

    def ActivationMetallics(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def InverseActivationMetallics(y: torch.Tensor) -> torch.Tensor:
        y = y.clamp(1e-6, 1.0 - 1e-6)
        return torch.log(y / (1 - y))

    def __init__(
        self,
        gaussians: EmissionAwareGaussians,
        nvs_dataset: EAGNvsDataset,
    ) -> None:
        """
        pass in initialized Gaussians. LearnableGaussians only counts for optimization with a fixed number of Gaussians.
        """
        super().__init__()

        self.count: int = gaussians.count

        self.nvs_dataset: EAGNvsDataset = nvs_dataset

        if gaussians.positions.isnan().any():
            ExLog("LearnableGaussian.__init__() has nan!!!", "ERROR")
            exit(-1)

        # ExLog("clip scale to [0.01, 0.99] to avoid exploded gradient dL_dscale")
        gaussians.scales = gaussians.scales.clip(min=0.000001, max=0.999999)

        with torch.no_grad():
            self.parameters_positions: torch.Tensor = torch.nn.Parameter(
                gaussians.positions.clone(),
                requires_grad=True,
            )
            self.parameters_scales: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationScales(
                    gaussians.scales.clone()
                ),
                requires_grad=True,
            )
            self.parameters_quaternions: torch.Tensor = torch.nn.Parameter(
                gaussians.quaternions.clone(),
                requires_grad=True,
            )
            self.parameters_opacities: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationOpacities(
                    gaussians.opacities.clone()
                ),
                requires_grad=True,
            )
            self.parameters_radiances: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationRadiance(
                    gaussians.radiances.clone()
                ),
                requires_grad=True,
            )

            self.parameters_emissives: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationEmissives(
                    gaussians.emissives.clone()
                ),
                requires_grad=True,
            )

            self.parameters_albedos: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationAlbedos(
                    gaussians.albedos.clone()
                ),
                requires_grad=True,
            )
            self.parameters_roughnesses: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationRoughnesses(
                    gaussians.roughnesses.clone()
                ),
                requires_grad=True,
            )
            self.parameters_metallics: torch.Tensor = torch.nn.Parameter(
                LearnableEmissionAwareGaussians.InverseActivationMetallics(
                    gaussians.metallics.clone()
                ),
                requires_grad=True,
            )

    @property
    def positions(self) -> torch.Tensor:
        return self.parameters_positions

    @property
    def scales(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationScales(self.parameters_scales)

    @property
    def quaternions(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationQauternions(
            self.parameters_quaternions
        )

    @property
    def opacities(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationOpacities(
            self.parameters_opacities
        )

    @property
    def radiances(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationRadiances(
            self.parameters_radiances
        )

    @property
    def emissives(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationEmissives(
            self.parameters_emissives
        )

    @property
    def albedos(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationAlbedos(
            self.parameters_albedos
        )

    @property
    def roughnesses(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationRoughnesses(
            self.parameters_roughnesses
        )

    @property
    def metallics(self) -> torch.Tensor:
        return LearnableEmissionAwareGaussians.ActivationMetallics(
            self.parameters_metallics
        )

    def get_triangles_vertices_and_indices_for_optix_build_acceleration_structure(
        self, *args, **kwargs
    ):
        return EmissionAwareGaussians.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure(
            self, *args, **kwargs
        )

    def train(self, tracer_config: TracerConfig, cameras: list[EAGCamera]) -> None:

        # cameras = self.nvs_dataset.train_set_cameras

        # https://pytorch.org/docs/stable/optim.html
        parameters = [
            {
                "params": [self.parameters_positions],
                "lr": tracer_config.LEARNING_RATE_POSITION
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_scales],
                "lr": tracer_config.LEARNING_RATE_SCALE
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_quaternions],
                "lr": tracer_config.LEARNING_RATE_QUATERNION
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_opacities],
                "lr": tracer_config.LEARNING_RATE_OPACITY
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_radiances],
                "lr": tracer_config.LEARNING_RATE_RADIANCE
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_emissives],
                "lr": tracer_config.LEARNING_RATE_EMISSIVE
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
            {
                "params": [self.parameters_roughnesses],
                "lr": 0.0,
            },
            {
                "params": [self.parameters_metallics],
                "lr": 0.0,
            },
        ]
        optimizer = torch.optim.Adam(parameters, lr=0.0)

        record_forward_durations = []
        record_backward_durations = []

        # [prepare SampleRenderer()]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        training_trace = [] if getattr(tracer_config, "RECORD_TRAINING_TRACE", False) else None

        # for iter in tqdm.tqdm(range(tracer_config.ITERATION + 1)):
        for iter in range(tracer_config.ITERATION + 1):

            if iter % 100 == 0:
                ExLog(f"Training... iter{iter}")

            if iter == 0 and tracer_config.SAVE_ITER0_RENDERS:

                with torch.no_grad():

                    initial_gaussians: EmissionAwareGaussians = self.toGaussians()

                    ExLog(f"Saving iter0 results...")

                    initial_gaussians.savePly(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter0-plys/optimized-2d-gaussians.ply"
                    )
                    initial_gaussians.saveColoredPointCloud(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter0-plys/colored-point-cloud.ply"
                    )
                    initial_gaussians.saveColoredPointCloudEmissivesWithThreshold(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter0-plys/colored-point-cloud_highlight-emissive-parts.ply"
                    )
                    initial_gaussians.saveColoredBoundingRectangles(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter0-plys/colored-bounding-rectangles_scale-multiple-1.0.ply"
                    )
                    initial_gaussians.saveTsdfMeshFromDepthAndRgb(
                        tracer_config=tracer_config,
                        train_set_cameras=self.nvs_dataset.train_set_cameras,
                        folder=tracer_config.OUTPUT_FOLDER_PATH / f"iter0-plys",
                    )

                    initial_gaussians.saveNoBounceResultsOnCameras(
                        tracer_config=tracer_config,
                        cameras=self.nvs_dataset.test_set_cameras,
                        folder_path=tracer_config.OUTPUT_FOLDER_PATH / f"iter0-images",
                        is_to_save_groundtruths=True,
                    )

                    ExLog(f"Saved iter0 results.")

            # [rebuild scene, since surfels were updated]

            with torch.no_grad():

                triangles_vertices, triangles_indices = (
                    self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
                )

                sample_renderer.buildAccel(
                    triangles_vertices.shape[0],
                    triangles_vertices.contiguous().data_ptr(),
                    triangles_indices.shape[0],
                    triangles_indices.contiguous().data_ptr(),
                )

            # [pick camera]

            random_i_train_camera = random.randint(0, len(cameras) - 1)
            random_train_camera: EAGCamera = cameras[random_i_train_camera]

            # [prepare gt for further usage]

            # not pre-multiplied
            if random_train_camera.path_tracing_radiance_rgb_linear == None:
                # [common training process using gt]
                image_rgbs_linear_premultiplied_gt = (
                    random_train_camera.gt_image_radiance_rgb_linear_premultiplied.cuda()
                )
            else:
                # [light baking process using re-loaded path tracing rendering]
                image_rgbs_linear_premultiplied_gt = (
                    random_train_camera.path_tracing_radiance_rgb_linear.cuda()
                )

            image_rgbs_pq_premultiplied_gt = UTILITIES_COLOUR.LinearToPq(
                image_rgbs_linear_premultiplied_gt
            )
            image_as_gt = random_train_camera.gt_image_alpha.cuda()
            if random_train_camera.gt_image_emissive != None:
                image_emissives_0or1_gt = random_train_camera.gt_image_emissive.cuda()

            # [call optix backend]

            (
                render_results,
                record_forward_duration,
            ) = Differentiable_EAG_OptiX_nobounce(
                random_train_camera, sample_renderer, self
            )
            record_forward_durations.append(record_forward_duration)

            # [loss - rgb]

            # add black background
            loss_l1: torch.Tensor = UTILITIES_IMAGE.L1Loss(
                image=UTILITIES_COLOUR.LinearToPq(render_results.image_radiance),
                target=image_rgbs_pq_premultiplied_gt,
            )
            ssim: torch.Tensor = UTILITIES_IMAGE.Ssim(
                image=UTILITIES_COLOUR.LinearToPq(render_results.image_radiance),
                target=image_rgbs_pq_premultiplied_gt,
            )
            loss_dssim: torch.Tensor = 1.0 - ssim

            # [loss - emissive]

            if random_train_camera.gt_image_emissive != None:
                loss_emissives = torch.abs(
                    (render_results.image_emissive - image_emissives_0or1_gt)
                ).mean()
            else:
                loss_emissives = torch.tensor([0.0])

            # [loss - alpha]

            loss_alpha_channel_supervision = (
                UTILITIES_IMAGE.L1Loss(render_results.image_alpha, image_as_gt)
                # if iter > 3000
                # else torch.tensor([0.0])
            )

            # [loss - normal supervision]

            loss_normal_supervision = (
                (
                    1.0
                    - (
                        render_results.image_normal
                        * random_train_camera.gt_image_normal.cuda()
                    ).sum(dim=0, keepdim=True)
                ).mean()
                if iter > tracer_config.NORMAL_SUPERVISION_START_FROM_ITER
                else torch.tensor([0.0])
            )

            # [loss - normal consistency]

            image_depth_normal = EAGTracingResult.DeriveNormalFromDistanceGivenCamera(
                buffer_distances=render_results.buffer_distances,
                camera=random_train_camera,
            )

            loss_consistency_between_direct_normal_and_depth_normal = (
                (
                    1.0
                    - (
                        (
                            image_depth_normal
                            * random_train_camera.gt_image_normal.cuda()
                        )[:, 1:-1, 1:-1]
                    ).sum(dim=0, keepdim=True)
                ).mean()
                if iter > tracer_config.NORMAL_CONSISTENCY_START_FROM_ITER
                else torch.tensor([0.0])
            )

            # [loss - depth supervision for synthetic scene]

            if tracer_config.DATASET_IS_SYNTHETIC:

                render_image_depth = (
                    EAGTracingResult.DeriveDepthFromDistanceGivenCamera(
                        buffer_distances=render_results.buffer_distances,
                        camera=random_train_camera,
                    )
                )

                loss_depth_supervision = (
                    UTILITIES_IMAGE.L1Loss(
                        render_image_depth,
                        random_train_camera.gt_image_depth.cuda(),
                    )
                    if iter > tracer_config.DEPTH_SUPERVISION_START_FROM_ITER
                    else torch.tensor([0.0])
                )

            # [full loss: \mathcal{L}]

            loss: torch.Tensor = (
                (
                    loss_l1 * (1.0 - tracer_config.LOSS_LAMBDA_DSSIM)
                    + loss_dssim * tracer_config.LOSS_LAMBDA_DSSIM
                )
                * tracer_config.LOSS_OVERALL_RADIANCE
                + loss_emissives * tracer_config.LOSS_EMISSIVE_MASK_SUPERVISION
                + loss_alpha_channel_supervision
                * tracer_config.LOSS_ALPHA_CHANNEL_SUPERVISION
                + loss_normal_supervision * tracer_config.LOSS_NORMAL_SUPERVISION
                + (
                    loss_depth_supervision * tracer_config.LOSS_DEPTH_SUPERVISION
                    if tracer_config.DATASET_IS_SYNTHETIC
                    else 0.0
                )
                + loss_consistency_between_direct_normal_and_depth_normal
                * tracer_config.LOSS_NORMAL_CONSISTENCY
            )

            # [backward]

            time_backward_start = time.perf_counter()

            optimizer.zero_grad()
            if training_trace is not None:
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite Stage0 loss at update {iter+1} camera {random_train_camera.name}: "
                                     f"L1={float(loss_l1)}, DSSIM={float(loss_dssim)}, "
                                     f"emissive={float(loss_emissives)}, alpha={float(loss_alpha_channel_supervision)}")
            loss.backward(retain_graph=True)

            # print()
            # ExLog(f"[DEBUG] {iter=} {self.parameters_scales.grad.min()=} {self.parameters_scales.grad.max()=} {self.parameters_scales.grad.mean()=} {self.parameters_scales.grad.median()=}")

            if torch.isnan(self.parameters_positions._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_positions._grad).sum()=}")
                breakpoint()
                exit()
            if torch.isnan(self.parameters_scales._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_scales._grad).sum()=}")
                breakpoint()
                exit()
            if torch.isnan(self.parameters_quaternions._grad).sum() != 0:
                ExLog(
                    f"{iter=} {torch.isnan(self.parameters_quaternions._grad).sum()=}"
                )
                breakpoint()
                exit()
            if torch.isnan(self.parameters_opacities._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_opacities._grad).sum()=}")
                breakpoint()
                exit()
            if torch.isnan(self.parameters_radiances._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_radiances._grad).sum()=}")
                breakpoint()
                exit()
            if torch.isnan(self.parameters_emissives._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_emissives._grad).sum()=}")
                breakpoint()
                exit()

            optimizer.step()

            time_backward_end = time.perf_counter()
            if training_trace is not None:
                training_trace.append({"update": iter + 1, "camera": random_train_camera.name,
                                       "loss": value})
            record_backward_durations.append(time_backward_end - time_backward_start)

            # [save results]

            with torch.no_grad():
                # if iter % 10 == 0:
                #     optimized_gaussians = self.toGaussians()

                #     ExLog(
                #         f"{optimized_gaussians.positions.min().item()=} {optimized_gaussians.positions.max().item()=} {optimized_gaussians.positions.mean().item()=} {optimized_gaussians.positions.median().item()=}"
                #     )
                #     ExLog(
                #         f"{optimized_gaussians.scales.min().item()=} {optimized_gaussians.scales.max().item()=} {optimized_gaussians.scales.mean().item()=} {optimized_gaussians.scales.median().item()=}"
                #     )
                #     ExLog(
                #         f"{optimized_gaussians.quaternions.min().item()=} {optimized_gaussians.quaternions.max().item()=} {optimized_gaussians.quaternions.mean().item()=} {optimized_gaussians.quaternions.median().item()=}"
                #     )

                #     ExLog(
                #         f"{optimized_gaussians.opacities.min().item()=} {optimized_gaussians.opacities.max().item()=} {optimized_gaussians.opacities.mean().item()=} {optimized_gaussians.opacities.median().item()=}"
                #     )
                #     ExLog(
                #         f"{optimized_gaussians.radiances.min().item()=} {optimized_gaussians.radiances.max().item()=} {optimized_gaussians.radiances.mean().item()=} {optimized_gaussians.radiances.median().item()=}"
                #     )

                if iter in tracer_config.ITERATIONS_TO_SAVE:
                    optimized_gaussians = self.toGaussians()

                    optimized_gaussians.savePly(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-plys/optimized-2d-gaussians.ply"
                    )
                    optimized_gaussians.saveColoredPointCloud(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-plys/colored-point-cloud.ply"
                    )
                    optimized_gaussians.saveColoredPointCloudEmissivesWithThreshold(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-plys/colored-point-cloud_highlight-emissive-parts.ply"
                    )
                    optimized_gaussians.saveColoredBoundingRectangles(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-plys/colored-bounding-rectangles_scale-multiple-1.0.ply"
                    )
                    if tracer_config.SAVE_FINAL_TSDF:
                        optimized_gaussians.saveTsdfMeshFromDepthAndRgb(
                            tracer_config=tracer_config,
                            train_set_cameras=self.nvs_dataset.train_set_cameras,
                            folder=tracer_config.OUTPUT_FOLDER_PATH / f"iter{iter}-plys",
                        )

                if iter in tracer_config.ITERATIONS_TO_EVALUATE:
                    optimized_gaussians: EmissionAwareGaussians = self.toGaussians()

                    optimized_gaussians.saveNoBounceResultsOnCameras(
                        tracer_config=tracer_config,
                        cameras=self.nvs_dataset.test_set_cameras,
                        folder_path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-images",
                    )

        if training_trace is not None:
            with (tracer_config.OUTPUT_FOLDER_PATH / "training-trace.json").open("x", encoding="utf-8") as f:
                json.dump(training_trace, f, allow_nan=False)
        record_file_path = tracer_config.OUTPUT_FOLDER_PATH / "optimization/_records.py"
        record_file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(record_file_path, "w") as f:
            f.write(
                f"avg_forward_durations = {sum(record_forward_durations)/len(record_forward_durations)}\n"
            )
            f.write(
                f"avg_backward_durations = {sum(record_backward_durations)/len(record_backward_durations)}\n"
            )
            f.write(f"\n")
            f.write(f"forward_durations = {record_forward_durations}\n")
            f.write(f"backward_durations = {record_backward_durations}\n")
        ExLog(f"Saved records at {record_file_path}.")

    def optimizeAlbedosUsingSingleBounceIntoRadianceCache(
        self, tracer_config: TracerConfig
    ) -> None:
        # https://pytorch.org/docs/stable/optim.html
        parameters = [
            {
                "params": [self.parameters_albedos],
                "lr": tracer_config.LEARNING_RATE_ALBEDO
                * tracer_config.LEARNING_RATE_MULTIPLE,
            },
        ]
        optimizer = torch.optim.Adam(parameters, lr=0.0)

        record_forward_durations = []
        record_backward_durations = []

        # [prepare optix backend and build acceleration structure. no need to rebuild the scene when optimizing albedos]

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        with torch.no_grad():
            # [rebuild scene, since surfels were updated]
            triangles_vertices, triangles_indices = (
                self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
            )
            sample_renderer.buildAccel(
                triangles_vertices.shape[0],
                triangles_vertices.contiguous().data_ptr(),
                triangles_indices.shape[0],
                triangles_indices.contiguous().data_ptr(),
            )

        # for iter in tqdm.tqdm(range(tracer_config.ITERATION + 1)):
        for iter in range(tracer_config.ITERATION_OPTIMIZE_ALBEDO + 1):
            if iter % 10 == 0:
                ExLog(f"Training... iter{iter}")

            with torch.no_grad():
                if iter == 0 and tracer_config.SAVE_ITER0_RENDERS:
                    ExLog(f"Saving first iter loaded results...")
                    optimized_gaussians: EmissionAwareGaussians = self.toGaussians()
                    optimized_gaussians.saveNoBounceResultsOnCameras(
                        tracer_config=tracer_config,
                        cameras=self.nvs_dataset.test_set_cameras,
                        folder_path=tracer_config.OUTPUT_FOLDER_PATH / f"iter0-images",
                        is_to_save_groundtruths=True,
                    )
                    ExLog(f"Saved first iter loaded results.")

            # random_train_camera: EAGCamera = self.nvs_dataset.test_set_cameras[0]

            # [pick camera]

            random_i_train_camera = random.randint(
                0, len(self.nvs_dataset.train_set_cameras) - 1
            )
            random_train_camera: EAGCamera = self.nvs_dataset.train_set_cameras[
                random_i_train_camera
            ]

            # [derive images]

            # not pre-multiplied
            image_rgbs_linear_premultiplied_gt = (
                random_train_camera.gt_image_radiance_rgb_linear_premultiplied.cuda()
            )

            pixels_rendering_radiances, duration = (
                Differentiable_EAG_OptiX_singlebounce(
                    camera=random_train_camera,
                    spp=tracer_config.N_SPP_OPTIMIZE_ALBEDO,
                    sample_renderer=sample_renderer,
                    surfels=self,
                )
            )

            record_forward_durations.append(duration)

            image_rgbs_linear_single_bounce_from_radiance_cache = einops.rearrange(
                pixels_rendering_radiances, "p c -> c p"
            ).reshape(
                (
                    3,
                    random_train_camera.image_height,
                    random_train_camera.image_width,
                )
            )

            image_radiance_pq_render = UTILITIES_COLOUR.LinearToPq(
                image_rgbs_linear_single_bounce_from_radiance_cache
            )
            image_radiance_pq_gt = UTILITIES_COLOUR.LinearToPq(
                image_rgbs_linear_premultiplied_gt
            )

            # [calculate loss]

            # add black background
            loss_l1: torch.Tensor = UTILITIES_IMAGE.L1Loss(
                image=image_radiance_pq_render,
                target=image_radiance_pq_gt,
            )
            ssim: torch.Tensor = UTILITIES_IMAGE.Ssim(
                image=image_radiance_pq_render,
                target=image_radiance_pq_gt,
            )
            loss_dssim: torch.Tensor = 1.0 - ssim

            loss: torch.Tensor = (
                1.0 - tracer_config.LOSS_LAMBDA_DSSIM
            ) * loss_l1 + tracer_config.LOSS_LAMBDA_DSSIM * loss_dssim

            # [backward]

            time_backward_start = time.perf_counter()

            optimizer.zero_grad()
            loss.backward()

            if pixels_rendering_radiances.isnan().sum() != 0:
                ExLog(f"{iter=} {pixels_rendering_radiances.isnan().sum()=}")
                exit()
            if torch.isnan(self.parameters_albedos._grad).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_albedos._grad).sum()=}")
                exit()
            if torch.isnan(self.parameters_albedos).sum() != 0:
                ExLog(f"{iter=} {torch.isnan(self.parameters_albedos).sum()=}")
                exit()

            optimizer.step()

            time_backward_end = time.perf_counter()
            record_backward_durations.append(time_backward_end - time_backward_start)

            # [save results]

            with torch.no_grad():
                if iter in tracer_config.ITERATIONS_TO_SAVE_OPTIMIZE_ALBEDO:
                    optimized_gaussians = self.toGaussians()

                    optimized_gaussians.savePly(
                        path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-plys/optimized-2d-gaussians_iter{iter}.ply"
                    )

                if iter in tracer_config.ITERATIONS_TO_EVALUATE_OPTIMIZE_ALBEDO:
                    optimized_gaussians = self.toGaussians()

                    # optimized_gaussians.saveSingleBounceResultsOnCameras(
                    #     cameras=self.nvs_dataset.test_set_cameras,
                    #     folder_path=tracer_config.OUTPUT_FOLDER_PATH
                    #     / f"images_single-bounce_optimized_albedos_iter{iter}",
                    #     tracer_config=tracer_config,
                    # )

                    optimized_gaussians.saveNoBounceResultsOnCameras(
                        tracer_config=tracer_config,
                        cameras=self.nvs_dataset.test_set_cameras,
                        folder_path=tracer_config.OUTPUT_FOLDER_PATH
                        / f"iter{iter}-images",
                    )

        record_file_path = tracer_config.OUTPUT_FOLDER_PATH / "optimization/_records.py"
        record_file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(record_file_path, "w") as f:
            f.write(
                f"avg_forward_durations = {sum(record_forward_durations)/len(record_forward_durations)}\n"
            )
            f.write(
                f"avg_backward_durations = {sum(record_backward_durations)/len(record_backward_durations)}\n"
            )
            f.write(f"\n")
            f.write(f"forward_durations = {record_forward_durations}\n")
            f.write(f"backward_durations = {record_backward_durations}\n")
        ExLog(f"Saved records at {record_file_path}.")

    def optimizePbrMaterials(self, tracer_config: TracerConfig) -> None:
        if not tracer_config.PBR_ENABLED:
            raise ValueError("Set --PBR_ENABLED true for PBR material recovery.")
        stage = int(tracer_config.PBR_STAGE)
        if stage not in (1, 2):
            raise ValueError("PBR_STAGE must be 1 (BaseColor/Roughness) or 2 (Metallic).")
        smooth_weight = float(tracer_config.PBR_LAMBDA_SMOOTH) if stage == 1 else 0.0
        if not math.isfinite(smooth_weight) or smooth_weight < 0:
            raise ValueError("PBR_LAMBDA_SMOOTH must be finite and non-negative.")
        if stage == 2:
            metallic_initial = float(tracer_config.PBR_METALLIC_STAGE2_INITIAL)
            if not 0.0 < metallic_initial < 1.0:
                raise ValueError("PBR_METALLIC_STAGE2_INITIAL must be between 0 and 1.")
            # Stage 1 stores the fixed metallic default near zero. Reinitialize the
            # raw sigmoid parameter away from saturation before learning Metallic.
            with torch.no_grad():
                initial_values = torch.full_like(
                    self.parameters_metallics, metallic_initial
                )
                self.parameters_metallics.copy_(
                    LearnableEmissionAwareGaussians.InverseActivationMetallics(
                        initial_values
                    )
                )
        material_space = tracer_config.PBR_MATERIAL_PARAMETERIZATION
        bound = tracer_config.PBR_MATERIAL_STEP_BOUND
        render_space = tracer_config.PBR_RENDER_SPACE
        if material_space not in ("logits", "physical") or render_space not in ("pq", "linear"):
            raise ValueError("Unknown material parameterization or render loss space.")
        if not math.isfinite(bound) or not 0 <= bound <= 1:
            raise ValueError("Material step bound must lie in [0,1].")
        physical = stage == 1 and material_space == "physical"
        materials = self.toGaussians() if physical else self
        if physical:
            active = (materials.albedos.requires_grad_(), materials.roughnesses.requires_grad_())
        else:
            active = (self.parameters_albedos, self.parameters_roughnesses)
        limits = []
        if stage == 1 and (bound or physical):
            for value in (materials.albedos.detach(), materials.roughnesses.detach()):
                radius = bound or 1.0
                lower, upper = (value - radius).clamp(1e-6, 1-1e-6), (value + radius).clamp(1e-6, 1-1e-6)
                limits.append((lower, upper) if physical else (lower.logit(), upper.logit()))
        params = [
            {"params": [active[0]],
             "lr": tracer_config.LEARNING_RATE_ALBEDO if stage == 1 else 0.0},
            {"params": [active[1]],
             "lr": tracer_config.LEARNING_RATE_ROUGHNESS if stage == 1 else 0.0},
            {"params": [self.parameters_metallics],
             "lr": tracer_config.LEARNING_RATE_METALLIC if stage == 2 else 0.0},
        ]
        optimizer = torch.optim.Adam(params, lr=0.0)
        device = self.positions.device
        render_weight = float(tracer_config.PBR_LAMBDA_RENDER) if stage == 1 else 0.0
        if not math.isfinite(render_weight) or render_weight < 0:
            raise ValueError("PBR_LAMBDA_RENDER must be finite and nonnegative.")
        cameras = self.nvs_dataset.train_set_cameras
        camera_rng = random
        shuffle_epochs = stage == 1 and tracer_config.PBR_TRAIN_FRAME_IDS == "all"
        if shuffle_epochs:
            camera_rng = random.Random(0)
        elif stage == 1 and tracer_config.PBR_TRAIN_FRAME_IDS:
            frame_ids = [int(x) for x in tracer_config.PBR_TRAIN_FRAME_IDS.split(",")]
            cameras = select_frame_cameras(cameras, frame_ids)
            camera_rng = random.Random(0)
        gradient_norms = {}
        sampler = None
        batch_sources, batch_digests = [], []
        if stage == 1 and tracer_config.PBR_RAY_BATCH_VIEWS > 1:
            from libraries.pbr_ray_batch import PbrRayBatchSampler
            sampler = PbrRayBatchSampler(cameras, tracer_config.PBR_RAY_BATCH_VIEWS)
        cache_gain = None
        if stage == 1 and tracer_config.PBR_CACHE_CALIBRATION:
            from libraries.pbr_cache_calibration import load_cache_gain
            cache_gain = list(load_cache_gain(tracer_config.PBR_CACHE_CALIBRATION))
        if stage == 1 and tracer_config.PBR_CHECK_RENDER_GRADIENT and not render_weight:
            raise ValueError("Render gradient verification requires positive render weight.")
        neighbor_edges = None
        graph_seconds = 0.0
        if stage == 1:
            torch.cuda.reset_peak_memory_stats(device)
        if smooth_weight > 0:
            graph_start = time.perf_counter()
            with torch.no_grad():
                rotations = EmissionAwareGaussians.GetGaussiansRotationMatrices(
                    self.count, self.quaternions
                )
                source, target, weights = build_roughness_neighbor_edges(
                    self.positions.detach().cpu().numpy(),
                    rotations[:, :, 2].cpu().numpy(),
                    self.emissives.cpu().numpy(),
                )
            neighbor_edges = (
                torch.as_tensor(source, dtype=torch.long, device=device),
                torch.as_tensor(target, dtype=torch.long, device=device),
                torch.as_tensor(weights, dtype=torch.float32, device=device),
            )
            graph_seconds = time.perf_counter() - graph_start
            ExLog(f"PBR roughness graph: {len(source)} directed edges in {graph_seconds:.3f}s")

        sample_renderer = eag_pt_tracer_optix.SampleRenderer()
        vertices, indices = self.get_triangles_vertices_and_indices_for_optix_build_acceleration_structure()
        sample_renderer.buildAccel(vertices.shape[0], vertices.contiguous().data_ptr(),
                                    indices.shape[0], indices.contiguous().data_ptr())
        loss_samples = []
        camera_sequence = []
        if stage == 1:
            torch.cuda.synchronize(device)
        training_start = time.perf_counter()
        for iteration in range(tracer_config.PBR_ITERATIONS):
            if sampler is not None:
                camera = sampler.sample()
                batch_sources.append(camera.source_frame_names)
                batch_digests.append(camera.sample_digest)
            elif shuffle_epochs:
                index = iteration % len(cameras)
                if index == 0:
                    epoch = list(cameras)
                    camera_rng.shuffle(epoch)
                camera = epoch[index]
            else:
                camera = camera_rng.choice(cameras)
            if stage == 1:
                camera_sequence.append(str(camera.name))
            if camera.gt_image_basecolor is None:
                raise RuntimeError("PBR dataset has no BaseColor AOV.")
            pred_base, pred_rough, pred_metal = Differentiable_EAG_OptiX_materialpass(
                camera, sample_renderer, materials
            )
            mask = (camera.gt_image_depth.cuda() > 0).float() if camera.gt_image_depth is not None else torch.ones_like(pred_rough)
            if stage == 1:
                target_base = camera.gt_image_basecolor.cuda()
                target_rough = camera.gt_image_roughness.cuda()
                aov_loss = (
                    tracer_config.PBR_LAMBDA_BASECOLOR * F.smooth_l1_loss(pred_base * mask, target_base * mask)
                    + tracer_config.PBR_LAMBDA_ROUGHNESS * F.smooth_l1_loss(pred_rough * mask, target_rough * mask)
                )
            else:
                target_metal = camera.gt_image_metallic.cuda()
                aov_loss = tracer_config.PBR_LAMBDA_METALLIC * F.smooth_l1_loss(pred_metal * mask, target_metal * mask)

            loss = aov_loss
            smooth_loss = None
            if neighbor_edges is not None:
                smooth_loss = roughness_neighbor_loss(materials.roughnesses, *neighbor_edges)
                loss = aov_loss + smooth_weight * smooth_loss
            render_loss = None
            if render_weight:
                pq, linear = singlebounce_rgb_errors(
                    camera, sample_renderer, materials, tracer_config.PBR_SPP, cache_gain
                )
                render_loss = (linear if render_space == "linear" else pq).mean()
                if iteration == 0 and tracer_config.PBR_CHECK_RENDER_GRADIENT:
                    gradients = torch.autograd.grad(
                        render_loss, active,
                        retain_graph=True,
                    )
                    for key, gradient in zip(("basecolor", "roughness"), gradients):
                        norm = gradient.norm().item()
                        if not math.isfinite(norm) or norm == 0:
                            raise RuntimeError(f"{camera.name}: invalid render-only {key} gradient {norm}")
                        gradient_norms[key] = norm
                loss = loss + render_weight * render_loss
            optimizer.zero_grad()
            if stage == 1:
                loss.backward(inputs=active)
            else:
                loss.backward()
            optimizer.step()
            with torch.no_grad():
                for param, (lower, upper) in zip(active, limits):
                    param.clamp_(lower, upper)
            if iteration % 50 == 0:
                ExLog(f"PBR stage {stage}, iter {iteration}, loss {loss.item():.6f}")
            if stage == 1:
                loss_samples.append({
                    "iteration": iteration + 1,
                    "render_pq_l1": None if render_loss is None else pq.mean().item(),
                    "render_linear_l1": None if render_loss is None else linear.mean().item(),
                    "aov_loss": aov_loss.item(),
                    "roughness_smooth_loss": 0.0 if smooth_loss is None else smooth_loss.item(),
                    "total_loss": loss.item(),
                })
        if stage == 1:
            torch.cuda.synchronize(device)
            metrics = {
                "stage": stage,
                "iterations": tracer_config.PBR_ITERATIONS,
                "roughness_smooth_weight": smooth_weight,
                "render_weight": render_weight,
                "train_frame_ids": tracer_config.PBR_TRAIN_FRAME_IDS,
                "train_pool": [str(c.name) for c in cameras],
                "batch_sources": batch_sources,
                "batch_digests": batch_digests,
                "ray_batch_views": tracer_config.PBR_RAY_BATCH_VIEWS,
                "cache_gain": cache_gain,
                "render_space": render_space,
                "material_parameterization": material_space,
                "material_step_bound": bound,
                "render_spp": tracer_config.PBR_SPP if render_weight else 0,
                "render_only_gradient_norms": gradient_norms,
                "gaussian_count": self.count,
                "roughness_neighbor_edges": 0 if neighbor_edges is None else neighbor_edges[0].numel(),
                "roughness_graph_seconds": graph_seconds,
                "training_loop_seconds": time.perf_counter() - training_start,
                "torch_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "camera_sequence": camera_sequence,
                "loss_samples": loss_samples,
            }
            (tracer_config.OUTPUT_FOLDER_PATH / "pbr-training.json").write_text(
                json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        output_name = "optimized-2d-gaussians_pbr_ar.ply" if stage == 1 else "optimized-2d-gaussians_pbr_arm.ply"
        if physical:
            with torch.no_grad():
                self.parameters_albedos.copy_(materials.albedos.logit())
                self.parameters_roughnesses.copy_(materials.roughnesses.logit())
        self.toGaussians().savePly(tracer_config.OUTPUT_FOLDER_PATH / output_name)

    def toGaussians(self) -> EmissionAwareGaussians:
        positions = self.positions.clone().detach().requires_grad_(False)
        scales = self.scales.clone().detach().requires_grad_(False)
        quaternions = self.quaternions.clone().detach().requires_grad_(False)
        opacities = self.opacities.clone().detach().requires_grad_(False)
        radiances = self.radiances.clone().detach().requires_grad_(False)
        emissives = self.emissives.clone().detach().requires_grad_(False)
        albedos = self.albedos.clone().detach().requires_grad_(False)
        roughnesses = self.roughnesses.clone().detach().requires_grad_(False)
        metallics = self.metallics.clone().detach().requires_grad_(False)

        if positions.isnan().sum() != 0:
            ExLog(f"{positions.isnan().sum()=}")
            breakpoint()
            exit()

        assert not positions.isnan().any()
        assert not scales.isnan().any()
        assert not quaternions.isnan().any()
        assert not opacities.isnan().any()
        assert not radiances.isnan().any()
        assert not emissives.isnan().any()
        assert not albedos.isnan().any()
        assert not roughnesses.isnan().any()
        assert not metallics.isnan().any()

        return EmissionAwareGaussians(
            count=self.count,
            positions=positions,
            scales=scales,
            quaternions=quaternions,
            opacities=opacities,
            radiances=radiances,
            emissives=emissives,
            albedos=albedos,
            roughnesses=roughnesses,
            metallics=metallics,
        )
