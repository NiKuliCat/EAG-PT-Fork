"""RGB calibration of reflected single-bounce cache light, with camera emission fixed."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


METHOD = "train_linear_l1_incident_rgb_gain_v1"


def load_cache_gain(path):
    """Read a fitted gain once during model setup; None disables calibration."""
    if not path:
        return None
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("method") != METHOD:
        raise ValueError(f"Unsupported cache calibration in {path}")
    gain = np.asarray(record["gain"], dtype=np.float64)
    if gain.shape != (3,) or not np.isfinite(gain).all() or np.any(gain < 0):
        raise ValueError(f"Invalid RGB cache gain in {path}: {gain}")
    return tuple(gain.tolist())


def primary_emission(camera, renderer, surfels):
    """Compute the primary emission contribution using the native compositing weights."""
    import torch
    from libraries.classes import Differentiable_EAG_OptiX_nobounce

    # Both passes accumulate sum_i w_i * L_i * emissivity_i on the camera ray.
    # Material-only optimization keeps all arguments of this primary term fixed.
    with torch.no_grad():
        emitters = SimpleNamespace(
            positions=surfels.positions,
            scales=surfels.scales,
            quaternions=surfels.quaternions,
            opacities=surfels.opacities,
            radiances=surfels.radiances * surfels.emissives.clamp(0, 1),
            emissives=surfels.emissives,
            albedos=surfels.albedos,
        )
        result, _ = Differentiable_EAG_OptiX_nobounce(camera, renderer, emitters)
        return result.buffer_radiances


def calibrated_radiance(camera, renderer, surfels, pixels, gain):
    """Apply train-fitted gain to the reflected term. Input/output are [N,3] RGB."""
    if gain is None:
        return pixels
    import torch

    emission = primary_emission(camera, renderer, surfels)
    scale = torch.as_tensor(gain, dtype=pixels.dtype, device=pixels.device)
    # Algebraically equivalent to emission + scale * (pixels - emission);
    # this form preserves the input bit-for-bit at identity gain.
    return pixels + (scale - 1) * (pixels - emission)


def fit_gain(reflected, target_minus_emission):
    """Solve nonnegative per-channel linear L1 by a weighted median."""
    reflected = np.asarray(reflected)
    target_minus_emission = np.asarray(target_minus_emission)
    if reflected.ndim != 2 or reflected.shape[1] != 3 or reflected.shape != target_minus_emission.shape:
        raise ValueError("Expected matching [N,3] reflectance and target arrays.")
    if not (np.isfinite(reflected).all() and np.isfinite(target_minus_emission).all()):
        raise ValueError("Nonfinite training observations.")
    gain = []
    for channel in range(3):
        x = reflected[:, channel].astype(np.float64)
        valid = x != 0
        if not valid.any():
            raise ValueError(f"Unidentifiable reflected light for channel {channel}.")
        weights = np.abs(x[valid])
        ratios = target_minus_emission[valid, channel] / x[valid]
        order = np.argsort(ratios)
        cumulative = np.cumsum(weights[order])
        middle = np.searchsorted(cumulative, 0.5 * cumulative[-1])
        gain.append(max(0.0, float(ratios[order[middle]])))
    return gain
