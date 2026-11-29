"""Scene 100 removes the original emitters and inserts a translated lightball."""
import math


# World-space mesh corners from window-light in the original kitchen_fix.blend.
# The 20-microunit guard encloses twice the 99th-percentile original training depth residual.
WINDOW_APERTURE = (2.85287905, -0.75145000, 0.87207800, 0.87314999, 3.07443000, 0.000020)


def configure_window_clip(renderer, config):
    if config.PBR_KITCHEN_WINDOW_CLIP:
        if config.I_SCENE_EDITING_SCENARIO != 100:
            raise ValueError("Kitchen window clipping requires relighting scenario 100")
        renderer.setKitchenWindowClip(config.kitchen_source_count, *WINDOW_APERTURE)


def relight_kitchen(gaussians, lightball, center="1,0,2.25"):
    xyz = tuple(float(value) for value in center.split(","))
    if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
        raise ValueError("Kitchen lightball center must contain three finite coordinates")
    gaussians.opacities[gaussians.emissives[:, 0] > 0.1] = 0
    lightball.positions += lightball.positions.new_tensor(xyz)
    return gaussians.merge(lightball)
