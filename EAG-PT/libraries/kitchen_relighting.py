"""Scene 100 removes the original emitters and inserts a translated lightball."""
import math


def relight_kitchen(gaussians, lightball, center="1,0,2.25"):
    xyz = tuple(float(value) for value in center.split(","))
    if len(xyz) != 3 or not all(math.isfinite(value) for value in xyz):
        raise ValueError("Kitchen lightball center must contain three finite coordinates")
    gaussians.opacities[gaussians.emissives[:, 0] > 0.1] = 0
    lightball.positions += lightball.positions.new_tensor(xyz)
    return gaussians.merge(lightball)
