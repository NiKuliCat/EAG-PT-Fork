"""Form one image-sized OptiX launch from pixels across the training cameras."""
import hashlib
from types import SimpleNamespace

import numpy as np
import torch


_TARGETS = {
    "gt_image_radiance_rgb_linear_premultiplied": 3,
    "gt_image_emission_rgb": 3,
    "gt_image_emissive": 1,
    "gt_image_basecolor": 3,
    "gt_image_roughness": 1,
    "gt_image_metallic": 1,
    "gt_image_depth": 1,
}


class _RayBatch(SimpleNamespace):
    def generateRays(self):
        return self.rays


class PbrRayBatchSampler:
    """Cycle a shuffled training split, drawing fresh pixels from distinct views.

    The output's H/W describe its launch grid. Consecutive output pixels may
    come from different views, so only pointwise objectives are supported.
    """

    def __init__(self, train_cameras, views_per_batch=32, seed=0):
        if not 1 <= views_per_batch <= len(train_cameras):
            raise ValueError("views_per_batch must be between 1 and the training split size")
        first = train_cameras[0]
        self.height = first.image_height
        self.width = first.image_width
        self.count = self.height * self.width
        if views_per_batch > self.count:
            raise ValueError("Each sampled camera must contribute at least one ray")
        self.device = first.camera_t.device
        self.views_per_batch = views_per_batch
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(train_cameras))
        self.cursor = 0
        self.step = 0
        self.views = []
        seen = set()
        for cam in train_cameras:
            if cam.name in seen:
                raise ValueError(f"Duplicate training camera {cam.name}")
            seen.add(cam.name)
            if (cam.image_height, cam.image_width) != (self.height, self.width):
                raise ValueError(f"Inconsistent training image resolution for {cam.name}")
            targets = {}
            for field, channels in _TARGETS.items():
                tensor = getattr(cam, field)
                if (tensor is None or tensor.ndim != 3 or tensor.shape[0] < channels
                        or tuple(tensor.shape[1:]) != (self.height, self.width)):
                    raise ValueError(f"Invalid {field} in training camera {cam.name}")
                # The loader keeps AOVs on CPU. Preserve views of the source storage.
                targets[field] = tensor[:channels].detach().cpu().numpy()
            self.views.append((cam, cam.camera_t.detach().cpu().numpy(),
                               cam.view_matrix[:3, :3].detach().cpu().numpy(), targets))

    def sample(self):
        slots = (self.cursor + np.arange(self.views_per_batch)) % len(self.views)
        chosen = self.order[slots]
        self.cursor = (self.cursor + self.views_per_batch) % len(self.views)
        self.step += 1
        names = [str(self.views[i][0].name) for i in chosen]
        digest = hashlib.sha256()
        origins = np.empty((self.count, 3), dtype=np.float32)
        directions = np.empty_like(origins)
        targets = {field: np.empty((channels, self.count), dtype=np.float32)
                   for field, channels in _TARGETS.items()}
        per_view, remainder = divmod(self.count, self.views_per_batch)
        start = 0
        for slot, i in enumerate(chosen):
            cam, origin, rotation, images = self.views[i]
            size = per_view + int(slot < remainder)
            pixels = np.sort(self.rng.choice(self.count, size=size, replace=False))
            digest.update(str(cam.name).encode("utf-8") + b"\0")
            digest.update(pixels.astype("<u4", copy=False).tobytes())
            y, x = np.divmod(pixels, self.width)
            group = slice(start, start + size)
            # Same pinhole projection and row-vector rotation as EAGCamera.generateRays.
            local = np.ones((size, 3), dtype=np.float32)
            local[:, 0] = (x.astype(np.float32) + 0.5 - cam.center_x) / cam.focal_x
            local[:, 1] = (y.astype(np.float32) + 0.5 - cam.center_y) / cam.focal_y
            world = local @ rotation
            directions[group] = world / np.linalg.norm(world, axis=1, keepdims=True)
            origins[group] = origin
            for field, values in images.items():
                targets[field][:, group] = values[:, y, x]
            start += size
        rays = SimpleNamespace(
            origins=torch.from_numpy(origins).to(self.device),
            directions=torch.from_numpy(directions).to(self.device),
        )
        return _RayBatch(
            name=f"ray-batch-{self.step}", image_height=self.height, image_width=self.width,
            rays=rays, source_frame_names=names, sample_digest=digest.hexdigest(),
            **{k: torch.from_numpy(v.reshape(-1, self.height, self.width))
               for k, v in targets.items()},
        )
