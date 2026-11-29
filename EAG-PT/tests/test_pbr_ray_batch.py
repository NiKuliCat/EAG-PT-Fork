import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
class RayBatchTests(unittest.TestCase):
    def test_replay_budget_and_ray_target_alignment(self):
        import torch
        import torch.nn.functional as F
        from libraries.pbr_ray_batch import PbrRayBatchSampler

        cameras = []
        for i in (1, 3, 5):
            values = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5) + i * 100
            cameras.append(SimpleNamespace(
                name=f"{i:04d}", image_width=5, image_height=3,
                focal_x=3., focal_y=5., center_x=2., center_y=1.,
                camera_t=torch.tensor([float(i), 1., 2.]),
                view_matrix=torch.tensor([[0., 1., 0., 0.], [-1., 0., 0., 0.],
                                          [0., 0., 1., 0.], [0., 0., 0., 1.]]),
                gt_image_radiance_rgb_linear_premultiplied=values.repeat(3, 1, 1),
                gt_image_basecolor=values.repeat(3, 1, 1) / 1000,
                gt_image_depth=values, gt_image_roughness=values / 100,
                gt_image_metallic=values / 500,
                gt_image_emissive=(values % 2).float(),
                gt_image_emission_rgb=(values % 2).repeat(3, 1, 1),
            ))
        left, right = [PbrRayBatchSampler(cameras, 2, seed=0) for _ in range(2)]
        seen = set()
        last_digest = ""
        for _ in range(4):
            batch, replay = left.sample(), right.sample()
            self.assertEqual(batch.sample_digest, replay.sample_digest)
            self.assertNotEqual(batch.sample_digest, last_digest)
            last_digest = batch.sample_digest
            self.assertEqual(batch.source_frame_names, replay.source_frame_names)
            self.assertEqual(len(set(batch.source_frame_names)), 2)
            seen.update(batch.source_frame_names)
            rays = batch.generateRays()
            self.assertEqual(rays.origins.shape, (15, 3))
            self.assertTrue(rays.directions.is_contiguous())
            values = batch.gt_image_depth.reshape(-1)
            pixel = values.remainder(100)
            torch.testing.assert_close(rays.origins[:, 0], torch.floor(values / 100))
            local = torch.stack([(pixel % 5 + 0.5 - 2) / 3,
                                 (pixel // 5 + 0.5 - 1) / 5, torch.ones_like(pixel)], -1)
            expected = F.normalize(local @ cameras[0].view_matrix[:3, :3], dim=1)
            torch.testing.assert_close(rays.directions, expected)
            torch.testing.assert_close(batch.gt_image_basecolor[1].flatten(), values / 1000)
            torch.testing.assert_close(batch.gt_image_emission_rgb[2].flatten(), values % 2)
        self.assertEqual(seen, {c.name for c in cameras})
