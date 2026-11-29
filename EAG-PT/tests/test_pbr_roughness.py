import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if importlib.util.find_spec("numpy") is not None:
    import numpy as np

    from libraries.pbr_roughness import (
        _weight_surface_neighbors,
        build_roughness_neighbor_edges,
        roughness_neighbor_loss,
    )


@unittest.skipUnless(importlib.util.find_spec("numpy") is not None, "NumPy unavailable")
class RoughnessNeighborTests(unittest.TestCase):
    def test_only_local_tangent_compatible_neighbors_are_weighted(self):
        positions = np.array(
            [[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1], [0, 0.1, 0], [10, 0, 0]],
            dtype=np.float32,
        )
        normals = np.array(
            [[0, 0, 1], [0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        squared_distances = ((positions[:, None] - positions[None, :]) ** 2).sum(axis=2)
        neighbors = np.argsort(squared_distances, axis=1)[:, :3]
        distances = np.take_along_axis(squared_distances, neighbors, axis=1)
        source, target, weights = _weight_surface_neighbors(
            positions, normals, neighbors, distances
        )
        # Keep the same tangent surface even when the two normals face opposite ways.
        # Reject links to the parallel sheet, orthogonal normal, and distant outlier.
        self.assertEqual(set(zip(source.tolist(), target.tolist())), {(0, 1), (1, 0)})
        np.testing.assert_allclose(weights, [0.5, 0.5])

    def test_coincident_neighbors_do_not_create_invalid_weights(self):
        source, target, weights = _weight_surface_neighbors(
            np.zeros((2, 3), dtype=np.float32),
            np.array([[0, 0, 1], [0, 0, 1]], dtype=np.float32),
            np.array([[0, 1], [1, 0]]),
            np.zeros((2, 2), dtype=np.float32),
        )
        self.assertEqual((source.size, target.size, weights.size), (0, 0, 0))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch unavailable")
    def test_loss_gradient_only_updates_connected_roughness_values(self):
        import torch

        roughness = torch.tensor([[0.2], [0.4], [0.9]], requires_grad=True)
        loss = roughness_neighbor_loss(
            roughness, torch.tensor([0, 1]), torch.tensor([1, 0]), torch.tensor([0.5, 0.5])
        )
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.175, places=6)
        torch.testing.assert_close(roughness.grad, torch.tensor([[-1.0], [1.0], [0.0]]))

    @unittest.skipUnless(importlib.util.find_spec("open3d") is not None, "Open3D unavailable")
    def test_open3d_graph_indexes_original_non_emissive_surfels(self):
        positions = np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], dtype=np.float32)
        normals = np.tile(np.array([[0, 0, 1]], dtype=np.float32), (3, 1))
        source, target, weights = build_roughness_neighbor_edges(
            positions, normals, np.array([[0], [1], [0]], dtype=np.float32)
        )
        self.assertEqual(set(zip(source.tolist(), target.tolist())), {(0, 2), (2, 0)})
        np.testing.assert_allclose(weights, [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
