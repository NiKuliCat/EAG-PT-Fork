"""Fixed surface-neighbor weights for the Stage 1 roughness regularizer."""

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def _weight_surface_neighbors(
    positions: np.ndarray,
    normals: np.ndarray,
    neighbors: np.ndarray,
    squared_distances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    largest_squared_distances = squared_distances.max(axis=1)
    positive_spacing = largest_squared_distances[largest_squared_distances > 0]
    if positive_spacing.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    spacing_squared = float(np.median(positive_spacing))

    source = np.arange(len(positions))[:, None]
    near = (
        (neighbors != source)
        & (squared_distances > 0.0)
        & (squared_distances <= 9.0 * spacing_squared)
    )
    source, slot = np.nonzero(near)
    target = neighbors[source, slot]
    squared_distances = squared_distances[source, slot]
    delta = positions[target] - positions[source]
    source_normals, target_normals = normals[source], normals[target]
    alignment = np.abs(np.einsum("ij,ij->i", source_normals, target_normals))
    # Reject normal discontinuities and links primarily across nearby surface layers.
    normal_offset = np.maximum(
        np.abs(np.einsum("ij,ij->i", source_normals, delta)),
        np.abs(np.einsum("ij,ij->i", target_normals, delta)),
    )
    compatible = (alignment >= np.cos(np.pi / 6)) & (
        normal_offset <= 0.35 * np.sqrt(squared_distances)
    )
    weights = np.exp(-0.5 * squared_distances[compatible] / spacing_squared)
    if weights.size > 0:
        weights /= weights.sum(dtype=np.float64)
    return source[compatible], target[compatible], weights.astype(np.float32)


def build_roughness_neighbor_edges(
    positions: np.ndarray,
    normals: np.ndarray,
    emissives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active = np.flatnonzero(
        (emissives.reshape(-1) <= 0.1)
        & np.isfinite(positions).all(axis=1)
        & np.isfinite(normals).all(axis=1)
    )
    if active.size < 2:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)

    import open3d as o3d

    points = positions[active]
    indexed_points = o3d.core.Tensor(points)
    index = o3d.core.nns.NearestNeighborSearch(indexed_points)
    if not index.knn_index():
        raise RuntimeError("Could not build the PBR roughness neighbor index.")
    # The query includes the surfel itself, leaving at most eight valid neighbors.
    neighbors, squared_distances = index.knn_search(indexed_points, min(9, active.size))
    source, target, weights = _weight_surface_neighbors(
        points, normals[active], neighbors.numpy(), squared_distances.numpy()
    )
    return active[source], active[target], weights


def roughness_neighbor_loss(
    roughness: "Tensor",
    source: "Tensor",
    target: "Tensor",
    weights: "Tensor",
) -> "Tensor":
    from torch.nn.functional import smooth_l1_loss

    roughness = roughness.reshape(-1)
    per_edge = smooth_l1_loss(
        roughness[source], roughness[target], reduction="none", beta=0.05
    )
    return (per_edge * weights).sum()
