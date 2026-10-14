
"""Blender-independent PCA-oriented bounding box construction."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pca_obb.pca import compute_pca


@dataclass(frozen=True)
class OBB:
    """Oriented bounding box with axes stored column-wise."""
    center: NDArray[np.float64]
    axes: NDArray[np.float64]
    half_extents: NDArray[np.float64]


def build_pca_obb(vertices) -> OBB:
    """Construct a PCA-oriented bounding box enclosing the vertices."""
    vertices = np.asarray(vertices, dtype=np.float64)

    pca = compute_pca(vertices)
    center = pca.center
    axes = pca.axes

    # Project centered vertices onto the PCA axes.
    projections = (vertices - center) @ axes

    minimum = projections.min(axis=0)
    maximum = projections.max(axis=0)

    midpoint = (minimum + maximum) / 2.0
    half_extents = (maximum - minimum) / 2.0

    # The final box center may differ from the PCA centroid.
    box_center = center + axes @ midpoint

    return OBB(
        center=box_center,
        axes=axes,
        half_extents=half_extents,
    )
